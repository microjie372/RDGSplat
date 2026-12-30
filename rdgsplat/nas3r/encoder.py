"""RDGSplat encoder on NAS3R: EncoderNAS3R with a target-adapted aggregator pass and a residual pose head.

The aggregator and the camera head stay frozen; the depth head and the Gaussian parameter head are trained in place
(NAS3R has no pretrained metric outputs to preserve, so its heads are not copied). Each forward pass:

    1. without gradient, the unadapted aggregator, camera head and depth head give the Gaussian positions the
       target condition is built from;
    2. the aggregator runs again with the TargetAdapter conditioned on the target cameras;
    3. the frozen camera head reads the adapted tokens, the ResidualPoseHead adds a translation, and the depth and
       Gaussian heads decode the context frames.
"""

from dataclasses import dataclass, field
from typing import Literal, Optional

import torch
from einops import rearrange

from src.misc.intrinsics_utils import normalize_intrinsics
from src.model.encoder.backbone import BackboneCfg
from src.model.encoder.backbone.vggt.utils.geometry import unproject_depth_map_to_point_map_batch
from src.model.encoder.backbone.vggt.utils.pose_enc import pose_encoding_to_extri_intri
from src.model.encoder.common.gaussian_adapter import GaussianAdapterCfg
from src.model.encoder.encoder_nas3r import EncoderNAS3R, OpacityMappingCfg
from src.model.encoder.visualization.encoder_visualizer_epipolar_cfg import EncoderVisualizerEpipolarCfg
from src.model.types import Gaussians

from .adapter import TargetAdapter
from .condition import CONDITION_RAW_DIM, FRAME_CONDITION_RAW_DIM, frame_condition, target_condition
from .residual_pose import ResidualPoseHead, add_pose_residual, pose_residual_penalty


@dataclass
class EncoderRDGSplatCfg:
    """Config of the RDGSplat encoder: the fields of EncoderNAS3RCfg in their order, then RDGSplat's.

    A separate dataclass rather than a subclass, because dacite selects the encoder config by the ``name`` literal
    and EncoderNAS3RCfg's undefaulted fields leave no place for a redeclared ``name``.
    """

    name: Literal["nas3r_rdgsplat"]
    backbone: BackboneCfg
    visualizer: EncoderVisualizerEpipolarCfg
    gaussian_adapter: GaussianAdapterCfg
    apply_bounds_shim: bool
    opacity_mapping: OpacityMappingCfg
    gaussians_per_pixel: int
    num_surfaces: int
    gs_params_head_type: str

    pretrained_weights: str = ""
    input_mean: tuple[float, float, float] = (0.0, 0.0, 0.0)
    input_std: tuple[float, float, float] = (1.0, 1.0, 1.0)
    pose_free: bool = True
    pose_make_baseline_1: bool = True
    pose_make_relative: bool = True

    estimating_focal: bool = False
    estimating_pose: bool = True

    equal_fxfy: bool = True
    equal_view_intrinsics: bool = True

    near_plane: float = 1.0
    far_plane: float = 100.0

    unmask_last_block: bool = False
    depth_anchored_gaussians: bool = False
    world_space_gaussians: bool = False
    correspondence_pose: bool = False
    predict_geometric_opacity: bool = False
    predict_pose_cycle_consistency: bool = False

    # RDGSplat. Lists, not tuples: dacite does not coerce the list OmegaConf gives for a YAML sequence.
    adapter_layers: list[int] = field(default_factory=lambda: [4, 11, 17, 23])
    dinov2_layers: list[int] = field(default_factory=lambda: [4, 11, 17, 23])
    condition_freq: int = 4
    layerscale_init: float = 1e-3
    residual_pose: bool = True
    residual_pose_reg: float = 1.0
    freeze_aggregator: bool = True
    freeze_camera_head: bool = True


class EncoderRDGSplat(EncoderNAS3R):
    cfg: EncoderRDGSplatCfg

    def __init__(self, cfg: EncoderRDGSplatCfg) -> None:
        super().__init__(cfg)
        aggregator = self.backbone.model.aggregator
        self.target_adapter = TargetAdapter(
            aggregator, cond_dim=CONDITION_RAW_DIM * (1 + 2 * cfg.condition_freq),
            dinov2_cond_dim=FRAME_CONDITION_RAW_DIM * (1 + 2 * cfg.condition_freq), layers=list(cfg.adapter_layers),
            dinov2_layers=list(cfg.dinov2_layers), layerscale_init=cfg.layerscale_init, embed_dim=self.embed_dim)
        self.residual_pose_head = None
        if cfg.residual_pose:
            self.residual_pose_head = ResidualPoseHead(
                dim_in=self.backbone.model.camera_head.token_norm.normalized_shape[0])
        if cfg.freeze_aggregator:
            aggregator.requires_grad_(False)
            aggregator.eval()
        if cfg.freeze_camera_head:
            self.backbone.model.camera_head.requires_grad_(False)
            self.backbone.model.camera_head.eval()
        # VGGT builds a point head that this encoder never calls.
        if hasattr(self.backbone.model, "point_head"):
            self.backbone.model.point_head.requires_grad_(False)

    def _activate_depth(self, depth_map: torch.Tensor) -> torch.Tensor:
        if self.backbone.cfg.depth_activation == "exp":
            return (depth_map + self.cfg.near_plane).clamp(max=self.cfg.far_plane)
        if self.backbone.cfg.depth_activation == "sigmoid":
            return (1 - depth_map) * self.cfg.near_plane + depth_map * self.cfg.far_plane
        return depth_map

    def _cameras(self, tokens: list[torch.Tensor], context: dict, n_context: int, h: int, w: int):
        """Gauge-fixed camera-to-world and normalized intrinsics of every frame from the frozen camera head."""
        pose_enc = self.backbone.model.camera_head(tokens, num_iterations=self.backbone.cfg.num_iterations)[-1]
        extrinsics, intrinsics = pose_encoding_to_extri_intri(
            pose_enc, context["image"].shape[-2:], equal_fxfy=self.cfg.equal_fxfy,
            equal_view_intrinsics=self.cfg.equal_view_intrinsics)
        return self.process_pose(extrinsics, n_context), normalize_intrinsics(intrinsics, w, h)

    def _context_cameras(self, context: dict, extrinsics: torch.Tensor, intrinsics: torch.Tensor, n_context: int):
        """The predicted context cameras, or the given ones where this encoder does not estimate them."""
        c2w = extrinsics[:, :n_context] if self.cfg.estimating_pose else context["extrinsics"]
        K = intrinsics[:, :n_context] if self.cfg.estimating_focal else context["intrinsics"]
        return c2w, K

    def _unproject(self, depth_map: torch.Tensor, c2w: torch.Tensor, K: torch.Tensor) -> torch.Tensor:
        """[B, S, H, W, 1] depth -> [B, S, H, W, 3] world points."""
        b, v = depth_map.shape[:2]
        points = unproject_depth_map_to_point_map_batch(
            rearrange(depth_map, "b v ... -> (b v) ..."), rearrange(c2w, "b v ... -> (b v) ..."),
            rearrange(K, "b v ... -> (b v) ..."))
        return rearrange(points, "(b v) ... -> b v ...", b=b, v=v)

    @torch.no_grad()
    def _condition_points(self, context: dict, images: dict, n_context: int, n_target: int, h: int, w: int):
        """Gaussian positions of the unadapted pass, and the cameras of every frame."""
        tokens, patch_start_idx = self.backbone(images, target_num_views=n_target)
        extrinsics, intrinsics = self._cameras(tokens, context, n_context, h, w)
        depth_map, _ = self.backbone.model.depth_head([t[:, :n_context].contiguous() for t in tokens],
                                                      context["image"], patch_start_idx)
        c2w, K = self._context_cameras(context, extrinsics, intrinsics, n_context)
        points = self._unproject(self._activate_depth(depth_map), c2w, K)
        return points, c2w, K, extrinsics, intrinsics, patch_start_idx

    def forward(self, context: dict, global_step: int = 0, visualization_dump: Optional[dict] = None,
                target: Optional[dict] = None):
        b, n_context, _, h, w = context["image"].shape
        images, n_target = context, 0
        if target is not None:
            n_target = target["image"].shape[1]
            images = {"image": torch.cat([context["image"], target["image"]], dim=1),
                      "intrinsics": torch.cat([context["intrinsics"], target["intrinsics"]], dim=1)}

        points, c2w, K, extrinsics, intrinsics, patch_start_idx = self._condition_points(
            context, images, n_context, n_target, h, w)
        targets = slice(n_context, None) if n_target > 0 else slice(0, 1)
        grid = h // self.patch_size
        condition = target_condition(context["image"], c2w.detach(), K.detach(), extrinsics[:, targets].detach(),
                                     intrinsics[:, targets].detach(), points, grid, self.cfg.condition_freq)
        dinov2_condition = None
        if self.target_adapter.dinov2_layers:
            dinov2_condition = frame_condition(context["image"], c2w.detach(), K.detach(), grid,
                                               self.cfg.condition_freq)
        aggregator = self.backbone.model.aggregator
        with self.target_adapter.conditioned(aggregator, condition, dinov2_condition, n_context, patch_start_idx):
            tokens, patch_start_idx = self.backbone(images, target_num_views=n_target)

        extrinsics, intrinsics = self._cameras(tokens, context, n_context, h, w)
        reg = None
        if self.residual_pose_head is not None:
            residual = self.residual_pose_head(tokens, n_context)
            anchor = extrinsics[..., :3, 3].detach()
            extrinsics = add_pose_residual(extrinsics, residual)
            reg = pose_residual_penalty(residual, anchor)

        context_tokens = [t[:, :n_context].contiguous() for t in tokens]
        depth_map, _ = self.backbone.model.depth_head(context_tokens, context["image"], patch_start_idx)
        depth_map = self._activate_depth(depth_map)
        c2w, K = self._context_cameras(context, extrinsics, intrinsics, n_context)
        points = rearrange(self._unproject(depth_map, c2w, K), "b v h w xyz -> b v (h w) xyz").unsqueeze(-2)

        gs_map = self.gaussian_param_head(context_tokens, context["image"], patch_start_idx)
        gaussians = rearrange(gs_map, "b v h w c -> b v (h w) c")
        gaussians = rearrange(gaussians, "... (srf c) -> ... srf c", srf=self.cfg.num_surfaces)
        densities = gaussians[..., 0].sigmoid().unsqueeze(-1)
        gaussians = self.gaussian_adapter.forward(
            points.unsqueeze(-2), self.map_pdf_to_opacity(densities, global_step),
            rearrange(gaussians[..., 1:], "b v r srf c -> b v r srf () c"))

        if visualization_dump is not None:
            visualization_dump["depth"] = depth_map.squeeze(-1)
            visualization_dump["scales"] = rearrange(gaussians.scales, "b v r srf spp xyz -> b (v r srf spp) xyz")
            visualization_dump["rotations"] = rearrange(gaussians.rotations,
                                                        "b v r srf spp xyzw -> b (v r srf spp) xyzw")
            visualization_dump["means"] = rearrange(gaussians.means,
                                                    "b v (h w) srf spp xyz -> b v h w (srf spp) xyz", h=h, w=w)
            visualization_dump["opacities"] = rearrange(gaussians.opacities, "b v (h w) srf s -> b v h w srf s",
                                                        h=h, w=w)

        output = {
            "depth": depth_map.squeeze(-1),
            "gaussians": Gaussians(
                rearrange(gaussians.means, "b v r srf spp xyz -> b (v r srf spp) xyz"),
                rearrange(gaussians.covariances, "b v r srf spp i j -> b (v r srf spp) i j"),
                rearrange(gaussians.rotations, "b v r srf spp i -> b (v r srf spp) i"),
                rearrange(gaussians.scales, "b v r srf spp i -> b (v r srf spp) i"),
                rearrange(gaussians.harmonics, "b v r srf spp c d_sh -> b (v r srf spp) c d_sh"),
                rearrange(gaussians.opacities, "b v r srf spp -> b (v r srf spp)"),
            ),
        }
        if self.cfg.estimating_pose:
            output["extrinsics"] = {"c": extrinsics[:, :n_context]}
            if target is not None:
                output["extrinsics"]["cwt"] = extrinsics
        if self.cfg.estimating_focal:
            output["intrinsics"] = {"c": intrinsics[:, :n_context]}
            if target is not None:
                output["intrinsics"]["cwt"] = intrinsics
        if reg is not None:
            output["residual_pose_reg"] = reg
        return output
