"""ModelWrapper of NAS3R with the residual pose penalty in the loss and a checkpoint load that admits the new
modules."""

import torch
from lightning.pytorch.callbacks import Callback

from src.model.model_wrapper import ModelWrapper

# Modules RDGSplat adds; no NAS3R checkpoint holds them.
NEW_MODULES = ("encoder.target_adapter.", "encoder.residual_pose_head.")


class ModelWrapperRDGSplat(ModelWrapper):
    """NAS3R's ModelWrapper plus the residual pose penalty, with the new modules at the full learning rate."""

    def configure_optimizers(self):
        """NAS3R's parameter groups, with the new modules moved to the full-rate group.

        With ``backbone.pretrained=true`` NAS3R puts every module outside a fixed name list into its 0.1x group;
        otherwise every parameter is already in the full-rate group and this changes nothing.
        """
        out = super().configure_optimizers()
        groups = out["optimizer"].param_groups
        if len(groups) != 2:
            raise ValueError(f"Expected NAS3R's two parameter groups (full rate, then 0.1x), got {len(groups)}.")
        full, slow = groups
        new = {id(p) for n, p in self.named_parameters() if n.startswith(NEW_MODULES)}
        moved = [p for p in slow["params"] if id(p) in new]
        if moved:
            slow["params"] = [p for p in slow["params"] if id(p) not in new]
            full["params"] = list(full["params"]) + moved
            print(f"[RDGSplat] {sum(p.numel() for p in moved):,} parameters of {', '.join(NEW_MODULES)} moved "
                  f"from lr {slow['lr']:.1e} to {full['lr']:.1e}")
        return out

    def training_step(self, batch, batch_idx):
        loss = super().training_step(batch, batch_idx)
        reg, self._residual_pose_reg = getattr(self, "_residual_pose_reg", None), None
        weight = self.encoder.cfg.residual_pose_reg
        if reg is not None and weight > 0:
            self.log("loss/residual_pose_reg", reg)
            loss = loss + weight * reg
        return loss


class LenientModelWrapperRDGSplat(ModelWrapperRDGSplat):
    """``load_from_checkpoint`` that admits the new modules being absent from a NAS3R checkpoint.

    Every other key must match: NAS3R loads with ``strict=True``, and a half-loaded backbone would otherwise surface
    as a training failure rather than a loading error.
    """

    @classmethod
    def load_from_checkpoint(cls, checkpoint_path, *args, **kwargs):
        kwargs["strict"] = False
        model = super().load_from_checkpoint(checkpoint_path, *args, **kwargs)
        ckpt_keys = set(torch.load(checkpoint_path, map_location="cpu", weights_only=False)["state_dict"])
        model_keys = set(model.state_dict())
        unexpected = ckpt_keys - model_keys
        missing = {k for k in model_keys - ckpt_keys if not k.startswith(NEW_MODULES)}
        if unexpected:
            raise ValueError(f"The checkpoint has {len(unexpected)} keys the model has not: {sorted(unexpected)[:5]}")
        if missing:
            raise ValueError(f"{len(missing)} model keys are not in the checkpoint: {sorted(missing)[:5]}")
        print(f"[RDGSplat] loaded {len(ckpt_keys)} tensors; {len(model_keys - ckpt_keys)} new ones start from their "
              "initialization")
        return model


class ResidualPoseRegCapture(Callback):
    """Hands the encoder's ``residual_pose_reg`` to the wrapper's training_step.

    The encoder output does not leave NAS3R's training_step, so the encoder's forward is wrapped to keep it.
    """

    def setup(self, trainer, pl_module, stage):
        if getattr(pl_module, "_residual_pose_reg_captured", False):
            return
        encoder = pl_module.encoder
        forward = encoder.forward

        def forward_and_keep(*args, **kwargs):
            out = forward(*args, **kwargs)
            if isinstance(out, dict) and "residual_pose_reg" in out:
                pl_module._residual_pose_reg = out["residual_pose_reg"]
            return out

        encoder.forward = forward_and_keep
        pl_module._residual_pose_reg = None
        pl_module._residual_pose_reg_captured = True
