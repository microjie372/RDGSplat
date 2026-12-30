"""Readers of NAS3R's data formats (.torch chunks, evaluation_index_*.json), the training view sampler and dataset,
the scene iterator of the evaluation scripts, and the frame reader of the depth benchmarks."""

import json
import logging
import random
from io import BytesIO
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import IterableDataset, get_worker_info

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------------------------------------------------
# Chunks and evaluation indices
# ---------------------------------------------------------------------------------------------------------------------

def list_chunks(chunks_dir: str) -> list[Path]:
    """Sorted .torch chunk files of a split directory."""
    paths = sorted(p for p in Path(chunks_dir).iterdir() if p.suffix == ".torch")
    if not paths:
        raise FileNotFoundError(f"No .torch chunks in {Path(chunks_dir).resolve()}.")
    return paths


def load_eval_index(path: str, fraction: float = 1.0) -> dict:
    """Loads an evaluation index, keeping the first ``fraction`` of its scenes as NAS3R does.

    The file-ordered keys are truncated first and the scenes without views dropped after, which selects the same
    scenes as NAS3R's ``view_sampler.fraction``.

    Args:
        path: An evaluation_index_*.json.
        fraction: Share of the scenes to keep.

    Returns:
        dict from scene key to {"context": [...], "target": [...], ...}.
    """
    with open(path, "r") as f:
        raw = json.load(f)
    if fraction < 1.0:
        keys = list(raw.keys())
        raw = {k: raw[k] for k in keys[: max(1, int(len(keys) * fraction))]}
    return {k: v for k, v in raw.items() if v is not None}


def add_context_views(context_idx: list[int], num_context_views: int, target_idx: list[int],
                      rng: random.Random) -> list[int]:
    """Adds random context views strictly between the two indexed ones, avoiding the targets, as NAS3R does.

    Args:
        context_idx: The index's two context frames.
        num_context_views: Number of context views to return.
        target_idx: The index's target frames.
        rng: Random generator.

    Returns:
        [left, *extra, right].

    Raises:
        ValueError: The two context frames are too close for the extra views.
    """
    left, right = context_idx[0], context_idx[1]
    num_extra = num_context_views - 2
    if num_extra <= 0:
        return list(context_idx)
    if right - left - 1 < num_extra:
        raise ValueError(f"Only {right - left - 1} frames between context frames {left} and {right}, "
                         f"{num_extra} needed.")
    targets = set(target_idx)
    for _ in range(10_000):
        extra = [rng.randint(left + 1, right - 1) for _ in range(num_extra)]
        extra = [x for x in extra if x not in targets]
        if len(set(extra)) == num_extra:
            return [left, *extra, right]
    raise RuntimeError(f"Could not sample {num_extra} distinct extra context views between {left} and {right}.")


def load_image(img_bytes: torch.Tensor, original_h: int, original_w: int, out_h: int, out_w: int) -> torch.Tensor:
    """Decodes one chunk image, resizes it to cover the output and center-crops it, as NAS3R does.

    Args:
        img_bytes: Encoded image from a chunk.
        original_h: Expected source height.
        original_w: Expected source width.
        out_h: Output height.
        out_w: Output width.

    Returns:
        [3, out_h, out_w] in [0, 1].

    Raises:
        ValueError: The image is not original_h x original_w (NAS3R skips such scenes).
    """
    img = Image.open(BytesIO(img_bytes.numpy().tobytes())).convert("RGB")
    if img.size != (original_w, original_h):
        raise ValueError(f"Image is {img.size[0]}x{img.size[1]} (w x h), expected {original_w}x{original_h}.")
    scale = max(out_h / original_h, out_w / original_w)
    h, w = round(original_h * scale), round(original_w * scale)
    img = img.resize((w, h), Image.LANCZOS)
    top, left = (h - out_h) // 2, (w - out_w) // 2
    img = img.crop((left, top, left + out_w, top + out_h))
    return torch.from_numpy(np.array(img).astype(np.float32) / 255.0).permute(2, 0, 1)


def patch_multiple(size: int, patch_size: int = 14) -> int:
    """Rounds ``size`` up to a multiple of the backbone's patch size."""
    return -(-size // patch_size) * patch_size


def camera_to_world(cameras: torch.Tensor) -> torch.Tensor:
    """[N, 18] chunk cameras (fx, fy, cx, cy, 0, 0, then the 3x4 world-to-camera) -> [N, 4, 4] camera-to-world."""
    n = cameras.shape[0]
    w2c = torch.eye(4, dtype=torch.float32).unsqueeze(0).repeat(n, 1, 1)
    w2c[:, :3] = cameras[:, 6:].reshape(n, 3, 4)
    return torch.linalg.inv(w2c)


def load_views(example: dict, views: list[int], original_h: int, original_w: int, crop_size: int) -> torch.Tensor:
    """[len(views), 3, H, W] images of the given frames of a chunk example."""
    size = patch_multiple(crop_size)
    return torch.stack([load_image(example["images"][i], original_h, original_w, size, size) for i in views])


# ---------------------------------------------------------------------------------------------------------------------
# Training data
# ---------------------------------------------------------------------------------------------------------------------

def sample_views(num_views: int, step: int, warmup_steps: int, rng: random.Random,
                 min_distance_between_context_views: int = 2, max_distance_between_context_views: int = 150,
                 min_distance_to_context_views: int = 0, initial_min_distance_between_context_views: int = 2,
                 initial_max_distance_between_context_views: int = 6, num_target_views: int = 1,
                 num_context_views: int = 2) -> tuple[list[int], list[int]]:
    """Draws context and target frames of one scene, as NAS3R's bounded view sampler.

    The distance between the outer context frames grows linearly from its initial range to its final range over
    ``warmup_steps``; the targets lie between them.

    Args:
        num_views: Frames of the scene.
        step: Current training step.
        warmup_steps: Steps over which the context distance grows.
        rng: Random generator.
        min_distance_between_context_views: Final minimum distance of the outer context frames.
        max_distance_between_context_views: Final maximum distance of the outer context frames.
        min_distance_to_context_views: Minimum distance of a target to the outer context frames.
        initial_min_distance_between_context_views: Initial minimum distance.
        initial_max_distance_between_context_views: Initial maximum distance.
        num_target_views: Number of targets.
        num_context_views: Number of context views; the ones beyond two lie between the outer ones.

    Returns:
        context_idx: Context frames, the outer ones first and last.
        target_idx: Target frames.

    Raises:
        ValueError: The scene has too few frames.
    """
    def schedule(initial, final):
        fraction = step / warmup_steps if warmup_steps > 0 else 1.0
        return min(initial + int((final - initial) * fraction), final)

    if warmup_steps > 0:
        max_gap = schedule(initial_max_distance_between_context_views, max_distance_between_context_views)
        min_gap = schedule(initial_min_distance_between_context_views, min_distance_between_context_views)
    else:
        max_gap = max_distance_between_context_views
        min_gap = min_distance_between_context_views
    max_gap = min(num_views - 1, max_gap)
    min_gap = max(2 * min_distance_to_context_views, min_gap)
    if max_gap < min_gap:
        raise ValueError(f"{num_views} frames are too few for a context distance of at least {min_gap}.")

    gap = rng.randint(min_gap, max_gap)
    left = rng.randint(0, num_views - gap - 1)
    right = left + gap
    lo, hi = left + min_distance_to_context_views, right - min_distance_to_context_views
    if hi < lo:
        raise ValueError(f"No target frame between context frames {left} and {right}.")
    target_idx = [rng.randint(lo, hi) for _ in range(num_target_views)]

    extra = []
    if num_context_views > 2:
        num_extra = num_context_views - 2
        for _ in range(10_000):
            candidate = [rng.randint(left + 1, right - 1) for _ in range(num_extra)]
            if len(set(candidate)) == num_extra:
                extra = candidate
                break
        else:
            raise RuntimeError(f"Could not sample {num_extra} distinct extra context views.")
    return [left, *extra, right], target_idx


class SceneStreamDataset(IterableDataset):
    """Endless stream of training scenes from .torch chunks.

    Every worker shuffles the chunk list with its own generator, loads one chunk at a time and yields its scenes in
    shuffled order. Scenes whose outer context cameras are (almost) at the same place are skipped.

    Args:
        chunk_paths: The .torch chunks of the training split.
        shared_step: ``multiprocessing.Value('i')`` holding the current training step, for the view schedule.
        seed: Seed of the generators (worker ``i`` uses ``seed + i``).
        crop_size: Image size.
        original_h: Source image height.
        original_w: Source image width.
        warmup_steps: Steps over which the context distance grows (see ``sample_views``).
        **view_kwargs: Further arguments of ``sample_views``.

    Yields:
        imgs: [S + V, 3, H, W] images in [0, 1], context views first.
        baseline: Distance between the outer context cameras.
    """

    def __init__(self, chunk_paths: list[Path], shared_step, seed: int, crop_size: int, original_h: int,
                 original_w: int, warmup_steps: int, **view_kwargs) -> None:
        self.chunk_paths = chunk_paths
        self.shared_step = shared_step
        self.seed = seed
        self.crop_size = crop_size
        self.original_h = original_h
        self.original_w = original_w
        self.warmup_steps = warmup_steps
        self.view_kwargs = view_kwargs

    def __iter__(self) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        worker = get_worker_info()
        rng = random.Random(self.seed + (worker.id if worker is not None else 0))
        while True:
            chunk_paths = list(self.chunk_paths)
            rng.shuffle(chunk_paths)
            for chunk_path in chunk_paths:
                try:
                    examples = list(torch.load(chunk_path, weights_only=True))
                except OSError:
                    continue
                rng.shuffle(examples)
                for example in examples:
                    try:
                        context_idx, target_idx = sample_views(len(example["images"]), self.shared_step.value,
                                                               self.warmup_steps, rng, **self.view_kwargs)
                        views = context_idx + target_idx
                        c2w = camera_to_world(torch.stack([example["cameras"][i] for i in views]))
                        baseline = (c2w[0, :3, 3] - c2w[len(context_idx) - 1, :3, 3]).norm()
                        if baseline < 1e-3 or baseline > 1e10:
                            continue
                        yield load_views(example, views, self.original_h, self.original_w, self.crop_size), baseline
                    except (ValueError, IndexError, OSError):
                        continue


# ---------------------------------------------------------------------------------------------------------------------
# Evaluation scenes
# ---------------------------------------------------------------------------------------------------------------------

def eval_scenes(chunks_dir: str, eval_index: str, fraction: float = 1.0, num_context_views: int = 2,
                view_expansion_seed: int = 0, original_h: int = 360, original_w: int = 640,
                crop_size: int = 224) -> Iterator[tuple[str, dict, torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Scenes of an evaluation index, in the order of the chunks that hold them.

    Scenes that cannot be loaded are skipped with a warning, as NAS3R skips them.

    Args:
        chunks_dir: Directory of the test split's .torch chunks.
        eval_index: An evaluation_index_*.json.
        fraction: Share of the index to evaluate (see ``load_eval_index``).
        num_context_views: Context views per scene; beyond two they are added by ``add_context_views``.
        view_expansion_seed: Seed of the added context views.
        original_h: Source image height.
        original_w: Source image width.
        crop_size: Image size.

    Yields:
        key: Scene key.
        entry: The scene's index entry.
        imgs: [1, S + V, 3, H, W] images in [0, 1], context views first.
        context_c2w: [S, 4, 4] ground-truth context camera-to-world.
        target_c2w: [V, 4, 4] ground-truth target camera-to-world.
    """
    index = load_eval_index(eval_index, fraction)
    wanted = set(index)
    rng = random.Random(view_expansion_seed)
    for chunk_path in list_chunks(chunks_dir):
        if not wanted:
            break
        for example in torch.load(chunk_path, weights_only=True):
            key = example["key"]
            if key not in wanted:
                continue
            wanted.discard(key)
            entry = index[key]
            try:
                context_idx = add_context_views(entry["context"], num_context_views, entry["target"], rng)
                imgs = load_views(example, context_idx + list(entry["target"]), original_h, original_w, crop_size)
            except ValueError as e:
                logger.warning("Skipping scene %s: %s", key, e)
                continue
            context_c2w = camera_to_world(torch.stack([example["cameras"][i] for i in context_idx]))
            target_c2w = camera_to_world(torch.stack([example["cameras"][i] for i in entry["target"]]))
            yield key, entry, imgs[None], context_c2w, target_c2w
    if wanted:
        logger.warning("%d scenes of %s are not in %s, e.g. %s", len(wanted), eval_index, chunks_dir,
                       sorted(wanted)[:3])


# ---------------------------------------------------------------------------------------------------------------------
# Depth benchmarks
# ---------------------------------------------------------------------------------------------------------------------

def load_frames(paths: list[str], size: int, patch_size: int) -> torch.Tensor:
    """Reads image files, resizes the long side to ``size`` and center-crops to a multiple of the patch size.

    Every frame gets the crop of the first one.

    Args:
        paths: Image files.
        size: Long side after resizing.
        patch_size: The backbone's patch size.

    Returns:
        [1, len(paths), 3, H, W] in [0, 1].
    """
    first = cv2.imread(str(paths[0]), cv2.IMREAD_COLOR)
    if first is None:
        raise FileNotFoundError(f"Cannot read {paths[0]}.")
    h, w = first.shape[:2]
    scale = size / max(h, w)
    nh, nw = int(round(h * scale)), int(round(w * scale))
    ch, cw = (nh // patch_size) * patch_size, (nw // patch_size) * patch_size
    top, left = (nh - ch) // 2, (nw - cw) // 2
    frames = []
    for path in paths:
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"Cannot read {path}.")
        img = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), (nw, nh), interpolation=cv2.INTER_AREA)
        img = img[top:top + ch, left:left + cw]
        frames.append(torch.from_numpy(img).float().permute(2, 0, 1) / 255.0)
    return torch.stack(frames)[None]
