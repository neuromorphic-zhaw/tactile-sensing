"""continuous_dataset.py — variable-length fixed-event dataset utilities.

The continuous/evN datasets store one variable-length episode per npz. This
module provides a small Dataset plus a padding collate function suitable for
per-timestep streaming trainers.

Key properties:
- frames stay uint8 in the loader/host batch to use 4x less host memory;
  cast to float32 after moving to GPU in the training loop.
- phase is padded with -1, so padding is naturally masked like boundary bins.
- valid marks real timesteps before padding.
- target construction is intentionally left to the trainer because phase,
  gate-6, and multi-head experiments need different targets.
"""

import glob
import json
import os

import numpy as np
import torch
from torch.utils.data import Dataset


class ContinuousEventDataset(Dataset):
    """Variable-length continuous fixed-event episodes."""

    def __init__(self, data_dir):
        self.data_dir = data_dir
        self.file_list = sorted(glob.glob(os.path.join(data_dir, "**", "*.npz"), recursive=True))
        if not self.file_list:
            raise FileNotFoundError(f"No .npz files in {data_dir}")
        labels_path = os.path.join(data_dir, "labels.json")
        self.metadata = json.load(open(labels_path)) if os.path.exists(labels_path) else {}
        self.classes = self.metadata.get("classes", ["flat", "curved", "edge", "soft", "grid"])
        self.events_per_bin = int(self.metadata.get("events_per_bin", 0))
        print(f"Dataset: {len(self.file_list)} continuous episodes "
              f"(evN{self.events_per_bin or '?'})")

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, index):
        path = self.file_list[index]
        with np.load(path) as d:
            frames = torch.from_numpy(d["frames"])  # uint8, variable (T,2,H,W)
            phase = torch.from_numpy(d["phase"].astype(np.int64))
            surface = torch.tensor(int(d["surface"]), dtype=torch.long)
            length = int(d["length"])
        return {
            "frames": frames,
            "phase": phase,
            "surface": surface,
            "length": length,
            "path": path,
        }

    def lengths(self):
        """Read sequence lengths without loading frame tensors."""
        out = []
        for path in self.file_list:
            with np.load(path) as d:
                out.append(int(d["length"]))
        return out

    def surfaces(self):
        """Read surface labels without loading frame tensors."""
        out = []
        for path in self.file_list:
            with np.load(path) as d:
                out.append(int(d["surface"]))
        return out


def continuous_pad_collate(batch):
    """Pad variable-length episodes to the longest episode in this batch.

    Returns:
      frames  (B,Tmax,2,H,W) uint8 — cast to float32 in the training loop
      phase   (B,Tmax) int64, padded with -1
      surface (B,) int64
      valid   (B,Tmax) bool, True only for real unpadded timesteps
      lengths (B,) int64
      paths   list[str]
    """
    bsz = len(batch)
    lengths = torch.tensor([item["length"] for item in batch], dtype=torch.long)
    max_len = int(lengths.max().item())
    shape0 = batch[0]["frames"].shape
    frames = torch.zeros((bsz, max_len, *shape0[1:]), dtype=torch.uint8)
    phase = torch.full((bsz, max_len), -1, dtype=torch.long)
    valid = torch.zeros((bsz, max_len), dtype=torch.bool)

    for b, item in enumerate(batch):
        t = item["length"]
        frames[b, :t] = item["frames"]
        phase[b, :t] = item["phase"]
        valid[b, :t] = True

    return {
        "frames": frames,
        "phase": phase,
        "surface": torch.stack([item["surface"] for item in batch]),
        "valid": valid,
        "lengths": lengths,
        "paths": [item["path"] for item in batch],
    }


def make_gate6_target(phase, surface):
    """Build the 6-class idle-vs-touch-surface target from phase labels.

    Input phase values: -1 boundary, 0 idle_pre, 1 approach, 2 touch, 3 retreat.
    Output classes: 0 idle/non-contact, 1..5 flat/curved/edge/soft/grid.
    Padding remains -1.
    """
    target = torch.full_like(phase, -1)
    non_touch = (phase == 0) | (phase == 1) | (phase == 3)
    target[non_touch] = 0
    surface_col = surface.view(-1, 1).expand_as(phase)
    target[phase == 2] = 1 + surface_col[phase == 2]
    return target


def flat_masked_ce(logits, target, valid):
    """Naive mean CE over all valid labeled bins.

    This is the control condition: long/high-event clips and phases contribute
    proportionally more gradient. It is useful for the A/B but should not be
    the default deployment-training objective.
    """
    b, t, n = logits.shape
    mask = valid & (target >= 0)
    if int(mask.sum()) == 0:
        return torch.tensor(0.0, device=logits.device, requires_grad=True)
    return torch.nn.functional.cross_entropy(
        logits.reshape(b * t, n)[mask.reshape(b * t)],
        target.reshape(b * t)[mask.reshape(b * t)],
    )


def phase_balanced_ce(logits, target, phase, valid):
    """Equalize gradient by phase within each clip, then by clip.

    For every clip, compute mean CE separately inside each present phase
    (0/1/2/3), average those phase losses equally, then average clip losses
    equally. Long high-rate clips therefore do not dominate short clips, and
    the long uncapped touch phase does not dominate approach/retreat merely
    because it contains more fixed-event bins.
    """
    b, t, n = logits.shape
    mask = valid & (target >= 0) & (phase >= 0)
    if int(mask.sum()) == 0:
        return torch.tensor(0.0, device=logits.device, requires_grad=True)

    ce = torch.nn.functional.cross_entropy(
        logits.reshape(b * t, n),
        torch.clamp(target.reshape(b * t), min=0),
        reduction="none",
    ).reshape(b, t)

    clip_losses = []
    for bi in range(b):
        phase_losses = []
        for ph in (0, 1, 2, 3):
            m = mask[bi] & (phase[bi] == ph)
            if int(m.sum()) > 0:
                phase_losses.append(ce[bi][m].mean())
        if phase_losses:
            clip_losses.append(torch.stack(phase_losses).mean())
    if not clip_losses:
        return torch.tensor(0.0, device=logits.device, requires_grad=True)
    return torch.stack(clip_losses).mean()


def phase_weighted_ce(logits, target, phase, valid, weights):
    """Like phase_balanced_ce, but with configurable phase weights.

    weights are ordered by stored phase labels (idle_pre, approach, touch,
    retreat). Within each clip, phase losses are combined by those weights
    (renormalized over phases actually present), then clips are averaged
    equally. This lets touch remain important without letting its raw bin
    count decide the gradient.
    """
    b, t, n = logits.shape
    mask = valid & (target >= 0) & (phase >= 0)
    if int(mask.sum()) == 0:
        return torch.tensor(0.0, device=logits.device, requires_grad=True)

    ce = torch.nn.functional.cross_entropy(
        logits.reshape(b * t, n),
        torch.clamp(target.reshape(b * t), min=0),
        reduction="none",
    ).reshape(b, t)

    weights = torch.as_tensor(weights, dtype=torch.float32, device=logits.device)
    clip_losses = []
    for bi in range(b):
        terms = []
        ws = []
        for ph in range(4):
            m = mask[bi] & (phase[bi] == ph)
            if int(m.sum()) > 0 and float(weights[ph]) > 0.0:
                terms.append(ce[bi][m].mean() * weights[ph])
                ws.append(weights[ph])
        if terms:
            clip_losses.append(torch.stack(terms).sum() / torch.stack(ws).sum())
    if not clip_losses:
        return torch.tensor(0.0, device=logits.device, requires_grad=True)
    return torch.stack(clip_losses).mean()


def summarize_lengths(lengths):
    """Small helper for estimating padding/compute cost."""
    arr = np.asarray(lengths, dtype=np.int64)
    return {
        "count": int(len(arr)),
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "p90": float(np.percentile(arr, 90)),
        "min": int(arr.min()),
        "max": int(arr.max()),
    }
