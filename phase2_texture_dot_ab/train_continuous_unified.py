"""train_continuous_unified.py — continuous fixed-event unified trainer.

Experimental continuation of the track-3 unified model, but trained on full
continuous episodes rasterized into fixed-event-count windows:

    approach/non-contact -> touch-surface -> retreat

Single 7-class per-timestep readout:
  0 = approach/non-contact
  1 = retreat
  2..6 = flat/curved/edge/soft/grid during touch

The dataset is variable-length. Batches are padded only to the longest clip in
that batch; IAFSqueeze num_timesteps is adjusted dynamically before every
forward pass. Padded timesteps are masked out of loss and metrics.

Two loss modes:
  flat     — naive mean over all valid bins: long/high-event clips dominate
  balanced — mean phase loss per clip, then mean clip loss

Example:
    python train_continuous_unified.py \
        --data ../data/phase2_texture_dot_ab/continuous/evN2000/dot \
        --out runs/cont_dot_evN2000_u7_bal --loss balanced --batch 4
"""

import argparse
import glob
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import sinabs
import sinabs.layers as sl
from torch.utils.data import DataLoader, Subset

from continuous_dataset import (
    ContinuousEventDataset,
    continuous_pad_collate,
    flat_masked_ce,
    phase_balanced_ce,
    phase_weighted_ce,
)

CLASSES7 = ["approach", "retreat", "flat", "curved", "edge", "soft", "grid"]
SURFACES = ["flat", "curved", "edge", "soft", "grid"]


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--loss", choices=["flat", "balanced", "weighted"], default="balanced")
    ap.add_argument("--phase_weights", default="0,0.25,0.5,0.25",
                    help="comma weights for stored phases idle_pre,approach,touch,retreat; used only with --loss weighted")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--drop", type=float, default=0.10,
                    help="binary occupancy dropout during training; no temporal roll")
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args()


def make_unified7_target(phase, surface):
    """Map stored phase labels to the 7-class unified target.

    Stored phase: -1 boundary, 0 idle_pre, 1 approach, 2 touch, 3 retreat.
    Target: 0 approach/non-contact, 1 retreat, 2..6 touch surfaces.
    """
    target = torch.full_like(phase, -1)
    target[(phase == 0) | (phase == 1)] = 0
    target[phase == 3] = 1
    surface_col = surface.view(-1, 1).expand_as(phase)
    target[phase == 2] = 2 + surface_col[phase == 2]
    return target


def parse_phase_weights(text):
    # Slurm --export treats commas specially, so semicolon-separated values
    # are also accepted here.
    vals = [float(x.strip()) for x in text.replace(";", ",").split(",")]
    if len(vals) != 4:
        raise ValueError("--phase_weights must contain exactly 4 comma-separated values")
    if any(v < 0 for v in vals) or sum(vals) <= 0:
        raise ValueError("--phase_weights must be non-negative with positive sum")
    return vals


def set_num_timesteps(model, nt):
    """Adjust every IAFSqueeze layer for this batch's padded length."""
    for m in model.modules():
        if isinstance(m, sl.IAFSqueeze):
            m.num_timesteps = int(nt)


def _iaf(nt):
    return sl.IAFSqueeze(num_timesteps=nt, spike_threshold=1.0, min_v_mem=-1.0,
                         surrogate_grad_fn=sinabs.activation.PeriodicExponential())


class ContinuousUnifiedNet(nn.Module):
    """Verified 9-core topology with 7-way per-timestep unified readout."""

    def __init__(self, nt):
        super().__init__()
        self.spiking_backbone = nn.Sequential(
            nn.Conv2d(2, 16, kernel_size=4, stride=2, padding=1, bias=False),
            _iaf(nt),
            nn.Conv2d(16, 64, kernel_size=4, stride=2, padding=1, bias=False),
            _iaf(nt),
            nn.Conv2d(64, 32, kernel_size=4, stride=2, padding=1, bias=False),
            _iaf(nt),
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1, bias=False),
            _iaf(nt),
            nn.Conv2d(32, 32, kernel_size=4, stride=2, padding=1, bias=False),
            _iaf(nt),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1, bias=False),
            _iaf(nt),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1, bias=False),
            _iaf(nt),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1, bias=False),
            _iaf(nt),
            nn.AvgPool2d(2, 2),
            nn.Flatten(),
            nn.Linear(256, 7, bias=False),
            _iaf(nt),
        )
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, x):
        b, t, c, h, w = x.shape
        out = self.spiking_backbone(x.reshape(b * t, c, h, w))
        return out.reshape(b, t, -1)  # (b,t,7)


def forward_batch(model, data, device, drop=0.0):
    """Move/cast one uint8 batch, optionally dropout active pixels, forward."""
    data = data.to(device, non_blocking=True).float()
    if drop > 0.0:
        keep = (torch.rand_like(data) >= drop).float()
        data = data * keep
    set_num_timesteps(model, data.shape[1])
    sinabs.utils.reset_states(model.spiking_backbone)
    return model(data)


def metric_bundle(confusion):
    """Compute exact, phase-group, surface, and false-firing metrics."""
    confusion = confusion.astype(np.int64)
    total = int(confusion.sum())
    correct = int(np.trace(confusion))
    overall = 100.0 * correct / max(total, 1)
    rows = confusion.sum(1)
    per_class = {}
    for i, name in enumerate(CLASSES7):
        per_class[name] = 100.0 * confusion[i, i] / max(int(rows[i]), 1)

    approach_total = int(rows[0])
    retreat_total = int(rows[1])
    touch_rows = rows[2:]
    touch_total = int(touch_rows.sum())
    noncontact_total = approach_total + retreat_total

    touch_exact = int(np.trace(confusion[2:, 2:]))
    touch_detected = int(confusion[2:, 2:].sum())
    noncontact_as_surface = int(confusion[:2, 2:].sum())

    approach_acc = 100.0 * confusion[0, 0] / max(approach_total, 1)
    retreat_acc = 100.0 * confusion[1, 1] / max(retreat_total, 1)
    surface_touch_acc = 100.0 * touch_exact / max(touch_total, 1)
    contact_acc = 100.0 * touch_detected / max(touch_total, 1)
    false_surface_noncontact = 100.0 * noncontact_as_surface / max(noncontact_total, 1)
    touch_as_noncontact = 100.0 * int(confusion[2:, :2].sum()) / max(touch_total, 1)

    # Diagnostic equal-phase score. Useful for inspection, but too permissive
    # toward degenerate non-contact-only models to be the checkpoint criterion.
    balanced_score = (approach_acc + retreat_acc + surface_touch_acc) / 3.0

    # Checkpoint selection: prioritize the hard deployment-relevant behavior.
    # A model that never emits surface classes cannot score highly merely by
    # recognizing approach/retreat.
    selection_score = (0.50 * surface_touch_acc +
                       0.20 * contact_acc +
                       0.15 * approach_acc +
                       0.15 * retreat_acc)

    return {
        "overall_acc": overall,
        "balanced_score": balanced_score,
        "selection_score": selection_score,
        "per_class": per_class,
        "approach_acc": approach_acc,
        "retreat_acc": retreat_acc,
        "surface_touch_acc": surface_touch_acc,
        "contact_acc": contact_acc,
        "false_surface_noncontact": false_surface_noncontact,
        "touch_as_noncontact": touch_as_noncontact,
        "counts": {
            "total": total,
            "approach": approach_total,
            "retreat": retreat_total,
            "touch": touch_total,
        },
    }


def evaluate(model, loader, device):
    model.eval()
    confusion = np.zeros((7, 7), dtype=np.int64)
    saved = {"preds": [], "targets": [], "valid": [], "surfaces": [], "paths": []}
    with torch.no_grad():
        for batch in loader:
            phase = batch["phase"].to(device)
            surface = batch["surface"].to(device)
            valid = batch["valid"].to(device)
            target = make_unified7_target(phase, surface)
            logits = forward_batch(model, batch["frames"], device, drop=0.0)
            pred = logits.argmax(-1)
            mask = valid & (target >= 0)
            tcpu = target[mask].cpu().numpy()
            pcpu = pred[mask].cpu().numpy()
            for t, p in zip(tcpu, pcpu):
                confusion[int(t), int(p)] += 1
            saved["preds"].append(pred.cpu())
            saved["targets"].append(target.cpu())
            saved["valid"].append(valid.cpu())
            saved["surfaces"].append(surface.cpu())
            saved["paths"].extend(batch["paths"])
    return metric_bundle(confusion), confusion, saved


def stratified_split(full, seed):
    per_class = {}
    for i, f in enumerate(full.file_list):
        with np.load(f) as d:
            per_class.setdefault(int(d["surface"]), []).append(i)
    rng = np.random.RandomState(seed)
    tr_idx, va_idx, test_idx = [], [], []
    for cls in sorted(per_class):
        idx = np.array(per_class[cls])
        rng.shuffle(idx)
        ntr, nva = int(0.70 * len(idx)), int(0.15 * len(idx))
        tr_idx += idx[:ntr].tolist()
        va_idx += idx[ntr:ntr + nva].tolist()
        test_idx += idx[ntr + nva:].tolist()
    return sorted(tr_idx), sorted(va_idx), sorted(test_idx)


def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    full = ContinuousEventDataset(args.data)
    tr_idx, va_idx, test_idx = stratified_split(full, args.seed)
    json.dump({"test_indices": test_idx, "val_indices": va_idx,
               "train_indices": tr_idx, "seed": args.seed,
               "split": "baseline stratified"},
              open(os.path.join(args.out, "split.json"), "w"))

    tr = Subset(full, tr_idx)
    va = Subset(full, va_idx)
    te = Subset(full, test_idx)
    loader_args = dict(batch_size=args.batch, num_workers=4, pin_memory=True,
                       persistent_workers=True, collate_fn=continuous_pad_collate)
    train_loader = DataLoader(tr, shuffle=True, drop_last=True, **loader_args)
    val_loader = DataLoader(va, shuffle=False, drop_last=False, **loader_args)
    test_loader = DataLoader(te, shuffle=False, drop_last=False, **loader_args)
    print(f"split {len(tr)}/{len(va)}/{len(te)} | target unified7 | loss={args.loss}")

    lengths = full.lengths()
    max_len = max(lengths)
    print(f"variable lengths: min={min(lengths)} mean={np.mean(lengths):.1f} max={max_len}")
    model = ContinuousUnifiedNet(max_len).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    phase_weights = parse_phase_weights(args.phase_weights)
    print(f"selection=50% surfaceTouch + 20% contact + 15% approach + 15% retreat | "
          f"phase_weights={phase_weights}")

    best_score, best_path = -1.0, os.path.join(args.out, "best.pt")
    last_path = os.path.join(args.out, "last.pt")
    t_start = time.time()
    for epoch in range(args.epochs):
        model.train()
        t0 = time.time()
        tot_loss, nb = 0.0, 0
        for batch in train_loader:
            phase = batch["phase"].to(device)
            surface = batch["surface"].to(device)
            valid = batch["valid"].to(device)
            target = make_unified7_target(phase, surface)
            logits = forward_batch(model, batch["frames"], device, drop=args.drop)
            if args.loss == "flat":
                loss = flat_masked_ce(logits, target, valid)
            elif args.loss == "weighted":
                loss = phase_weighted_ce(logits, target, phase, valid, phase_weights)
            else:
                loss = phase_balanced_ce(logits, target, phase, valid)
            opt.zero_grad()
            loss.backward()
            if args.grad_clip and args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()
            tot_loss += loss.item()
            nb += 1

        vm, _, _ = evaluate(model, val_loader, device)
        score = vm["selection_score"]
        marker = ""
        if score > best_score:
            best_score = score
            torch.save(model.state_dict(), best_path)
            marker = "  [BEST]"
        torch.save(model.state_dict(), last_path)
        print(f"ep {epoch+1:03d}/{args.epochs} | loss {tot_loss/max(nb,1):.4f} | "
              f"val {vm['overall_acc']:.2f}% | sel {score:.2f}% | eq3 {vm['balanced_score']:.2f}% | "
              f"surfTouch {vm['surface_touch_acc']:.2f}% | contact {vm['contact_acc']:.2f}% | "
              f"falseSurf {vm['false_surface_noncontact']:.2f}% | "
              f"best {best_score:.2f}% | {time.time()-t0:.0f}s{marker}",
              flush=True)
        scheduler.step()

    sd = torch.load(best_path, map_location=device)
    model.load_state_dict({k: v for k, v in sd.items() if not k.endswith(".v_mem")},
                          strict=False)
    tm, confusion, saved = evaluate(model, test_loader, device)
    print(f"\nFINAL TEST overall exact: {tm['overall_acc']:.2f}%")
    print(f"selection score: {tm['selection_score']:.2f}%")
    print(f"equal-3 diagnostic: {tm['balanced_score']:.2f}%")
    print(f"surface-within-touch: {tm['surface_touch_acc']:.2f}%")
    print(f"contact detection: {tm['contact_acc']:.2f}%")
    print(f"false surface during non-contact: {tm['false_surface_noncontact']:.2f}%")
    print("per-class:", {k: f"{v:.1f}%" for k, v in tm["per_class"].items()})

    metrics = {
        "best_val_score": best_score,
        "loss_mode": args.loss,
        "phase_weights": phase_weights,
        "selection_score_definition": "0.50*surface_touch + 0.20*contact + 0.15*approach + 0.15*retreat",
        "target": "unified7",
        "data": args.data,
        "seed": args.seed,
        "epochs": args.epochs,
        "batch": args.batch,
        "drop": args.drop,
        "test": tm,
        "confusion": confusion.tolist(),
    }
    json.dump(metrics, open(os.path.join(args.out, "metrics.json"), "w"), indent=2)
    np.save(os.path.join(args.out, "confusion.npy"), confusion)
    torch.save(saved, os.path.join(args.out, "test_predictions.pt"))
    print(f"total {(time.time()-t_start)/60:.1f} min")


if __name__ == "__main__":
    main()
