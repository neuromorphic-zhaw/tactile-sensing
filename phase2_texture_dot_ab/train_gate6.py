"""Gate-6 trainer — USER DESIGN: idle-as-a-class surface classifier.

6 classes: 0=idle (approach+retreat merged — anything not-in-contact),
1..5 = flat/curved/edge/soft/grid (touch bins only). Hypothesis: the easy
idle class is learned fast and then stops producing gradient, so surface
discrimination does not collapse (unlike the 7-class phase+surface unified).

ORIGINAL header:
Unified streaming trainer — joint phase+surface classification (track 3).

Single 7-class per-timestep readout:
  0=approach 1=retreat 2=flat 3=curved 4=edge 5=soft 6=grid
Touch bins map to 2+surface_label; the phase gate falls out for free
(touch detected = any class >= 2). Same data as track 2 (phase npz bins
carry both per-bin phase and per-clip surface label).

ORIGINAL header below for reference:
Phase-recognition trainer — track 2 of phase2_texture_dot_ab.

Task: per-timestep temporal segmentation of the event stream into
approach (0) / touch (1) / retreat (2). Same verified 9-core backbone as
train_tex but WITHOUT temporal averaging — every count-bin gets its own
readout. Bins labeled -1 (join-straddlers) are masked out of loss+metrics.

Modes:
  baseline: stratified 14/3/3 per surface, per-surface breakdown at test
  LOSO:     --holdout N — train/val on the other 4 surfaces, test = ALL
            20 clips of surface N ("in general" generalization test)

    python train_phase.py --data ../data/phase2_texture_dot_ab/phase/evT166/dot \
        --out runs/ph_dot_base --epochs 100
    python train_phase.py --data ... --out runs/ph_dot_ho2 --holdout 2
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
from torch.utils.data import Dataset, DataLoader

PHASES = ["idle", "flat", "curved", "edge", "soft", "grid"]


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--holdout", type=int, default=-1, help="-1=baseline, else surface idx")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args()


class PhaseDataset(Dataset):
    """Roll+drop augmentation only — time-stretch would corrupt per-timestep
    phase labels; temporal roll is applied to frames AND labels together."""
    def __init__(self, data_dir):
        self.file_list = sorted(glob.glob(os.path.join(data_dir, "**/*.npz"),
                                          recursive=True))
        if not self.file_list:
            raise FileNotFoundError(f"No .npz files in {data_dir}")
        print(f"Dataset: {len(self.file_list)} samples")

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, index):
        with np.load(self.file_list[index]) as d:
            data = torch.from_numpy(d["frames"]).float()
            phase = torch.from_numpy(d["phase"].astype(np.int64))
            label = torch.tensor(int(d["label"]), dtype=torch.long)
        if torch.is_grad_enabled():
            if np.random.rand() > 0.5:
                k = int(np.random.randint(-12, 12))
                data = torch.roll(data, shifts=k, dims=0)
                phase = torch.roll(phase, shifts=k, dims=0)
            drop = (torch.rand_like(data) < 0.10).float()
            data = data * (1.0 - drop)
        # unified target: approach->0, retreat->1, touch->2+surface, -1 masked
        target = torch.full_like(phase, -1)
        target[phase == 0] = 0        # approach -> idle
        target[phase == 2] = 0        # retreat  -> idle (merged)
        target[phase == 1] = 1 + label  # touch -> surface class 1..5
        return torch.clamp(data, 0.0, 1.0), target, label


def _iaf(nt):
    return sl.IAFSqueeze(num_timesteps=nt, spike_threshold=1.0, min_v_mem=-1.0,
                         surrogate_grad_fn=sinabs.activation.PeriodicExponential())


class PhaseNet(nn.Module):
    """Verified 9-core topology, 3-way readout, PER-TIMESTEP logits."""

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
            nn.Linear(256, 6, bias=False),
            _iaf(nt),
        )
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, x):
        b, t, c, h, w = x.shape
        out = self.spiking_backbone(x.reshape(b * t, c, h, w))
        return out.reshape(b, t, -1)          # (b, t, 3) per-timestep logits


def masked_ce(logits, phase):
    """mean CE over valid (phase >= 0) timesteps."""
    b, t, n = logits.shape
    lp = logits.reshape(b * t, n)
    ph = phase.reshape(b * t)
    mask = ph >= 0
    if mask.sum() == 0:
        return torch.tensor(0.0, device=logits.device, requires_grad=True), mask
    return nn.functional.cross_entropy(lp[mask], ph[mask]), mask


def evaluate(model, loader, device):
    """returns overall acc, per-phase acc list, per-surface dict, preds"""
    model.eval()
    tot = correct = 0
    per_phase_t = np.zeros(6); per_phase_c = np.zeros(6)
    per_surf = {}
    all_p, all_t, all_l = [], [], []
    with torch.no_grad():
        for data, phase, label in loader:
            data, phase = data.to(device), phase.to(device)
            sinabs.utils.reset_states(model.spiking_backbone)
            logits = model(data)
            pred = logits.argmax(-1).cpu()
            mask = phase.cpu() >= 0
            correct += int(((pred == phase.cpu()) & mask).sum())
            tot += int(mask.sum())
            for ph in range(6):
                m = (phase.cpu() == ph)
                per_phase_t[ph] += int(m.sum())
                per_phase_c[ph] += int(((pred == ph) & m).sum())
            for s in range(5):
                ms = (label == s)
                if ms.sum() == 0: continue
                pm = mask[ms]
                d = per_surf.setdefault(s, [0, 0])
                d[0] += int(((pred[ms] == phase.cpu()[ms]) & pm).sum())
                d[1] += int(pm.sum())
            all_p.append(pred); all_t.append(phase.cpu()); all_l.append(label)
    acc = 100.0 * correct / max(tot, 1)
    per_phase = [100.0 * per_phase_c[i] / max(per_phase_t[i], 1) for i in range(6)]
    per_surf = {k: 100.0 * v[0] / max(v[1], 1) for k, v in per_surf.items()}
    return acc, per_phase, per_surf, (all_p, all_t, all_l)


def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    labels_json = os.path.join(args.data, "labels.json")
    classes = json.load(open(labels_json))["classes"] if os.path.exists(labels_json) \
        else ["flat", "curved", "edge", "soft", "grid"]

    full = PhaseDataset(args.data)
    # stratified indices per surface class (labels readable cheaply)
    per_class = {}
    for i, f in enumerate(full.file_list):
        with np.load(f) as d:
            per_class.setdefault(int(d["label"]), []).append(i)
    rng = np.random.RandomState(args.seed)

    if args.holdout >= 0:
        ho = args.holdout
        test_idx = sorted(per_class[ho])
        tr_idx, va_idx = [], []
        for cls in sorted(per_class):
            if cls == ho: continue
            idx = np.array(per_class[cls]); rng.shuffle(idx)
            ntr, nva = int(0.70 * len(idx)), int(0.15 * len(idx))
            tr_idx += idx[:ntr].tolist(); va_idx += idx[ntr:ntr + nva].tolist()
        split_note = f"LOSO holdout={classes[ho] if ho < len(classes) else ho}"
    else:
        tr_idx, va_idx, test_idx = [], [], []
        for cls in sorted(per_class):
            idx = np.array(per_class[cls]); rng.shuffle(idx)
            ntr, nva = int(0.70 * len(idx)), int(0.15 * len(idx))
            tr_idx += idx[:ntr].tolist(); va_idx += idx[ntr:ntr + nva].tolist()
            test_idx += idx[ntr + nva:].tolist()
        test_idx = sorted(test_idx)
        split_note = "baseline stratified"
    tr = torch.utils.data.Subset(full, sorted(tr_idx))
    va = torch.utils.data.Subset(full, sorted(va_idx))
    te = torch.utils.data.Subset(full, sorted(test_idx))
    json.dump({"test_indices": sorted(test_idx), "val_indices": sorted(va_idx),
               "train_indices": sorted(tr_idx), "seed": args.seed,
               "holdout": args.holdout, "split": split_note},
              open(os.path.join(args.out, "split.json"), "w"))

    loader_args = dict(batch_size=args.batch, num_workers=4, pin_memory=True,
                       persistent_workers=True)
    train_loader = DataLoader(tr, shuffle=True, drop_last=True, **loader_args)
    val_loader = DataLoader(va, shuffle=False, drop_last=False, **loader_args)
    test_loader = DataLoader(te, shuffle=False, drop_last=False, **loader_args)
    print(f"Classes {classes} | split {len(tr)}/{len(va)}/{len(te)} | {split_note}")

    with np.load(full.file_list[0]) as d0:
        nt = int(d0["frames"].shape[0])
    print(f"nt={nt} steps (stride 1 — full temporal resolution)")
    model = PhaseNet(nt).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    best_val, best_path = -1.0, os.path.join(args.out, "best.pt")
    t_start = time.time()
    for epoch in range(args.epochs):
        model.train()
        t0 = time.time()
        tot_loss, nb = 0.0, 0
        for data, phase, label in train_loader:
            data, phase = data.to(device), phase.to(device)
            sinabs.utils.reset_states(model.spiking_backbone)
            loss, _ = masked_ce(model(data), phase)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot_loss += loss.item(); nb += 1
        vacc, _, _, _ = evaluate(model, val_loader, device)
        marker = ""
        if vacc > best_val:
            best_val = vacc
            torch.save(model.state_dict(), best_path)
            marker = "  [BEST]"
        print(f"ep {epoch+1:03d}/{args.epochs} | loss {tot_loss/max(nb,1):.4f} | "
              f"val {vacc:.2f}% | best {best_val:.2f}% | "
              f"{time.time()-t0:.0f}s{marker}", flush=True)
        scheduler.step()

    sd = torch.load(best_path, map_location=device)
    model.load_state_dict({k: v for k, v in sd.items() if not k.endswith(".v_mem")},
                          strict=False)
    acc, per_phase, per_surf, (ap, at, al) = evaluate(model, test_loader, device)
    print(f"\nFINAL TEST ACCURACY (per-timestep): {acc:.2f}%")
    print("per-class:", {PHASES[i]: f"{per_phase[i]:.1f}%" for i in range(6)})
    print("per-surface:", {classes[k]: f"{v:.1f}%" for k, v in sorted(per_surf.items())})
    json.dump({"best_val_acc": best_val, "test_acc": acc,
               "per_class": dict(zip(PHASES, per_phase)),
               "per_surface": {classes[k]: per_surf[k] for k in sorted(per_surf)},
               "holdout": args.holdout, "split": split_note,
               "data": args.data, "seed": args.seed},
              open(os.path.join(args.out, "metrics.json"), "w"), indent=2)
    torch.save({"preds": ap, "trues": at, "labels": al},
               os.path.join(args.out, "test_predictions.pt"))
    print(f"total {(time.time()-t_start)/60:.1f} min")


if __name__ == "__main__":
    main()
