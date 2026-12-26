"""Aggregate per-clip JSONs from validate_eventlevel_local.py.

Keeps SILICON / EMULATION / TORCH evaluation levels separate by construction:
the output path and summary both carry the engine level explicitly.

Example:
    python aggregate_eventlevel_local.py --engine chip --arch tex \
        --outdir validation_eventlevel --gains 1,0.8,1.2,1,1.3
"""

import argparse
import glob
import json
import os

import numpy as np

CLASSES = ["flat", "curved", "edge", "soft", "grid"]
PHASES = ["approach", "touch", "retreat"]


def phase_metrics(preds, trues):
    preds = np.asarray(preds); trues = np.asarray(trues)
    valid_true = trues >= 0
    scored = valid_true & (preds >= 0)
    out = {
        "acc_scored": float((preds[scored] == trues[scored]).mean() * 100) if scored.sum() else 0.0,
        "acc_all_valid_true_silent_wrong": float((preds[valid_true] == trues[valid_true]).mean() * 100) if valid_true.sum() else 0.0,
        "n_valid_true": int(valid_true.sum()),
        "n_scored": int(scored.sum()),
        "n_silent_valid": int((valid_true & (preds < 0)).sum()),
        "n_excluded": int((trues < 0).sum()),
    }
    cm = np.zeros((3, 3), dtype=np.int64)
    for a, b in zip(trues[scored], preds[scored]):
        cm[int(a), int(b)] += 1
    out["confusion_scored_rows_true"] = cm.tolist()
    out["per_phase"] = {}
    for ph, nm in enumerate(PHASES):
        ms = scored & (trues == ph)
        mv = valid_true & (trues == ph)
        out["per_phase"][nm] = {
            "acc_scored": float((preds[ms] == ph).mean() * 100) if ms.sum() else None,
            "acc_all_valid": float((preds[mv] == ph).mean() * 100) if mv.sum() else None,
            "scored": int(ms.sum()), "valid": int(mv.sum()),
        }
    return out


def aggregate_model(arch, model_dir, gains=None):
    files = sorted(glob.glob(os.path.join(model_dir, "clip*.json")))
    clips = []
    for f in files:
        try:
            d = json.load(open(f))
        except Exception:
            continue
        if "clip_pos" in d:
            clips.append(d)
    clips = sorted(clips, key=lambda d: d["clip_pos"])
    if not clips:
        return None
    out = {
        "engine": clips[0]["engine"], "arch": arch,
        "model": clips[0]["model"], "model_stem": clips[0]["model_stem"],
        "protocol": clips[0]["protocol"], "n_clips": len(clips),
        "complete_15": len(clips) == 15,
        "clips": clips,
    }
    if arch == "tex":
        labels = np.array([c["label"] for c in clips])
        preds = np.array([c["pred"] for c in clips])
        counts = np.array([c["counts"] for c in clips])
        cm = np.zeros((5, 5), dtype=np.int64)
        for a, b in zip(labels, preds):
            if b >= 0:
                cm[int(a), int(b)] += 1
        activity = []
        for c in clips:
            rows = np.array(c.get("per_slice_counts", []))
            if rows.size:
                active = np.where(rows.sum(axis=1) > 0)[0]
                last = int(active[-1]) if len(active) else -1
                activity.append({
                    "clip": c["clip"],
                    "active_slices": int(len(active)),
                    "n_slices": int(len(rows)),
                    "last_active_slice": last,
                    "silent_tail_fraction": float(1.0 - (last + 1) / len(rows)),
                })
        out.update({
            "acc": float((preds == labels).mean() * 100),
            "n_correct": int((preds == labels).sum()),
            "confusion_rows_true": cm.tolist(),
            "per_class_recall": {
                CLASSES[k]: float(cm[k, k] / max(cm[k].sum(), 1) * 100)
                for k in range(5)},
            "mean_output_spikes": float(counts.sum(axis=1).mean()),
            "median_output_spikes": float(np.median(counts.sum(axis=1))),
            "activity": activity,
            "mean_silent_tail_fraction": float(np.mean([
                a["silent_tail_fraction"] for a in activity])) if activity else None,
        })
        if gains is not None and len(gains) == 5:
            eff = counts * np.asarray(gains)
            gp = eff.argmax(axis=1)
            gcm = np.zeros((5, 5), dtype=np.int64)
            for a, b in zip(labels, gp):
                gcm[int(a), int(b)] += 1
            out["gains"] = list(gains)
            out["gained_acc"] = float((gp == labels).mean() * 100)
            out["gained_n_correct"] = int((gp == labels).sum())
            out["gained_confusion_rows_true"] = gcm.tolist()
            for c, p in zip(clips, gp):
                c["gained_pred"] = int(p)
    else:
        preds = np.concatenate([np.array(c["preds"]) for c in clips])
        trues = np.concatenate([np.array(c["trues"]) for c in clips])
        out.update(phase_metrics(preds, trues))
        out["per_clip"] = [{
            "clip": c["clip"], "clip_pos": c["clip_pos"], "surface": CLASSES[c["label"]],
            "acc_scored": c["acc_scored"],
            "acc_all_valid_true_silent_wrong": c["acc_all_valid_true_silent_wrong"],
            "n_scored": c["n_scored"], "n_valid_true": c["n_valid_true"],
        } for c in clips]
        out["mean_output_spikes_per_bin"] = float(np.mean([
            np.sum(np.array(c["nspikes"]), axis=1) for c in clips]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", choices=["specksim", "chip"], required=True)
    ap.add_argument("--arch", choices=["tex", "phase"], required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--gains", default="")
    args = ap.parse_args()
    gains = None
    if args.gains:
        gains = [float(x) for x in args.gains.split(",")]

    root = os.path.join(args.outdir, args.engine, args.arch)
    rows = []
    for model_dir in sorted(glob.glob(os.path.join(root, "*/"))):
        if not os.path.isdir(model_dir):
            continue
        res = aggregate_model(args.arch, model_dir.rstrip("/"), gains)
        if res is None:
            continue
        dst = os.path.join(model_dir, "summary.json")
        json.dump(res, open(dst, "w"), indent=2)
        rows.append(res)
        if args.arch == "tex":
            extra = f" gained={res['gained_acc']:.1f}%" if "gained_acc" in res else ""
            print(f"{res['model_stem']:24s} {res['n_clips']:2d}/15 "
                  f"raw={res['acc']:.1f}% ({res['n_correct']}/{res['n_clips']})"
                  f"{extra} meanOut={res['mean_output_spikes']:.0f}")
            print("  cm rows=true:", res["confusion_rows_true"])
        else:
            print(f"{res['model_stem']:24s} {res['n_clips']:2d}/15 "
                  f"scored={res['acc_scored']:.1f}% "
                  f"allvalid={res['acc_all_valid_true_silent_wrong']:.1f}% "
                  f"silent={res['n_silent_valid']}/{res['n_valid_true']}")
            print("  per-phase scored:",
                  {k: None if v['acc_scored'] is None else round(v['acc_scored'], 1)
                   for k, v in res["per_phase"].items()})
            print("  cm rows=true:", res["confusion_scored_rows_true"])
        print(f"  wrote {dst}")
    if not rows:
        print(f"no clip jsons under {root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
