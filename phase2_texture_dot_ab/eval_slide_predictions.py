"""Direction-aware evaluation for binary slide/shear-state runs.

train_tex.py already reports overall hold_wiggle/slide accuracy, but the slide
dataset is deliberately direction-balanced and left drags are much weaker than
right/up/down drags. This script therefore breaks test recall down by drag
direction and writes slide_direction_metrics.json into the run directory.

Usage:
    python eval_slide_predictions.py \
        --run runs/nodot_slide_evT166_s2 \
        --data ../data/phase2_texture_dot_ab/slide/evT166/nodot
"""

import argparse
import glob
import json
import os
import re

import numpy as np


def direction_of(path):
    base = os.path.basename(path)
    if "hold_wiggle" in base:
        return "hold"
    m = re.search(r"slide_flat_(left|right|up|down)_", base)
    return m.group(1) if m else "unknown_slide"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--data", required=True)
    args = ap.parse_args()

    pred_path = os.path.join(args.run, "test_predictions.npz")
    split_path = os.path.join(args.run, "split.json")
    if not os.path.exists(pred_path):
        raise FileNotFoundError(pred_path)
    if not os.path.exists(split_path):
        raise FileNotFoundError(split_path)

    files = sorted(glob.glob(os.path.join(args.data, "**", "*.npz"), recursive=True))
    if not files:
        raise FileNotFoundError(f"No npz files under {args.data}")

    split = json.load(open(split_path))
    classes = split["classes"]
    with np.load(pred_path) as z:
        y_true = z["y_true"].astype(int)
        y_pred = z["y_pred"].astype(int)
        test_indices = z["test_indices"].astype(int)

    if len(y_true) != len(test_indices):
        raise ValueError("prediction rows do not align with test indices")

    rows = []
    for i, yt, yp in zip(test_indices, y_true, y_pred):
        rows.append({
            "index": int(i),
            "file": os.path.basename(files[int(i)]),
            "direction": direction_of(files[int(i)]),
            "true": classes[int(yt)],
            "pred": classes[int(yp)],
            "correct": bool(yt == yp),
        })

    overall = 100.0 * np.mean([r["correct"] for r in rows])
    by_direction = {}
    for d in sorted({r["direction"] for r in rows}):
        rr = [r for r in rows if r["direction"] == d]
        by_direction[d] = {
            "n": len(rr),
            "acc": 100.0 * float(np.mean([r["correct"] for r in rr])),
            "errors": [r["file"] for r in rr if not r["correct"]],
        }

    cm = np.zeros((len(classes), len(classes)), dtype=int)
    for yt, yp in zip(y_true, y_pred):
        cm[int(yt), int(yp)] += 1

    metrics = {
        "run": args.run,
        "data": args.data,
        "overall_acc": float(overall),
        "n_test": len(rows),
        "classes": classes,
        "confusion_rows_true": cm.tolist(),
        "by_direction": by_direction,
        "rows": rows,
    }
    out = os.path.join(args.run, "slide_direction_metrics.json")
    json.dump(metrics, open(out, "w"), indent=2)

    print(f"overall {overall:.2f}% ({sum(r['correct'] for r in rows)}/{len(rows)})")
    print("confusion rows=true:", classes)
    print(cm)
    for d, m in sorted(by_direction.items()):
        print(f"{d:12s} {m['acc']:6.2f}%  n={m['n']:2d}  errors={m['errors']}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
