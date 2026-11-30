"""Harvest phase-recognition results with the confusion structure that matters
for deployment: the system must detect contact onset (approach->touch) and
release (touch->retreat); during touch the OBJECT classifier runs.

Key questions:
  1. contact detection: how cleanly is touch separated from approach+retreat?
  2. approach vs retreat: are the two non-contact motion states distinguishable
     at all? (they differ only in temporal direction — the hard test of
     whether the stateful network uses temporal context)

usage: python analyze_phase_confusion.py  (scans all runs/ph_* with predictions)
"""
import glob, json, os
import numpy as np
import torch

PH = ["appr", "touch", "retr"]
rows = []
for pp in sorted(glob.glob("runs/ph_*/test_predictions.pt")):
    run = os.path.basename(os.path.dirname(pp))
    d = torch.load(pp, weights_only=False)
    cm = np.zeros((3, 3), dtype=int)   # true x pred
    for p, t in zip(d["preds"], d["trues"]):
        p = p.numpy(); t = t.numpy()
        v = t >= 0
        for a, b in zip(t[v], p[v]):
            cm[a, b] += 1
    frac = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    mpath = os.path.join(os.path.dirname(pp), "metrics.json")
    m = json.load(open(mpath)) if os.path.exists(mpath) else {}
    rows.append((run, cm, frac, m))

print(f"{'run':22s} {'acc':>6s} | per-phase acc: appr/touch/retr | confusion matrix (rows=true)")
for run, cm, frac, m in rows:
    acc = m.get("test_acc", 0)
    pph = m.get("per_phase", {})
    print(f"\n{run:22s} {acc:5.1f}% | {pph.get('approach',0):5.1f} {pph.get('touch',0):5.1f} {pph.get('retreat',0):5.1f}")
    print("              pred->  appr  touch  retr")
    for i, ph in enumerate(PH):
        print(f"  true {ph:6s}      {frac[i,0]*100:5.1f} {frac[i,1]*100:5.1f} {frac[i,2]*100:5.1f}   (n={cm[i].sum()})")
    # the key numbers
    ar = frac[0, 2] + frac[2, 0]   # approach<->retreat cross-confusion
    contact_detect = frac[1, 1]
    print(f"  >> approach<->retreat cross-confusion: {ar/2*100:.1f}% avg | contact detection: {contact_detect*100:.1f}%")
    json.dump({"cm": cm.tolist(), "cm_frac": frac.tolist()},
              open(os.path.join("runs", run, "phase_confusion.json"), "w"))
print("\n(confusion matrices written per-run: phase_confusion.json)")
