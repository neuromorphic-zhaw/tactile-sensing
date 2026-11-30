"""merge per-clip specksim_clip*.json into per-run specksim_test.json"""
import glob, json, os
import numpy as np
for run_dir in sorted(glob.glob("runs/ph_*")):
    clips = sorted(glob.glob(os.path.join(run_dir, "specksim_clip*.json")))
    if not clips: continue
    split = json.load(open(os.path.join(run_dir, "split.json")))
    ntest = len(split["test_indices"])
    if len(clips) < ntest: continue  # wait for completion
    results = [json.load(open(c)) for c in clips]
    allp = np.concatenate([np.array(r["preds"]) for r in results])
    allt = np.concatenate([np.array(r["trues"]) for r in results])
    v = (allt >= 0) & (allp >= 0)
    overall = float((allp[v] == allt[v]).mean() * 100)
    per_phase = {}
    for ph, nm in enumerate(["approach", "touch", "retreat"]):
        m = (allt == ph) & v
        per_phase[nm] = float((allp[m] == ph).mean() * 100) if m.sum() else 0.0
    cm = np.zeros((3, 3), dtype=int)
    for a, b in zip(allt[v], allp[v]): cm[a, b] += 1
    out = dict(overall_acc=overall, per_phase=per_phase,
               cm=cm.tolist(), n_clips=len(results),
               per_clip=[{k: r[k] for k in ("clip", "acc", "label")} for r in results])
    json.dump(out, open(os.path.join(run_dir, "specksim_test.json"), "w"), indent=2)
    print(f"{os.path.basename(run_dir):22s} {overall:.1f}% | appr {per_phase['approach']:.0f} touch {per_phase['touch']:.0f} retr {per_phase['retreat']:.0f}")
