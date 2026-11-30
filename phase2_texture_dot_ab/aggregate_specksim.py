"""Aggregate specksim results under the FIRST-WINDOW protocol (deployment-
realistic: decision from the first 200K events of contact; later windows
are unreliable anyway due to membrane-state carryover in the sim —
discovered 2026-11-29). Uses window[0] of every clip json, whether the
clip was evaluated multi-window or first-window-only.

    python aggregate_specksim.py
"""
import json, glob, os

VD = os.path.dirname(os.path.abspath(__file__))
CLASSES = ["flat", "curved", "edge", "soft", "grid"]

print(f"{'run':34s} {'clips':>6s}  acc     per-class (f c e s g)")
for run in sorted(glob.glob(os.path.join(VD, "runs", "*/"))):
    name = os.path.basename(run.rstrip("/"))
    if not os.path.exists(os.path.join(run, "best.pt")):
        continue
    clips = {}
    for cj in glob.glob(os.path.join(run, "specksim_clip*.json")):
        pos = int(cj.split("specksim_clip")[1].split(".json")[0])
        d = json.load(open(cj))
        if d["clips"]:
            clips[pos] = d["clips"][0]
    fj = os.path.join(run, "specksim_test_legacy_multiwindow.json")
    if os.path.exists(fj):
        for pos, c in enumerate(json.load(open(fj))["clips"]):
            clips.setdefault(pos, c)
    if not clips:
        continue
    # first-window protocol: vote = argmax of window[0] counts only
    results, n_ok = [], 0
    for pos, c in sorted(clips.items()):
        if not c.get("windows"):
            continue
        w0 = c["windows"][0]
        pred = max(range(len(w0)), key=lambda k: w0[k])
        ok = bool(pred == c["label"])
        n_ok += int(ok)
        results.append({"pos": pos, "clip": c["clip"], "label": c["label"],
                        "pred": pred, "ok": ok, "window0": w0})
    n = len(results)
    pc = {}
    for c in results:
        pc.setdefault(c["label"], []).append(int(c["ok"]))
    per = " ".join(str(sum(pc.get(k, []))) for k in range(5))
    done = "COMPLETE" if n >= 15 else f"{n}/15"
    print(f"{name:34s} {done:>6s}  {100*n_ok/max(n,1):.1f}%  {per}  ({n_ok}/{n})")
    if n >= 15:
        out = {"model": os.path.join(run, "best.pt"),
               "cond": name.split("_")[0], "split": "test",
               "protocol": "first-window-200K",
               "n_correct": n_ok, "n": n,
               "acc": 100.0 * n_ok / n, "clips": results}
        dst = os.path.join(run, "specksim_test.json")
        json.dump(out, open(dst, "w"), indent=2)
        print(f"  -> wrote {dst}")
