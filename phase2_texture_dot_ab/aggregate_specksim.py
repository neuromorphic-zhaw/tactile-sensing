"""Merge per-clip specksim_clip<N>.json results into specksim_test.json
per run dir. Run after sweep_specksim_parallel jobs finish (or anytime —
reports partial progress).

    python aggregate_specksim.py
"""
import json, glob, os

VD = os.path.dirname(os.path.abspath(__file__))
CLASSES = ["flat", "curved", "edge", "soft", "grid"]

print(f"{'run':34s} {'clips':>6s}  acc     per-class (f c e s g)")
for run in sorted(glob.glob(os.path.join(VD, "runs", "*/"))):
    name = os.path.basename(run.rstrip("/"))
    if os.path.exists(os.path.join(run, "specksim_test.json")):
        d = json.load(open(os.path.join(run, "specksim_test.json")))
        pc = {}
        for c in d["clips"]:
            pc.setdefault(c["label"], []).append(int(c["ok"]))
        per = " ".join(str(sum(pc.get(k, [0]))) for k in range(5))
        print(f"{name:34s} {'DONE':>6s}  {d['acc']:.1f}%  {per}")
        continue
    clips = sorted(glob.glob(os.path.join(run, "specksim_clip*.json")))
    if not clips:
        continue
    results = []
    for cj in clips:
        d = json.load(open(cj))
        results.extend(d["clips"])
    n_ok = sum(int(c["ok"]) for c in results)
    n = len(results)
    pc = {}
    for c in results:
        pc.setdefault(c["label"], []).append(int(c["ok"]))
    per = " ".join(str(sum(pc.get(k, [0]))) for k in range(5))
    done = "COMPLETE" if n >= 15 else f"{n}/15"
    print(f"{name:34s} {done:>6s}  {100*n_ok/max(n,1):.1f}%  {per}  ({n_ok}/{n})")
    if n >= 15:
        out = {"model": os.path.join(run, "best.pt"),
               "cond": name.split("_")[0], "split": "test",
               "window_events": 200000, "n_correct": n_ok, "n": n,
               "acc": 100.0 * n_ok / n, "clips": results,
               "aggregated_from": "per-clip parallel jobs"}
        dst = os.path.join(run, "specksim_test.json")
        json.dump(out, open(dst, "w"), indent=2)
        print(f"  -> wrote {dst}")
