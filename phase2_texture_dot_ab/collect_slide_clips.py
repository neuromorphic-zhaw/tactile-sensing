"""Merge per-clip specksim_clipN.json files into specksim_test.json per run,
then regenerate SLIDE_RESULTS.md."""
import glob, json, os
VD = os.path.dirname(os.path.abspath(__file__))
for d in sorted(glob.glob(os.path.join(VD, "runs", "nodot_slide_*"))):
    clips = sorted(glob.glob(os.path.join(d, "specksim_clip*.json")),
                   key=lambda p: int(p.split("clip")[-1].split(".")[0]))
    if not clips:
        continue
    merged, n_ok = [], 0
    for p in clips:
        j = json.load(open(p))
        cs = j.get("clips", [])
        merged.extend(cs)
        n_ok += sum(1 for c in cs if c.get("ok"))
    out = {"model": os.path.join(d, "best.pt"), "split": "test",
           "time_compress": json.load(open(clips[0])).get("time_compress"),
           "n_correct": n_ok, "n": len(merged),
           "acc": 100.0 * n_ok / max(len(merged), 1), "clips": merged}
    dst = os.path.join(d, "specksim_test.json")
    json.dump(out, open(dst, "w"), indent=2)
    print(f"{os.path.basename(d)}: {n_ok}/{len(merged)} = {out['acc']:.1f}%")
os.system(f"python3 {VD}/aggregate_slide_results.py")
