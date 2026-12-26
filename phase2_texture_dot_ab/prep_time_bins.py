"""h5 -> fixed-duration time-binned npz for the slide/shear-state dataset.

This is the rate-preserving counterpart to prep_count_bins.py. Count bins give
every clip the same number of events per bin, which is useful for texture but
normalizes away the absolute event-rate differences that are physically
relevant during sliding. Here each bin spans the same wall-clock interval in
every clip, so high-rate drags produce denser occupancy rasters than low-rate
holds.

The slide clips are already whole-behavior recordings trimmed by the 10 s
hard-stop recorder, so no phase slicing is needed. The recorder does not store
the acquisition start in hardware-clock units; bin zero therefore starts at
the first retained event timestamp. In these recordings contact is already
established before SPACE, so that offset is expected to be small.

Output contract matches prep_count_bins.py/train_tex.py:
'frames' (T,2,128,128) uint8 binary occupancy + integer 'label'.

Usage:
    python prep_time_bins.py --src ../data/phase2_texture_dot_ab/dataset_slide_raw/nodot \
        --dst ../data/phase2_texture_dot_ab/slide/timeT166/nodot --bins 166 --duration_s 10
"""

import argparse
import glob
import json
import os

import h5py
import numpy as np


def clip_to_time_frames(x, y, p, t, n_bins, duration_s, start_offset_s=0.0, sensor=128):
    x, y, p, t = map(np.asarray, (x, y, p, t))
    frames = np.zeros((n_bins, 2, sensor, sensor), dtype=np.uint8)
    if len(x) == 0:
        return frames, 0

    t0 = int(t[0])
    rel_s = (t - t0).astype(np.float64) / 1e6 - start_offset_s
    valid = (rel_s >= 0.0) & (rel_s < duration_s)
    if not np.any(valid):
        return frames, 0

    xv = np.clip(x[valid], 0, sensor - 1)
    yv = np.clip(y[valid], 0, sensor - 1)
    pv = (p[valid] > 0).astype(np.uint8)  # channel 0 = OFF, channel 1 = ON
    bidx = np.floor(rel_s[valid] / duration_s * n_bins).astype(np.int64)
    bidx = np.clip(bidx, 0, n_bins - 1)

    np.add.at(frames, (bidx, pv, yv, xv), 1)
    frames[frames > 1] = 1  # occupancy clamp -> binary frames
    return frames, int(np.sum(valid))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="dataset_slide_raw/<condition> dir")
    ap.add_argument("--dst", required=True, help="output npz dir (per condition)")
    ap.add_argument("--bins", type=int, default=166)
    ap.add_argument("--duration_s", type=float, default=10.0)
    ap.add_argument("--start_offset_s", type=float, default=0.0)
    ap.add_argument("--max_per_class", type=int, default=0,
                    help="cap clips per class; 0 means no cap")
    ap.add_argument("--classes", default="hold_wiggle,slide",
                    help="comma list; order defines label ids. Ignored if labels.json exists in src.")
    args = ap.parse_args()

    labels_json = os.path.join(args.src, "labels.json")
    if os.path.exists(labels_json):
        classes = json.load(open(labels_json))["classes"]
    else:
        classes = [c.strip() for c in args.classes.split(",") if c.strip()]
    label_of = {c: i for i, c in enumerate(classes)}

    os.makedirs(args.dst, exist_ok=True)
    json.dump({"classes": classes, "mode": "fixed_time_bins", "bins": args.bins,
               "duration_s": args.duration_s, "start_offset_s": args.start_offset_s},
              open(os.path.join(args.dst, "labels.json"), "w"))

    h5s = sorted(glob.glob(os.path.join(args.src, "**", "*.h5"), recursive=True))
    if not h5s:
        raise FileNotFoundError(f"No .h5 under {args.src}")

    n_done = n_skip = n_events_raw = n_events_used = 0
    per_class_count = {}
    for path in h5s:
        cls = os.path.basename(os.path.dirname(path))
        if args.max_per_class and per_class_count.get(cls, 0) >= args.max_per_class:
            continue
        if cls not in label_of:
            print(f"  skip (class '{cls}' not in label map): {path}")
            n_skip += 1
            continue
        with h5py.File(path) as f:
            x, y, p, t = f["x"][:], f["y"][:], f["p"][:], f["t"][:]
        frames, n_used = clip_to_time_frames(
            x, y, p, t, args.bins, args.duration_s, args.start_offset_s)
        out_dir = os.path.join(args.dst, cls)
        os.makedirs(out_dir, exist_ok=True)
        out = os.path.join(out_dir, os.path.basename(path).replace(".h5", ".npz"))
        np.savez_compressed(out, frames=frames, label=np.int64(label_of[cls]))
        per_class_count[cls] = per_class_count.get(cls, 0) + 1
        n_done += 1
        n_events_raw += len(x)
        n_events_used += n_used
        print(f"  {os.path.basename(path)} -> {out}  ({n_used:,}/{len(x):,} events binned, label={label_of[cls]})")

    print(f"\nDone: {n_done} clips rasterized ({args.bins} fixed-time bins over "
          f"{args.duration_s:g}s), {n_skip} skipped.")
    print(f"Events retained inside nominal windows: {n_events_used:,}/{n_events_raw:,}")
    print(f"Label map: {label_of}")


if __name__ == "__main__":
    main()
