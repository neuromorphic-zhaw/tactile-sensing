"""prep_continuous_evN.py — build CONTINUOUS fixed-event-count datasets.

One output sample = one full recorded episode in original order:

    pre-approach -> approach -> touch -> retreat

Unlike prep_phase_bins.py, this script does not remove dead zones, cap the
contact phase, or rearrange/concatenate segments. Events are chunked into
non-overlapping windows of exactly N events. Because clips contain different
numbers of events, the number of bins varies from clip to clip.

Per-bin labels:
  -1 = boundary/unknown (bin straddles a phase transition; mask it)
   0 = idle_pre       [clip start, approach)
   1 = approach       [approach, touch)
   2 = touch          [touch, retreat)       — full uncapped contact
   3 = retreat        [retreat, clip end)

The final partial window (< N events) is dropped so every stored bin has
exactly the same number of input events. Its size is recorded as
remainder_events.

Output npz per clip:
  frames  (T,2,128,128) uint8 binary occupancy
  phase   (T,) int8
  surface () int64
  length  () int32, equal to T
  events_per_bin () int32
  bin_start/bin_end (T,) int64 event indices into the original stream
  remainder_events () int32

Usage:
    python prep_continuous_evN.py \
        --src ../data/phase2_texture_dot_ab/dataset_tex_raw/dot \
        --dst ../data/phase2_texture_dot_ab/continuous/evN2000/dot \
        --events_per_bin 2000
"""

import argparse
import glob
import json
import os

import h5py
import numpy as np

PHASE_LABELS = {
    "-1": "boundary_masked",
    "0": "idle_pre",
    "1": "approach",
    "2": "touch",
    "3": "retreat",
}


def clip_to_fixed_count_frames(x, y, p, events_per_bin, sensor=128):
    """Rasterize non-overlapping fixed-count event windows.

    Returns frames (n_bins,2,sensor,sensor), starts, ends, remainder.
    Only full windows are rasterized; the final partial window is dropped.
    """
    n = len(x)
    n_bins = n // events_per_bin
    frames = np.zeros((n_bins, 2, sensor, sensor), dtype=np.uint8)
    if n_bins == 0:
        return frames, np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64), n

    x = np.asarray(x)
    y = np.asarray(y)
    p = np.asarray(p)
    uniq = np.unique(p)
    p_bin = (p == uniq.max()).astype(np.uint8)

    starts = np.arange(n_bins, dtype=np.int64) * events_per_bin
    ends = starts + events_per_bin
    for b, (lo, hi) in enumerate(zip(starts, ends)):
        sel = np.arange(lo, hi)
        np.add.at(frames[b], (p_bin[sel], y[sel], x[sel]), 1)
    frames[frames > 1] = 1
    remainder = n - n_bins * events_per_bin
    return frames, starts, ends, remainder


def phase_marks(f):
    """(approach_i, touch_i, retreat_i) event indices, or None."""
    if "phase_idx" not in f or "phase_name" not in f:
        return None
    names = [x.decode() for x in f["phase_name"][:]]
    idx = f["phase_idx"][:].tolist()
    if not all(k in names for k in ("approach", "touch", "retreat")):
        return None
    return (idx[names.index("approach")],
            idx[names.index("touch")],
            idx[names.index("retreat")])


def label_fixed_bins(starts, ends, marks):
    """Label each full fixed-count bin by the phase it lies fully inside.

    Bins crossing a phase boundary receive -1 and should be masked out of
    loss/metrics. Phase segments use original event indices:
      idle_pre [0,ai), approach [ai,ti), touch [ti,ri), retreat [ri,n).
    """
    ai, ti, ri = marks
    segments = ((0, ai, 0), (ai, ti, 1), (ti, ri, 2), (ri, np.iinfo(np.int64).max, 3))
    labels = np.full(len(starts), -1, dtype=np.int8)
    for b, (lo, hi) in enumerate(zip(starts, ends)):
        for a, z, ph in segments:
            if lo >= a and hi <= z:
                labels[b] = ph
                break
    return labels


def empty_stats(classes):
    return {
        "clips": 0,
        "events": 0,
        "bins": 0,
        "remainder_events": 0,
        "lengths": [],
        "phase_bins": {"-1": 0, "0": 0, "1": 0, "2": 0, "3": 0},
        "classes": {c: {"clips": 0, "events": 0, "bins": 0, "lengths": [],
                        "phase_bins": {"-1": 0, "0": 0, "1": 0, "2": 0, "3": 0}}
                    for c in classes},
    }


def accumulate_stats(stats, cls, n_events, n_bins, remainder, phase):
    for d in (stats, stats["classes"][cls]):
        d["clips"] += 1
        d["events"] += int(n_events)
        d["bins"] += int(n_bins)
        d["lengths"].append(int(n_bins))
        if "remainder_events" in d:
            d["remainder_events"] += int(remainder)
        for ph in (-1, 0, 1, 2, 3):
            d["phase_bins"][str(ph)] += int((phase == ph).sum())


def finalize_stats(stats):
    def finish(d):
        lengths = np.asarray(d.pop("lengths"), dtype=np.int64)
        if len(lengths):
            d["length_mean"] = float(lengths.mean())
            d["length_median"] = float(np.median(lengths))
            d["length_min"] = int(lengths.min())
            d["length_max"] = int(lengths.max())
        else:
            d["length_mean"] = d["length_median"] = 0.0
            d["length_min"] = d["length_max"] = 0
        total = sum(d["phase_bins"].values())
        d["phase_fraction"] = {k: (v / total if total else 0.0)
                               for k, v in d["phase_bins"].items()}
        return d

    finish(stats)
    for cls in stats["classes"]:
        finish(stats["classes"][cls])
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="dataset_tex_raw/<condition> dir")
    ap.add_argument("--dst", required=True, help="output npz dir (per condition)")
    ap.add_argument("--events_per_bin", type=int, default=2000)
    ap.add_argument("--max_per_class", type=int, default=20,
                    help="cap clips per class (first N chronologically; sorted filenames are chronological)")
    ap.add_argument("--sensor", type=int, default=128)
    args = ap.parse_args()

    if args.events_per_bin <= 0:
        raise ValueError("--events_per_bin must be positive")

    labels_json = os.path.join(args.src, "labels.json")
    classes = json.load(open(labels_json))["classes"]
    label_of = {c: i for i, c in enumerate(classes)}

    os.makedirs(args.dst, exist_ok=True)
    metadata = {
        "classes": classes,
        "phase_labels": PHASE_LABELS,
        "events_per_bin": args.events_per_bin,
        "format": "continuous fixed-event-count episodes; variable bins per clip",
        "frames": "binary occupancy uint8",
        "touch_window": "full touch press through retreat press, uncapped",
        "boundary_policy": "bins straddling a phase boundary are labeled -1 and masked",
        "remainder_policy": "final partial window dropped; count stored in remainder_events",
        "max_per_class": args.max_per_class,
    }
    json.dump(metadata, open(os.path.join(args.dst, "labels.json"), "w"), indent=2)

    h5s = sorted(glob.glob(os.path.join(args.src, "**", "*.h5"), recursive=True))
    if not h5s:
        raise FileNotFoundError(f"No .h5 under {args.src}")

    stats = empty_stats(classes)
    n_done = n_skip = 0
    per_class_count = {}
    for path in h5s:
        cls_name = os.path.basename(os.path.dirname(path))
        if args.max_per_class and per_class_count.get(cls_name, 0) >= args.max_per_class:
            continue
        if cls_name not in label_of:
            print(f"  skip (class '{cls_name}' not in label map): {path}")
            n_skip += 1
            continue
        with h5py.File(path) as f:
            marks = phase_marks(f)
            if marks is None:
                print(f"  skip (missing phase marks): {path}")
                n_skip += 1
                continue
            x, y, p = f["x"][:], f["y"][:], f["p"][:]

        n_events = len(x)
        frames, starts, ends, remainder = clip_to_fixed_count_frames(
            x, y, p, args.events_per_bin, sensor=args.sensor)
        if len(frames) == 0:
            print(f"  skip (fewer than {args.events_per_bin} events): {path}")
            n_skip += 1
            continue
        phase = label_fixed_bins(starts, ends, marks)

        out_dir = os.path.join(args.dst, cls_name)
        os.makedirs(out_dir, exist_ok=True)
        out = os.path.join(out_dir, os.path.basename(path).replace(".h5", ".npz"))
        np.savez_compressed(
            out,
            frames=frames,
            phase=phase,
            surface=np.int64(label_of[cls_name]),
            length=np.int32(len(frames)),
            events_per_bin=np.int32(args.events_per_bin),
            bin_start=starts,
            bin_end=ends,
            remainder_events=np.int32(remainder),
            source_file=np.str_(os.path.basename(path)),
        )
        accumulate_stats(stats, cls_name, n_events, len(frames), remainder, phase)
        per_class_count[cls_name] = per_class_count.get(cls_name, 0) + 1
        n_done += 1

    stats = finalize_stats(stats)
    json.dump(stats, open(os.path.join(args.dst, "dataset_stats.json"), "w"), indent=2)

    print(f"\nDone: {n_done} clips rasterized at exactly {args.events_per_bin} events/bin, {n_skip} skipped.")
    print(f"bins/clip: mean {stats['length_mean']:.1f}, median {stats['length_median']:.1f}, "
          f"min {stats['length_min']}, max {stats['length_max']}")
    print("phase bin allocation: " + " | ".join(
        f"{PHASE_LABELS[str(k)] if str(k) in PHASE_LABELS else k} {stats['phase_fraction'][str(k)]:.1%}"
        for k in (-1, 0, 1, 2, 3)))
    for cls in classes:
        c = stats["classes"][cls]
        if c["clips"]:
            print(f"  {cls:7s}: clips {c['clips']:2d}, bins/clip {c['length_mean']:.1f} "
                  f"(range {c['length_min']}-{c['length_max']}), "
                  f"touch bins {c['phase_fraction']['2']:.1%}")


if __name__ == "__main__":
    main()
