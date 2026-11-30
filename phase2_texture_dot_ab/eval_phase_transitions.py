"""Transition-detection evaluation for phase models — the deployment metric.

Manual keypress labels lag physical transitions by ~1.4s (measured). Per-bin
accuracy is therefore biased. This evaluator measures what a live system
needs:
  1. onset latency:  physical contact onset -> model's first sustained 'touch'
  2. release latency: physical separation  -> model's first sustained 'retreat'
  3. boundary-tolerant per-bin accuracy (excluding +-1.5s of transitions)

Physical transitions are detected from the raw h5 event-rate jumps; model
predictions come from test_predictions.pt written by train_phase.py.
Count-bins are event-count-fixed, so bin->time conversion uses each clip's
own mean event rate (bins/time = total_bins/clip_duration within the slice).

    python eval_phase_transitions.py --run runs/ph_dot_base
"""
import argparse, glob, json, os
import numpy as np
import torch
import h5py

def physical_transitions(h5path):
    """returns (onset_t, sep_t, t0_touch_key) in clip seconds, via event-rate jumps"""
    with h5py.File(h5path, "r") as h:
        t = np.asarray(h["t"], dtype=np.float64)
        if t.max() > 1e5: t = t / 1e6
        t = t - t[0]
        names = [n.decode() for n in h["phase_name"]]
        pt = np.asarray(h["phase_t"], dtype=np.float64)
        key_touch = float(pt[names.index("touch")])
        key_retreat = float(pt[names.index("retreat")])
    tb = np.arange(0, min(t[-1], 30), 0.1)
    rate = np.histogram(t, tb)[0] / 0.1
    c = tb[:-1]; jump = np.diff(rate)
    w = (c > key_touch - 2) & (c < key_touch + 2)
    onset = c[:-1][w[:-1]][np.argmax(jump[w[:-1]])]
    w2 = (c > key_retreat - 1) & (c < key_retreat + 6)
    sep = c[:-1][w2[:-1]][np.argmin(jump[w2[:-1]])] if w2.sum() > 2 else np.nan
    return onset, sep, key_touch, key_retreat

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--sustain", type=int, default=5, help="consecutive bins for a detection")
    args = ap.parse_args()
    pred_path = os.path.join(args.run, "test_predictions.pt")
    split_path = os.path.join(args.run, "split.json")
    if not (os.path.exists(pred_path) and os.path.exists(split_path)):
        print("run incomplete — no test predictions yet"); return
    d = torch.load(pred_path, weights_only=False)
    split = json.load(open(split_path))
    # find data dir from metrics/args — reconstruct from run name
    cond = os.path.basename(args.run).split("_")[1]
    npz_dir = f"/cfs/earth/scratch/matheron/tactile-sensing/data/phase2_texture_dot_ab/phase/evT166/{cond}"
    raw_dir = f"/cfs/earth/scratch/matheron/tactile-sensing/data/phase2_texture_dot_ab/dataset_tex_raw/{cond}"
    files = sorted(glob.glob(os.path.join(npz_dir, "**/*.npz"), recursive=True))
    test_files = [files[i] for i in split["test_indices"]]

    onset_lat, release_lat, tol_correct, tol_total = [], [], 0, 0
    for i, npz in enumerate(test_files):
        preds = d["preds"][i].numpy()          # (T,) per-bin
        trues = d["trues"][i].numpy()
        base = os.path.basename(npz).replace(".npz", ".h5")
        cls = os.path.basename(os.path.dirname(npz))
        h5 = os.path.join(raw_dir, cls, base)
        if not os.path.exists(h5): continue
        onset, sep, key_touch, key_retreat = physical_transitions(h5)
        # bins-per-second within the extracted slice (approach+3s touch+retreat)
        # approximate: slice duration from h5 marks, bin count from npz
        with np.load(npz) as z: T = z["frames"].shape[0]
        # slice runs from approach start to retreat start (retreat segment included)
        dur = max(key_retreat - 0.0, 1.0)   # rough; retreat mark approx end of slice
        bps = T / dur
        def first_sustained(arr, cls_id):
            runlen = 0
            for j, v in enumerate(arr):
                runlen = runlen + 1 if v == cls_id else 0
                if runlen >= args.sustain: return j - args.sustain + 1
            return None
        # time offset: predictions cover the slice which starts at approach (t=0)
        t_touch_bin = first_sustained(preds, 1)
        t_ret_bin = first_sustained(preds, 2)
        if t_touch_bin is not None:
            onset_lat.append(t_touch_bin / bps - onset)
        if t_ret_bin is not None and not np.isnan(sep):
            release_lat.append(t_ret_bin / bps - sep)
        # boundary-tolerant accuracy: drop bins within +-1.5s of either keypress
        bin_times = np.arange(T) / bps
        near = (np.abs(bin_times - key_touch) < 1.5) | (np.abs(bin_times - key_retreat) < 1.5)
        valid = (trues >= 0) & ~near
        tol_correct += int(((preds == trues) & valid).sum())
        tol_total += int(valid.sum())

    def stats(x): 
        a = np.array(x); return f"median {np.median(a)*1000:.0f} ms | mean {a.mean()*1000:.0f} ms | n={len(a)}"
    out = {
        "onset_latency": stats(onset_lat),
        "release_latency": stats(release_lat),
        "tolerant_acc": 100.0 * tol_correct / max(tol_total, 1),
        "onset_ms_median": float(np.median(onset_lat) * 1000) if onset_lat else None,
        "release_ms_median": float(np.median(release_lat) * 1000) if release_lat else None,
    }
    print(f"onset latency (phys onset -> sustained touch):   {out['onset_latency']}")
    print(f"release latency (phys sep -> sustained retreat): {out['release_latency']}")
    print(f"boundary-tolerant per-bin accuracy: {out['tolerant_acc']:.1f}%")
    json.dump(out, open(os.path.join(args.run, "transition_metrics.json"), "w"), indent=2)
    print("written: transition_metrics.json")

if __name__ == "__main__":
    main()
