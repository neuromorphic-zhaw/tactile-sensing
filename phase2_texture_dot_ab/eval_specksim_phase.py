"""Specksim streaming eval for PHASE models — deployment-faithful by design.

Unlike track-1 (windowed voting), phase recognition is evaluated as what it
is: a CONTINUOUS stateful stream. Events are fed bin-by-bin — replicating
the exact count-binning the model trained on, and what a live system would
do — neuron state carries across bins (that temporal context IS the
computation). After each bin's events, readout spikes are drained and the
argmax over the 3 class features is that bin's prediction.

Pipeline: raw h5 -> same segment extraction as prep_phase_bins (approach +
first 3s touch + retreat, dead zones dropped) -> 166 equal-count bins ->
stream bin-by-bin -> per-bin preds vs npz phase labels.

    python eval_specksim_phase.py --model runs/ph_dot_base/best.pt \
        --clip_idx 0   # single-clip parallel mode
"""
import argparse, glob, json, os, sys, time
import h5py
import numpy as np
import torch
import torch.nn as nn
import sinabs
import sinabs.layers as sl
import samna
from sinabs.backend.dynapcnn import DynapcnnNetwork
from sinabs.backend.dynapcnn.specksim import (
    SpecksimNetwork, convert_convolutional_layer, convert_iaf_layer,
    convert_pooling_layer)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_phase import PhaseNet

VD = os.path.dirname(os.path.abspath(__file__))
PHASE_NPZ = "/cfs/earth/scratch/matheron/tactile-sensing/data/phase2_texture_dot_ab/phase/evT166"
PHASE_RAW = "/cfs/earth/scratch/matheron/tactile-sensing/data/phase2_texture_dot_ab/dataset_tex_raw"
TOUCH_CAP_US = 3_000_000
N_BINS = 166


def npz_file_list(cond):
    return sorted(glob.glob(os.path.join(PHASE_NPZ, cond, "**/*.npz"), recursive=True))


def raw_h5_for(npz_path, cond):
    cls = os.path.basename(os.path.dirname(npz_path))
    base = os.path.basename(npz_path).replace(".npz", ".h5")
    return os.path.join(PHASE_RAW, cond, cls, base)


def load_binned_events(h5_path, n_bins=N_BINS):
    """Replicates prep_phase_bins extraction exactly; returns list of
    per-bin event arrays (x,y,t,p uint32, t rebased within bin)."""
    with h5py.File(h5_path) as f:
        names = [x.decode() for x in f["phase_name"][:]]
        idx = f["phase_idx"][:].tolist()
        ai, ti, ri = idx[names.index("approach")], idx[names.index("touch")], idx[names.index("retreat")]
        x = f["x"][:]; y = f["y"][:]; p = f["p"][:]; t = f["t"][:]
    n = len(x)
    cap_i = min(int(np.searchsorted(t, t[min(ti, n - 1)] + TOUCH_CAP_US)), n)
    segs = [(ai, ti), (ti, cap_i), (ri, n)]
    xs = np.concatenate([x[a:z] for a, z in segs])
    ys = np.concatenate([y[a:z] for a, z in segs])
    ps = np.concatenate([p[a:z] for a, z in segs])
    ts = np.concatenate([t[a:z] for a, z in segs])
    idx_split = np.array_split(np.arange(len(xs)), n_bins)
    bins = []
    for sel in idx_split:
        ev = np.zeros(len(sel), dtype=[('x', np.uint32), ('y', np.uint32),
                                       ('t', np.uint32), ('p', np.uint32)])
        if len(sel):
            ev['x'] = xs[sel].astype(np.uint32)
            ev['y'] = ys[sel].astype(np.uint32)
            tt = ts[sel] - ts[sel][0]
            ev['t'] = tt.astype(np.uint32)
            ev['p'] = ps[sel].astype(np.uint32)
        bins.append(ev)
    return bins


def build_sim(model, n_classes):
    hw = DynapcnnNetwork(snn=model.spiking_backbone, discretize=True,
                         input_shape=(2, 128, 128), dvs_input=True)
    graph = samna.graph.EventFilterGraph()
    filters = [samna.BasicSourceNode_specksim_events_spike()]
    cur = (2, 128, 128); wscale = 1.0
    n_layers = len(hw.dynapcnn_layers)
    for li, (idx, dl) in enumerate(sorted(hw.dynapcnn_layers.items())):
        conv = iaf = None
        for m in dl.children():
            if isinstance(m, nn.Conv2d): conv = m
            elif isinstance(m, sl.IAFSqueeze): iaf = m
        f, cur = convert_convolutional_layer(conv, cur, wscale)
        filters.append(f); wscale = 1.0
        f, cur = convert_iaf_layer(iaf, cur)
        filters.append(f)
        if li == n_layers - 2:
            f, cur = convert_pooling_layer(nn.AvgPool2d(2, 2), cur)
            filters.append(f); wscale = 4.0
    filters.append(samna.BasicSinkNode_specksim_events_spike())
    return hw, SpecksimNetwork(graph, graph.sequential(filters),
                               initial_sleep_duration=5.0,
                               subsequent_sleep_duration=1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--cond", choices=["dot", "nodot"], default=None)
    ap.add_argument("--split", choices=["val", "test"], default="test")
    ap.add_argument("--clip_idx", type=int, default=-1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--settle", type=float, default=0.4,
                    help="pause after each bin for readout spikes to arrive")
    args = ap.parse_args()

    run_dir = os.path.dirname(os.path.abspath(args.model))
    cond = args.cond or os.path.basename(run_dir).split("_")[1]
    assert cond in ("dot", "nodot"), f"cannot infer cond from {run_dir}"

    sp = json.load(open(os.path.join(run_dir, "split.json")))
    files = npz_file_list(cond)
    key = "test_indices" if args.split == "test" else "val_indices"
    sel = [(i, files[i]) for i in sp[key]]
    if args.clip_idx >= 0:
        sel = [sel[args.clip_idx]]
    elif args.limit:
        sel = sel[:args.limit]
    print(f"{len(sel)} {args.split} clips, cond={cond}, run={os.path.basename(run_dir)}", flush=True)

    sd = torch.load(args.model, map_location="cpu")
    n_classes = int(sd["spiking_backbone.18.weight"].shape[0])
    model = PhaseNet(nt=N_BINS)
    model.load_state_dict({k: v for k, v in sd.items() if not k.endswith(".v_mem")}, strict=False)
    with torch.no_grad():
        _ = model(torch.zeros((1, N_BINS, 2, 128, 128)))
    print(f"ckpt loaded, n_classes={n_classes}", flush=True)

    hw, sim = build_sim(model, n_classes)
    n_iaf = len(hw.dynapcnn_layers)
    sim.add_monitor(n_iaf - 1)
    print(f"SpecksimNetwork built — {n_iaf} dynapcnn layers", flush=True)

    def stream_clip(bins):
        """feed bin-by-bin; per-bin readout spike counts -> argmax preds"""
        sim.network.start()
        mons = list(sim.monitors.values())
        for m in mons:
            _ = m["sink"].get_events()
            m["graph"].start()
        preds = np.zeros(len(bins), dtype=np.int64)
        nspk = np.zeros((len(bins), n_classes), dtype=np.int64)

        def drain_counts():
            c = np.zeros(n_classes, dtype=np.int64)
            for m in mons:
                for e_ in m["sink"].get_events():
                    p_ = getattr(e_, "feature", getattr(e_, "p", -1))
                    if 0 <= p_ < n_classes:
                        c[p_] += 1
            while sim.members[-1].get_events():
                pass
            return c

        # warm-up settle absorbed before first bin
        for bi, ev in enumerate(bins):
            if len(ev):
                spikes = sim.xytp_to_specksim_spikes(ev)
                for s in range(0, len(spikes), 20000):
                    sim.members[0].write(spikes[s:s + 20000])
                    time.sleep(0.02)
            time.sleep(args.settle)
            c = drain_counts()
            nspk[bi] = c
            preds[bi] = int(np.argmax(c)) if c.sum() > 0 else -1
        for m in mons:
            m["graph"].stop()
        sim.network.stop()
        return preds, nspk

    results = []
    for j, (i, npz_path) in enumerate(sel):
        h5_path = raw_h5_for(npz_path, cond)
        bins = load_binned_events(h5_path)
        t0 = time.time()
        preds, nspk = stream_clip(bins)
        with np.load(npz_path) as z:
            trues = z["phase"].astype(np.int64)
            label = int(z["label"])
        v = (trues >= 0) & (preds >= 0)
        acc = float((preds[v] == trues[v]).mean() * 100) if v.sum() else 0.0
        silent = int((preds < 0).sum())
        print(f"clip{j}: {os.path.basename(h5_path)} acc {acc:.1f}% "
              f"({int(v.sum())} valid bins, {silent} silent) {(time.time()-t0)/60:.1f} min", flush=True)
        results.append(dict(clip=os.path.basename(h5_path), idx=i, label=label,
                            acc=acc, preds=preds.tolist(), trues=trues.tolist(),
                            nspikes=nspk.tolist()))
        if args.clip_idx >= 0:
            json.dump(results[0], open(os.path.join(run_dir, f"specksim_clip{args.clip_idx}.json"), "w"))

    if args.clip_idx < 0:
        allp = np.concatenate([np.array(r["preds"]) for r in results])
        allt = np.concatenate([np.array(r["trues"]) for r in results])
        v = (allt >= 0) & (allp >= 0)
        overall = float((allp[v] == allt[v]).mean() * 100)
        print(f"\nEVENT-LEVEL STREAMING ACCURACY: {overall:.1f}% over {len(results)} clips")
        json.dump(dict(overall_acc=overall, n_clips=len(results),
                       clips=[{k: r[k] for k in ("clip", "acc", "label")} for r in results]),
                  open(os.path.join(run_dir, "specksim_test.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
