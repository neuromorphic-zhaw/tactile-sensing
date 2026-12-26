"""Local event-level validation for phase-2 candidate models.

One script, two truth levels:
  --engine specksim : full chip emulation, fresh simulator state per clip
  --engine chip     : physical Speck2f replay injection, fresh deploy per clip

The dataset path is the local raw-h5 layout (data/dataset_tex/<cond>/<class>).
No cluster paths or prepped npz files are required. Test clips are selected by
reproducing the seed-42 stratified split used by train_tex.py/train_phase.py
(after the prep scripts' first-20-clips-per-class cap).

Texture protocol: first 200K events of the touch window (the deployment
first-window protocol). Phase protocol: approach + first 3 s touch + retreat,
concatenated with dead zones removed, split into the same 166 equal-count bins
used in training; neuron state carries across bins.

Typical single-clip use (the matrix runner invokes this once per clip):
    python validate_eventlevel_local.py --engine specksim --arch tex \
        --model demo_kit/models/tex_cw2_candidate.pt --clip_idx 0 \
        --outdir validation_eventlevel
    python validate_eventlevel_local.py --engine chip --arch phase \
        --model demo_kit/models/phase_rw2_candidate.pt --clip_idx 0 \
        --outdir validation_eventlevel
"""

import argparse
import glob
import json
import os
import sys
import time

import h5py
import numpy as np
import torch
import torch.nn as nn
import sinabs
import sinabs.layers as sl
import samna
from sinabs.backend.dynapcnn import DynapcnnNetwork
from sinabs.backend.dynapcnn.io import (
    disable_timestamps, enable_timestamps, reset_timestamps)
from sinabs.backend.dynapcnn.specksim import (
    SpecksimNetwork, convert_convolutional_layer, convert_iaf_layer,
    convert_pooling_layer)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_tex import SpeckFittingTrainer
from train_phase import PhaseNet

CLASSES = ["flat", "curved", "edge", "soft", "grid"]
PHASES = ["approach", "touch", "retreat"]
TOUCH_CAP_US = 3_000_000
N_BINS = 166
WINDOW_EVENTS = 200_000


def selected_h5_files(data_root, cond, max_per_class=20):
    """Files after the prep scripts' chronological first-N-per-class cap,
    in the same sorted recursive-glob order the trainers see for npz files."""
    paths = []
    for cls in CLASSES:
        paths.extend(sorted(glob.glob(os.path.join(
            data_root, cond, cls, "*.h5")))[:max_per_class])
    return sorted(paths)


def stratified_test_selection(data_root, cond, seed=42):
    """Reproduce train_tex/train_phase's seed-42 stratified 70/15/15 split.
    Returns (test_positions, test_indices, test_paths, all_paths)."""
    files = selected_h5_files(data_root, cond)
    if len(files) != 100:
        raise RuntimeError(f"expected 100 capped clips for {cond}, found {len(files)}")
    per_class = {}
    for i, path in enumerate(files):
        cls = os.path.basename(os.path.dirname(path))
        per_class.setdefault(CLASSES.index(cls), []).append(i)
    rng = np.random.RandomState(seed)
    test_idx = []
    for cls in sorted(per_class):
        idx = np.array(per_class[cls])
        rng.shuffle(idx)
        ntr, nva = int(0.70 * len(idx)), int(0.15 * len(idx))
        test_idx += idx[ntr + nva:].tolist()
    test_idx = sorted(test_idx)
    test_paths = [files[i] for i in test_idx]
    return list(range(len(test_idx))), test_idx, test_paths, files


def label_from_h5(f):
    raw = f.attrs.get("label", "")
    if isinstance(raw, (bytes, np.bytes_)):
        raw = raw.decode()
    return CLASSES.index(str(raw))


def load_touch_events(h5_path, max_events=WINDOW_EVENTS):
    """First max_events events of [touch, touch_10s), timestamps rebased."""
    with h5py.File(h5_path) as f:
        names = [n.decode() if isinstance(n, bytes) else n
                 for n in f["phase_name"][:]]
        idx = f["phase_idx"][:]
        i0 = int(idx[names.index("touch")])
        i1 = int(idx[names.index("touch_10s")])
        x = f["x"][i0:i1].astype(np.uint32)
        y = f["y"][i0:i1].astype(np.uint32)
        t = f["t"][i0:i1].astype(np.int64)
        p = f["p"][i0:i1].astype(np.uint32)
        label = label_from_h5(f)
    n = min(len(x), max_events) if max_events else len(x)
    x, y, t, p = x[:n], y[:n], t[:n], p[:n]
    return x, y, t - t[0], p, label


def load_phase_sequence(h5_path, n_bins=N_BINS):
    """Concatenate approach + capped touch + retreat exactly as prep_phase_bins.
    Returns continuous rebased events, per-bin (start,end) event bounds, phase
    labels, and surface label. Dead zones are removed; adjacent segments get a
    3 ms timestamp gap as in replay_demo.py."""
    with h5py.File(h5_path) as f:
        names = [x.decode() if isinstance(x, bytes) else x
                 for x in f["phase_name"][:]]
        idx = f["phase_idx"][:].tolist()
        ai = idx[names.index("approach")]
        ti = idx[names.index("touch")]
        ri = idx[names.index("retreat")]
        x0 = f["x"][:]; y0 = f["y"][:]
        t0 = f["t"][:]; p0 = f["p"][:]
        label = label_from_h5(f)
    n0 = len(x0)
    cap_i = min(int(np.searchsorted(t0, t0[min(ti, n0 - 1)] + TOUCH_CAP_US)), n0)
    segs = [(ai, ti), (ti, cap_i), (ri, n0)]

    xs, ys, ts, ps = [], [], [], []
    seg_edges, pos, cursor = [], 0, 0.0
    for a, z in segs:
        xs.append(x0[a:z]); ys.append(y0[a:z]); ps.append(p0[a:z])
        tt = t0[a:z].astype(np.float64)
        if len(tt):
            tt = tt - tt[0] + cursor
            cursor = tt[-1] + 3000.0
        ts.append(tt)
        seg_edges.append((pos, pos + (z - a)))
        pos += z - a

    x = np.concatenate(xs).astype(np.uint32)
    y = np.concatenate(ys).astype(np.uint32)
    p = np.concatenate(ps).astype(np.uint32)
    t = np.concatenate(ts).astype(np.float64)
    t = (t - t[0]).astype(np.int64)
    n = len(x)

    split = np.array_split(np.arange(n), n_bins)
    bounds, phase = [], np.full(n_bins, -1, dtype=np.int64)
    for sel in split:
        if len(sel) == 0:
            bounds.append((0, 0))
            continue
        lo, hi = int(sel[0]), int(sel[-1]) + 1
        bounds.append((lo, hi))
        bi = len(bounds) - 1
        for ph, (a, z) in enumerate(seg_edges):
            if lo >= a and hi <= z:
                phase[bi] = ph
                break
    return x, y, t, p, bounds, phase, label


def as_xytp(x, y, t, p):
    ev = np.zeros(len(x), dtype=[("x", np.uint32), ("y", np.uint32),
                                 ("t", np.uint32), ("p", np.uint32)])
    ev["x"] = x; ev["y"] = y
    ev["t"] = np.maximum(t, 0).astype(np.uint32)
    ev["p"] = p
    return ev


def build_model(arch, model_path):
    sd = torch.load(model_path, map_location="cpu")
    n_classes = int(sd["spiking_backbone.18.weight"].shape[0])
    if arch == "tex":
        model = SpeckFittingTrainer(nt=83, n_classes=n_classes, time_stride=2)
    else:
        model = PhaseNet(nt=N_BINS)
    model.load_state_dict({k: v for k, v in sd.items()
                           if not k.endswith(".v_mem")}, strict=False)
    with torch.no_grad():
        _ = model(torch.zeros((1, N_BINS, 2, 128, 128)))
    return model, n_classes


def build_specksim(model):
    hw = DynapcnnNetwork(snn=model.spiking_backbone, discretize=True,
                         input_shape=(2, 128, 128), dvs_input=True)
    graph = samna.graph.EventFilterGraph()
    filters = [samna.BasicSourceNode_specksim_events_spike()]
    cur = (2, 128, 128)
    wscale = 1.0
    n_layers = len(hw.dynapcnn_layers)
    for li, (_idx, dl) in enumerate(sorted(hw.dynapcnn_layers.items())):
        conv = iaf = None
        for m in dl.children():
            if isinstance(m, nn.Conv2d):
                conv = m
            elif isinstance(m, sl.IAFSqueeze):
                iaf = m
        f, cur = convert_convolutional_layer(conv, cur, wscale)
        filters.append(f)
        wscale = 1.0
        f, cur = convert_iaf_layer(iaf, cur)
        filters.append(f)
        if li == n_layers - 2:
            f, cur = convert_pooling_layer(nn.AvgPool2d(2, 2), cur)
            filters.append(f)
            wscale = 4.0
    filters.append(samna.BasicSinkNode_specksim_events_spike())
    sim = SpecksimNetwork(graph, graph.sequential(filters),
                          initial_sleep_duration=5.0,
                          subsequent_sleep_duration=1.0)
    n_iaf = len(hw.dynapcnn_layers)
    sim.add_monitor(n_iaf - 1)
    return hw, sim, n_iaf


def specksim_tex(model, n_classes, x, y, t, p, chunk, pause):
    _hw, sim, n_iaf = build_specksim(model)
    ev = as_xytp(x, y, t, p)
    spikes = sim.xytp_to_specksim_spikes(ev)
    sim.network.start()
    mons = list(sim.monitors.values())
    for m in mons:
        _ = m["sink"].get_events()
        m["graph"].start()
    counts = np.zeros(n_classes, dtype=np.int64)
    n_out = 0
    chunk_counts = []

    def drain():
        nonlocal n_out
        for m in mons:
            for e_ in m["sink"].get_events():
                p_ = getattr(e_, "feature", getattr(e_, "p", -1))
                if 0 <= p_ < n_classes:
                    counts[p_] += 1
                n_out += 1
        while sim.members[-1].get_events():
            pass

    for s in range(0, len(spikes), chunk):
        before = counts.copy()
        sim.members[0].write(spikes[s:s + chunk])
        time.sleep(pause)
        drain()
        chunk_counts.append((counts - before).astype(int).tolist())
    # Flush without read_monitor(): read_monitor() is implemented with a
    # blocking queue read and can wait forever after every already-drained
    # event. The monitor sink is drained continuously above; here we keep the
    # proven generous settling time so late spikes are not missed.
    flush_before = counts.copy()
    time.sleep(5.0)
    for _ in range(10):
        drain()
        time.sleep(1.0)
    flush_counts = (counts - flush_before).astype(int).tolist()
    for m in mons:
        m["graph"].stop()
    sim.network.stop()
    return counts, int(n_out), chunk_counts, flush_counts


def specksim_phase(model, n_classes, x, y, t, p, bounds, settle, chunk, pause):
    _hw, sim, _n_iaf = build_specksim(model)
    sim.network.start()
    mons = list(sim.monitors.values())
    for m in mons:
        _ = m["sink"].get_events()
        m["graph"].start()
    n_bins = len(bounds)
    preds = np.full(n_bins, -1, dtype=np.int64)
    nspk = np.zeros((n_bins, n_classes), dtype=np.int64)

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

    for bi, (lo, hi) in enumerate(bounds):
        ev = as_xytp(x[lo:hi], y[lo:hi], t[lo:hi] - t[lo], p[lo:hi])
        if len(ev):
            spikes = sim.xytp_to_specksim_spikes(ev)
            for s in range(0, len(spikes), chunk):
                sim.members[0].write(spikes[s:s + chunk])
                time.sleep(pause)
        time.sleep(settle)
        c = drain_counts()
        nspk[bi] = c
        if c.sum() > 0:
            preds[bi] = int(np.argmax(c))
    for m in mons:
        m["graph"].stop()
    sim.network.stop()
    return preds, nspk


def deploy_chip(model, device, slow_clk=0):
    hw = DynapcnnNetwork(snn=model.spiking_backbone, discretize=True,
                         input_shape=(2, 128, 128), dvs_input=True)

    def _no_sensor(cfg):
        cfg.dvs_layer.pass_sensor_events = False
        cfg.dvs_layer.monitor_enable = False
        cfg.dvs_layer.raw_monitor_enable = True
        return cfg

    kw = dict(monitor_layers=["dvs", -1], config_modifier=_no_sensor)
    if slow_clk:
        kw["slow_clk_frequency"] = slow_clk
    hw.to(device=device, chip_layers_ordering="auto", **kw)
    return hw


def chip_write_slice(in_buf, x, y, t, p, lo, hi, speed):
    scale = 1.0 / max(speed, 1e-9)
    events = []
    for i in range(lo, hi):
        e = samna.speck2f.event.DvsEvent()
        e.x = int(x[i]); e.y = int(y[i]); e.p = bool(p[i])
        e.timestamp = int(t[i] * scale)
        events.append(e)
    in_buf.write(events)
    return events


def chip_drain(out_buf, n_classes, return_other=False):
    c = np.zeros(n_classes, dtype=np.int64)
    n_other = 0
    for e_ in out_buf.get_events():
        f_ = getattr(e_, "feature", None)
        if f_ is not None and 0 <= f_ < n_classes:
            c[f_] += 1
        elif f_ is None:
            n_other += 1
    if return_other:
        return c, n_other
    return c


def chip_pace(events, pace):
    if not events:
        time.sleep(pace)
        return
    span = (int(events[-1].timestamp) - int(events[0].timestamp)) * 1e-6
    time.sleep(max(0.004, span * 0.85) + pace)


def chip_tex(hw, n_classes, x, y, t, p, speed, pace, slice_events):
    in_buf = hw.samna_input_buffer
    out_buf = hw.samna_output_buffer
    _ = out_buf.get_events()
    reset_timestamps(hw.device)
    enable_timestamps(hw.device)

    counts = np.zeros(n_classes, dtype=np.int64)
    per_slice = []
    n_forwarded = 0
    n = len(x)
    for s in range(0, n, slice_events):
        hi = min(s + slice_events, n)
        events = chip_write_slice(in_buf, x, y, t, p, s, hi, speed)
        chip_pace(events, pace)
        c, nf = chip_drain(out_buf, n_classes, return_other=True)
        n_forwarded += nf
        counts += c
        per_slice.append(c.tolist())
    time.sleep(2.5)
    tail, nf = chip_drain(out_buf, n_classes, return_other=True)
    n_forwarded += nf
    counts += tail
    try:
        disable_timestamps(hw.device)
    except Exception:
        pass
    return counts, np.array(per_slice, dtype=np.int64), tail, int(n_forwarded)


def chip_phase(hw, n_classes, x, y, t, p, bounds, speed, pace,
               slice_events, settle):
    in_buf = hw.samna_input_buffer
    out_buf = hw.samna_output_buffer
    _ = out_buf.get_events()
    reset_timestamps(hw.device)
    enable_timestamps(hw.device)

    n_bins = len(bounds)
    nspk = np.zeros((n_bins, n_classes), dtype=np.int64)
    preds = np.full(n_bins, -1, dtype=np.int64)
    n_forwarded = 0
    for bi, (lo, hi) in enumerate(bounds):
        for s in range(lo, hi, slice_events):
            z = min(s + slice_events, hi)
            events = chip_write_slice(in_buf, x, y, t, p, s, z, speed)
            chip_pace(events, pace)
            c, nf = chip_drain(out_buf, n_classes, return_other=True)
            n_forwarded += nf
            nspk[bi] += c
        time.sleep(settle)
        c, nf = chip_drain(out_buf, n_classes, return_other=True)
        n_forwarded += nf
        nspk[bi] += c
        if nspk[bi].sum() > 0:
            preds[bi] = int(np.argmax(nspk[bi]))
    time.sleep(2.0)
    tail, nf = chip_drain(out_buf, n_classes, return_other=True)
    n_forwarded += nf
    if len(nspk):
        nspk[-1] += tail
        if nspk[-1].sum() > 0:
            preds[-1] = int(np.argmax(nspk[-1]))
    try:
        disable_timestamps(hw.device)
    except Exception:
        pass
    return preds, nspk, tail, int(n_forwarded)


def phase_metrics(preds, trues):
    preds = np.asarray(preds); trues = np.asarray(trues)
    valid_true = trues >= 0
    scored = valid_true & (preds >= 0)
    acc_scored = float((preds[scored] == trues[scored]).mean() * 100.0) if scored.sum() else 0.0
    acc_all_valid = float((preds[valid_true] == trues[valid_true]).mean() * 100.0) if valid_true.sum() else 0.0
    per_phase = {}
    for ph, name in enumerate(PHASES):
        m = scored & (trues == ph)
        mv = valid_true & (trues == ph)
        per_phase[name] = {
            "acc_scored": float((preds[m] == ph).mean() * 100.0) if m.sum() else None,
            "acc_all_valid": float((preds[mv] == ph).mean() * 100.0) if mv.sum() else None,
            "scored": int(m.sum()), "valid": int(mv.sum()),
        }
    cm = np.zeros((3, 3), dtype=np.int64)
    for a, b in zip(trues[scored], preds[scored]):
        cm[int(a), int(b)] += 1
    return {
        "acc_scored": acc_scored,
        "acc_all_valid_true_silent_wrong": acc_all_valid,
        "n_valid_true": int(valid_true.sum()),
        "n_scored": int(scored.sum()),
        "n_silent_valid": int((valid_true & (preds < 0)).sum()),
        "n_excluded": int((trues < 0).sum()),
        "per_phase": per_phase,
        "confusion_scored_rows_true": cm.tolist(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", choices=["specksim", "chip"], required=True)
    ap.add_argument("--arch", choices=["tex", "phase"], required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--cond", default="dot", choices=["dot", "nodot"])
    ap.add_argument("--data_root", default=os.path.join(os.path.dirname(
        os.path.abspath(__file__)), "..", "data", "dataset_tex"))
    ap.add_argument("--clip_idx", type=int, required=True,
                    help="position in the 15-clip held-out test list")
    ap.add_argument("--outdir", default=os.path.join(os.path.dirname(
        os.path.abspath(__file__)), "validation_eventlevel"))
    ap.add_argument("--device", default="speck2fdevkit:0")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--pace", type=float, default=0.05,
                    help="extra host pacing per 400-event slice on silicon; do not "
                         "reduce casually — fast injection starves the input path")
    ap.add_argument("--settle", type=float, default=0.4,
                    help="per-bin settle time (phase) before readout drain")
    ap.add_argument("--slice_events", type=int, default=400)
    ap.add_argument("--sim_chunk", type=int, default=20000)
    ap.add_argument("--sim_pause", type=float, default=0.05)
    args = ap.parse_args()

    positions, test_indices, test_paths, _files = stratified_test_selection(
        args.data_root, args.cond)
    if not 0 <= args.clip_idx < len(test_paths):
        raise SystemExit(f"clip_idx must be 0..{len(test_paths)-1}")
    pos = args.clip_idx
    h5_path = test_paths[pos]
    test_index = test_indices[pos]

    model_stem = os.path.splitext(os.path.basename(args.model))[0]
    outdir = os.path.join(args.outdir, args.engine, args.arch, model_stem)
    os.makedirs(outdir, exist_ok=True)
    out_path = os.path.join(outdir, f"clip{pos:02d}.json")
    if os.path.exists(out_path):
        print(f"SKIP existing {out_path}")
        return

    t_start = time.time()
    model, n_classes = build_model(args.arch, args.model)
    print(f"loaded {os.path.basename(args.model)} — {n_classes} classes; "
          f"clip{pos}: {h5_path}", flush=True)

    base = {
        "engine": args.engine, "arch": args.arch,
        "model": os.path.abspath(args.model), "model_stem": model_stem,
        "cond": args.cond, "clip_pos": pos, "test_index": test_index,
        "clip": os.path.basename(h5_path), "clip_path": os.path.abspath(h5_path),
        "classes": CLASSES if args.arch == "tex" else PHASES,
    }

    if args.arch == "tex":
        x, y, t, p, label = load_touch_events(h5_path, WINDOW_EVENTS)
        print(f"touch first-window input: {len(x)} events", flush=True)
        n_forwarded = None
        if args.engine == "specksim":
            counts, n_out, sim_chunks, sim_flush = specksim_tex(
                model, n_classes, x, y, t, p, args.sim_chunk, args.sim_pause)
            per_slice = None; tail = []
        else:
            hw = deploy_chip(model, args.device)
            print(f"deployed — map {hw.chip_layers_ordering}", flush=True)
            counts, per_slice, tail, n_forwarded = chip_tex(
                hw, n_classes, x, y, t, p, args.speed, args.pace,
                args.slice_events)
            n_out = int(counts.sum())
        pred = int(np.argmax(counts)) if counts.sum() else -1
        result = dict(base, label=label, n_events=int(len(x)),
                      protocol="texture first-window-200K",
                      counts=counts.astype(int).tolist(), pred=pred,
                      ok=bool(pred == label), n_output_spikes=int(n_out),
                      tail=tail.tolist() if isinstance(tail, np.ndarray) else tail,
                      runtime_s=time.time() - t_start)
        if per_slice is not None:
            result["per_slice_counts"] = per_slice.astype(int).tolist()
        if n_forwarded is not None:
            result["n_forwarded_input_events"] = int(n_forwarded)
        if args.engine == "specksim":
            result["sim_chunk_counts"] = sim_chunks
            result["sim_flush_counts"] = sim_flush
    else:
        x, y, t, p, bounds, trues, label = load_phase_sequence(h5_path)
        print(f"phase stream input: {len(x)} events in {len(bounds)} bins", flush=True)
        n_forwarded = None
        if args.engine == "specksim":
            preds, nspk = specksim_phase(model, n_classes, x, y, t, p, bounds,
                                         args.settle, args.sim_chunk,
                                         args.sim_pause)
            tail = []
        else:
            hw = deploy_chip(model, args.device)
            print(f"deployed — map {hw.chip_layers_ordering}", flush=True)
            preds, nspk, tail, n_forwarded = chip_phase(
                hw, n_classes, x, y, t, p, bounds, args.speed, args.pace,
                args.slice_events, args.settle)
        met = phase_metrics(preds, trues)
        result = dict(base, label=label, n_events=int(len(x)),
                      protocol="phase continuous 166-count-bin stream",
                      preds=preds.astype(int).tolist(),
                      trues=trues.astype(int).tolist(),
                      nspikes=nspk.astype(int).tolist(),
                      tail=tail.tolist() if isinstance(tail, np.ndarray) else tail,
                      runtime_s=time.time() - t_start, **met)
        if n_forwarded is not None:
            result["n_forwarded_input_events"] = int(n_forwarded)

    result["runtime_s"] = float(result["runtime_s"])
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    if args.arch == "tex":
        print(f"DONE tex clip{pos}: pred={pred} label={label} "
              f"counts={counts.astype(int).tolist()} -> {out_path}", flush=True)
    else:
        print(f"DONE phase clip{pos}: acc_scored={result['acc_scored']:.2f}% "
              f"acc_all_valid={result['acc_all_valid_true_silent_wrong']:.2f}% "
              f"-> {out_path}", flush=True)


if __name__ == "__main__":
    main()
