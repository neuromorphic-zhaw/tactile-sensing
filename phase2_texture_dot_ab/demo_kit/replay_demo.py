"""Phase-2 SynSense demo — replay recorded press-cycle clips through the
physical Speck2f devkit with live visualization.

Two acts (separate models — the validated deployment architecture):
  --arch tex    surface classifier (5-class, 86.7% event-level champion)
                streams the touch window, live vote bars converge to verdict
  --arch phase  phase gate (3-class) streams the full press cycle
                (approach + 3s touch + retreat), live phase readout + timeline

On-chip IAF is non-leaky => only the event SEQUENCE matters, not timing.
Timestamps are rebased contiguous (dead zones removed) and can be
time-compressed with --speed without changing the computation.

Requires: devkit machine with samna + sinabs + torch, matplotlib.
    python replay_demo.py --arch tex   --model runs/dot_evT166_s2/best.pt \
        --clip ../data/.../curved/2026-11-25_curved_01.h5
    python replay_demo.py --arch phase --model runs/ph_dot_base/best.pt \
        --clip ../data/.../curved/2026-11-25_curved_01.h5
"""
import argparse, os, sys, time
import h5py
import numpy as np
import torch
import samna
from sinabs.backend.dynapcnn import DynapcnnNetwork
from sinabs.backend.dynapcnn.io import (disable_timestamps,
                                        enable_timestamps, reset_timestamps)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

SURFACES = ["flat", "curved", "edge", "soft", "grid"]
PHASES = ["APPROACH", "TOUCH", "RETREAT"]
PHASE_COLORS = ["#f0c419", "#2ecc71", "#e74c3c"]   # yellow / green / red
TOUCH_CAP_US = 3_000_000


def load_clip_tex(h5_path, max_events=200000):
    """touch window events (deployment-validated protocol), rebased."""
    with h5py.File(h5_path) as f:
        names = [n.decode() if isinstance(n, bytes) else n for n in f["phase_name"][:]]
        idx = f["phase_idx"][:]
        i0, i1 = int(idx[names.index("touch")]), int(idx[names.index("touch_10s")])
        x = f["x"][i0:i1]; y = f["y"][i0:i1]; t = f["t"][i0:i1]; p = f["p"][i0:i1]
    n = min(len(x), max_events)
    x, y, t, p = x[:n], y[:n], t[:n], p[:n]
    return x, y, t - t[0], p


def load_clip_phase(h5_path):
    """concatenated approach + 3s-touch + retreat, timestamps rebased
    contiguous (dead zones dropped — timing irrelevant to computation)."""
    with h5py.File(h5_path) as f:
        names = [x.decode() for x in f["phase_name"][:]]
        idx = f["phase_idx"][:].tolist()
        ai, ti, ri = idx[names.index("approach")], idx[names.index("touch")], idx[names.index("retreat")]
        x = f["x"][:]; y = f["y"][:]; t = f["t"][:]; p = f["p"][:]
    n = len(x)
    cap_i = min(int(np.searchsorted(t, t[min(ti, n - 1)] + TOUCH_CAP_US)), n)
    segs = [(ai, ti), (ti, cap_i), (ri, n)]
    xs, ys, ts, ps, cursor = [], [], [], [], 0
    for a, z in segs:
        xs.append(x[a:z]); ys.append(y[a:z]); ps.append(p[a:z])
        tt = t[a:z].astype(np.float64)
        if len(tt):
            tt = tt - tt[0] + cursor
            cursor = tt[-1] + 3000          # 3ms gap between segments
        ts.append(tt)
    x = np.concatenate(xs); y = np.concatenate(ys)
    t = np.concatenate(ts); p = np.concatenate(ps)
    return x, y, (t - t[0]).astype(np.int64), p


def build_model(arch, model_path):
    sd = torch.load(model_path, map_location="cpu")
    n_classes = int(sd["spiking_backbone.18.weight"].shape[0])
    if arch == "tex":
        from train_tex import SpeckFittingTrainer
        model = SpeckFittingTrainer(nt=83, n_classes=n_classes, time_stride=2)
    else:
        from train_phase import PhaseNet
        model = PhaseNet(nt=166)
    model.load_state_dict({k: v for k, v in sd.items() if not k.endswith(".v_mem")}, strict=False)
    with torch.no_grad():
        _ = model(torch.zeros((1, 166, 2, 128, 128)))
    return model, n_classes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=["tex", "phase"], required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--clip", required=True, help="raw .h5 clip")
    ap.add_argument("--device", default="speck2fdevkit:0")
    ap.add_argument("--speed", type=float, default=1.0, help="time compression (2 = twice as fast)")
    ap.add_argument("--no_viz", action="store_true")
    ap.add_argument("--max_events", type=int, default=200000)
    args = ap.parse_args()

    names = SURFACES if args.arch == "tex" else PHASES
    model, n_classes = build_model(args.arch, args.model)
    print(f"loaded {os.path.basename(args.model)} — {n_classes} classes", flush=True)

    if args.arch == "tex":
        x, y, t, p = load_clip_tex(args.clip, args.max_events)
    else:
        x, y, t, p = load_clip_phase(args.clip)
    n = len(x)
    print(f"{n} events, {(t[-1]-t[0])/1e6:.1f}s at 1x speed", flush=True)

    hw = DynapcnnNetwork(snn=model.spiking_backbone, discretize=True,
                         input_shape=(2, 128, 128), dvs_input=True)

    def _no_sensor(cfg):
        cfg.dvs_layer.pass_sensor_events = False
        cfg.dvs_layer.monitor_enable = False
        cfg.dvs_layer.raw_monitor_enable = True
        return cfg

    hw.to(device=args.device, chip_layers_ordering="auto",
          monitor_layers=["dvs", -1], config_modifier=_no_sensor)
    print(f"deployed — layer->core map: {hw.chip_layers_ordering}", flush=True)

    in_buf = hw.samna_input_buffer
    out_buf = hw.samna_output_buffer

    events = []
    scale = 1.0 / max(args.speed, 1e-9)
    for i in range(n):
        e = samna.speck2f.event.DvsEvent()
        e.x = int(x[i]); e.y = int(y[i]); e.p = bool(p[i])
        e.timestamp = int(t[i] * scale)
        events.append(e)

    # --- visualization state ---
    viz = None
    if not args.no_viz:
        import matplotlib
        import matplotlib.pyplot as plt
        plt.ion()
        fig = plt.figure(figsize=(13, 6.5))
        fig.canvas.manager.set_window_title(f"Speck2f live — {args.arch}")
        ax_ev = fig.add_subplot(1, 2, 1)
        ax_ev.set_title("events (last 30ms)")
        ax_ev.set_xticks([]); ax_ev.set_yticks([])
        frame = np.zeros((128, 128, 3), dtype=float)
        im = ax_ev.imshow(frame, interpolation="nearest", vmin=0, vmax=1)
        ax_tx = fig.add_subplot(1, 2, 2)
        ax_tx.axis("off")
        big = ax_tx.text(0.5, 0.72, "—", ha="center", va="center",
                         fontsize=44, fontweight="bold")
        sub = ax_tx.text(0.5, 0.5, "", ha="center", va="center", fontsize=15)
        bars_ax = fig.add_axes([0.58, 0.08, 0.36, 0.30])
        bars = bars_ax.bar(range(n_classes), np.zeros(n_classes),
                           color=["#3498db"] * n_classes)
        bars_ax.set_xticks(range(n_classes))
        bars_ax.set_xticklabels([n[:5] for n in names], fontsize=9)
        bars_ax.set_title("output spikes per class")
        fig.tight_layout()
        viz = (fig, im, frame, big, sub, bars, plt)

    def update_viz(xa, ya, pa, counts, decision, conf):
        if viz is None: return
        fig, im, frame, big, sub, bars, plt = viz
        frame *= 0.55                              # decay -> ~recent window
        if len(xa):
            on = pa.astype(bool)
            frame[ya[on], xa[on], 0] = 1.0         # ON = red channel
            frame[ya[~on], xa[~on], 2] = 1.0       # OFF = blue channel
        im.set_data(np.clip(frame, 0, 1))
        big.set_text(decision)
        sub.set_text(conf)
        for b, c in zip(bars, counts):
            b.set_height(c)
        bars[0].axes.set_ylim(0, max(10, max(counts) * 1.2))
        plt.pause(0.001)

    _ = out_buf.get_events()
    reset_timestamps(hw.device)
    enable_timestamps(hw.device)

    print("replaying — live output:", flush=True)
    counts = np.zeros(n_classes, dtype=np.int64)
    from collections import deque
    trail = deque(maxlen=30 if args.arch == "phase" else 10**9)  # ~12k evs window for phase
    SLICE = 400
    t0 = time.time()
    for s in range(0, n, SLICE):
        in_buf.write(events[s:s + SLICE])
        span = (int(events[min(s + SLICE - 1, n - 1)].timestamp) -
                int(events[s].timestamp)) * 1e-6
        time.sleep(max(0.004, span * 0.85))
        outs = out_buf.get_events()
        newc = np.zeros(n_classes, dtype=np.int64)
        for e_ in outs:
            f_ = getattr(e_, "feature", -1)
            if 0 <= f_ < n_classes:
                newc[f_] += 1
        counts += newc
        trail.append(newc)
        win_counts = np.sum(np.array(trail), axis=0) if args.arch == "phase" else counts
        counts = win_counts if args.arch == "phase" else counts
        if counts.sum() > 0:
            order = np.argsort(counts)[::-1]
            win, second = counts[order[0]], counts[order[1]]
            conf = 100.0 * (win - second) / max(counts.sum(), 1)
            decision = names[order[0]]
            ctxt = f"{conf:.0f}% margin | {int(counts.sum())} spikes"
        else:
            decision, ctxt = "—", "waiting for output spikes"
        update_viz(x[s:s + SLICE], y[s:s + SLICE], p[s:s + SLICE], counts, decision, ctxt)
        if s % (SLICE * 25) == 0:
            elapsed = (int(t[min(s, n - 1)]) - int(t[0])) / 1e6
            print(f"  t+{elapsed:5.1f}s  ev{s:6d}/{n}  spikes {counts.tolist()}  -> {decision}", flush=True)

    time.sleep(2.5)
    for e_ in out_buf.get_events():
        f_ = getattr(e_, "feature", -1)
        if 0 <= f_ < n_classes:
            counts[f_] += 1

    order = np.argsort(counts)[::-1]
    print(f"\nFINAL VERDICT: {names[order[0]]}  ({counts.tolist()})  "
          f"wall time {time.time()-t0:.0f}s", flush=True)
    if viz is not None:
        big.set_text(names[order[0]])
        sub.set_text("FINAL — close window to exit")
        plt.ioff(); plt.show()
    try:
        disable_timestamps(hw.device)
    except Exception:
        pass


if __name__ == "__main__":
    main()
