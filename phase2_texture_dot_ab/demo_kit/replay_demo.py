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
    ap.add_argument("--speed", type=float, default=0.5, help="time compression (2 = twice as fast)")
    ap.add_argument("--gains", default="1,1,1,1,1",
                    help="per-class host-side readout calibration, comma-separated "
                         "(tex order: flat,curved,edge,soft,grid)")
    ap.add_argument("--no_viz", action="store_true")
    ap.add_argument("--autoexit", action="store_true",
                    help="don't hold the final window — exit right after the verdict")
    ap.add_argument("--pace", type=float, default=0.05,
                    help="extra per-slice pacing s — CRITICAL: fast injection drops events "
                         "in the input path, starving the chip (measured: ~60 vs ~1300 "
                         "output spikes on the same clip). Viz rendering adds this naturally.")
    ap.add_argument("--max_events", type=int, default=200000)
    ap.add_argument("--slow_clk", type=int, default=0)
    args = ap.parse_args()

    names = SURFACES if args.arch == "tex" else PHASES
    gains = np.array([float(g) for g in args.gains.split(",")], dtype=float)
    model, n_classes = build_model(args.arch, args.model)
    if len(gains) != n_classes:
        raise SystemExit(f"--gains needs {n_classes} values, got {len(gains)}")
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

    kw = dict(monitor_layers=["dvs", -1], config_modifier=_no_sensor)
    if args.slow_clk:
        kw["slow_clk_frequency"] = args.slow_clk
    hw.to(device=args.device, chip_layers_ordering="auto", **kw)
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

    # --- visualization state (tkinter — matplotlib windows are unreliable in this WSL env) ---
    viz = None
    if not args.no_viz:
        import tkinter as tk
        root = tk.Tk()
        root.title(f"Speck2f replay — {args.arch}")
        ZOOM = 4
        frame = np.zeros((128, 128, 3), dtype=float)
        ev_lbl = tk.Label(root)
        ev_lbl.grid(row=0, column=0, rowspan=8, padx=6, pady=6)
        right = tk.Frame(root)
        right.grid(row=0, column=1, sticky="n", padx=8)
        big = tk.Label(right, text="—", font=("Arial", 40, "bold"))
        big.pack(pady=(16, 0))
        sub = tk.Label(right, text="", font=("Consolas", 12))
        sub.pack()
        bcv = tk.Canvas(right, width=300, height=30 * n_classes + 30, bg="white")
        bcv.pack(pady=10)
        tk.Label(right, text="events: red=ON blue=OFF", font=("Consolas", 9), fg="#888888").pack()
        _imgref = [None]     # keep ref or Tk garbage-collects -> blank panel

        def render(counts, decision, conf):
            z = np.clip(frame, 0, 1)
            z = np.repeat(np.repeat(z, ZOOM, axis=0), ZOOM, axis=1)
            u8 = (z * 255).astype(np.uint8)
            ppm = b"P6 %d %d 255\n" % (u8.shape[1], u8.shape[0]) + u8.tobytes()
            img = tk.PhotoImage(data=ppm, format="PPM")
            _imgref[0] = img
            ev_lbl.config(image=img)
            big.config(text=decision)
            sub.config(text=conf)
            bcv.delete("all")
            mx = max(10, int(max(counts)))
            for i, c in enumerate(counts):
                y0 = 8 + i * 30
                w = int(200 * c / mx)
                bcv.create_rectangle(70, y0, 70 + w, y0 + 20, fill="#3498db", outline="")
                bcv.create_text(66, y0 + 10, text=names[i][:7], anchor="e", font=("Consolas", 9))
                bcv.create_text(74 + w, y0 + 10, text=str(int(c)), anchor="w", font=("Consolas", 9))
            root.update()

        viz = (frame, render, root)

    def update_viz(xa, ya, pa, counts, decision, conf):
        if viz is None: return
        frame, render = viz[0], viz[1]
        frame *= 0.55                              # decay -> ~recent window
        if len(xa):
            on = pa.astype(bool)
            frame[ya[on], xa[on], 0] = 1.0         # ON = red channel
            frame[ya[~on], xa[~on], 2] = 1.0       # OFF = blue channel
        render(counts, decision, conf)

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
        time.sleep(max(0.004, span * 0.85) + (args.pace if viz is None else 0.0))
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
        eff = counts * gains                       # calibrated readout
        if eff.sum() > 0:
            order = np.argsort(eff)[::-1]
            win, second = eff[order[0]], eff[order[1]]
            conf = 100.0 * (win - second) / max(eff.sum(), 1)
            decision = names[order[0]]
            ctxt = f"{conf:.0f}% margin | {int(eff.sum())} spikes"
        else:
            decision, ctxt = "—", "waiting for output spikes"
        update_viz(x[s:s + SLICE], y[s:s + SLICE], p[s:s + SLICE], eff, decision, ctxt)
        if s % (SLICE * 25) == 0:
            elapsed = (int(t[min(s, n - 1)]) - int(t[0])) / 1e6
            print(f"  t+{elapsed:5.1f}s  ev{s:6d}/{n}  spikes {eff.astype(int).tolist()}  -> {decision}", flush=True)

    time.sleep(2.5)
    if args.arch != "phase":
        for e_ in out_buf.get_events():
            f_ = getattr(e_, "feature", -1)
            if 0 <= f_ < n_classes:
                counts[f_] += 1

    eff = counts * gains
    order = np.argsort(eff)[::-1]
    print(f"\nFINAL VERDICT: {names[order[0]]}  gained={eff.astype(int).tolist()}  raw={counts.astype(int).tolist()}  "
          f"wall time {time.time()-t0:.0f}s", flush=True)
    if viz is not None and not args.autoexit:
        viz[1](eff, names[order[0]], f"FINAL: {names[order[0]]}")
        # hold the verdict frame for the camera, then exit CLEANLY on our own —
        # hard kills while the device is open wedge the chip for the next run
        t_end = time.time()
        try:
            while time.time() - t_end < 25.0:
                viz[2].update()
                time.sleep(0.1)
        except Exception:
            pass
    try:
        disable_timestamps(hw.device)
    except Exception:
        pass


if __name__ == "__main__":
    main()
