"""Replay a raw .h5 press-cycle clip through the chip's phase model while
capturing output spikes aligned to the TRUE phase marks. Offline decode tuning
ground truth: what does silicon actually output during true approach / touch /
retreat in THIS environment?

    python3 capture_replay.py --model models/phase_champion.pt \
        --clip ../envtest/dot/flat/2026-12-02_flat_01.h5 --out cap_flat01.npz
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
from train_phase import PhaseNet

TOUCH_CAP_US = 3_000_000


def load_clip_phase_marked(h5_path):
    """concatenated approach + 3s-touch + retreat, rebased contiguous —
    returns events plus the phase boundaries in the SAME rebased timeline."""
    with h5py.File(h5_path) as f:
        names = [x.decode() for x in f["phase_name"][:]]
        idx = f["phase_idx"][:].tolist()
        ai, ti, ri = idx[names.index("approach")], idx[names.index("touch")], idx[names.index("retreat")]
        x = f["x"][:]; y = f["y"][:]; t = f["t"][:]; p = f["p"][:]
    n = len(x)
    cap_i = min(int(np.searchsorted(t, t[min(ti, n - 1)] + TOUCH_CAP_US)), n)
    segs = [(ai, ti, "approach"), (ti, cap_i, "touch"), (ri, n, "retreat")]
    xs, ys, ts, ps, cursor = [], [], [], [], 0.0
    bounds = []
    for a, z, nm in segs:
        xs.append(x[a:z]); ys.append(y[a:z]); ps.append(p[a:z])
        tt = t[a:z].astype(np.float64)
        if len(tt):
            tt = tt - tt[0] + cursor
            bounds.append((nm, cursor, tt[-1]))
            cursor = tt[-1] + 3000
        ts.append(tt)
    x = np.concatenate(xs); y = np.concatenate(ys)
    t = np.concatenate(ts); p = np.concatenate(ps)
    return x, y, (t - t[0]).astype(np.int64), p, bounds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--clip", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="speck2fdevkit:0")
    ap.add_argument("--speed", type=float, default=0.5)
    ap.add_argument("--phase", default=None,
                    help="inject only this phase segment (approach/touch/retreat)")
    args = ap.parse_args()

    sd = torch.load(args.model, map_location="cpu")
    model = PhaseNet(nt=166)
    model.load_state_dict({k: v for k, v in sd.items() if not k.endswith(".v_mem")}, strict=False)
    with torch.no_grad():
        _ = model(torch.zeros((1, 166, 2, 128, 128)))
    n_classes = 3

    x, y, t, p, bounds = load_clip_phase_marked(args.clip)
    if args.phase:
        seg_map = {"approach": 0, "touch": 1, "retreat": 2}  # segs build order
        _nm, a_us, b_us = bounds[seg_map[args.phase]]
        m = (t >= a_us) & (t <= b_us)
        x, y, t, p = x[m], y[m], (t[m] - int(a_us)).astype(np.int64), p[m]
        print(f"phase {args.phase}: {int(m.sum())} events isolated", flush=True)
    n = len(x)
    print(f"{n} events; phase bounds(rebased us): {bounds}", flush=True)

    hw = DynapcnnNetwork(snn=model.spiking_backbone, discretize=True,
                         input_shape=(2, 128, 128), dvs_input=True)

    def _no_sensor(cfg):
        cfg.dvs_layer.pass_sensor_events = False
        cfg.dvs_layer.monitor_enable = False
        cfg.dvs_layer.raw_monitor_enable = True
        return cfg

    hw.to(device=args.device, chip_layers_ordering="auto",
          monitor_layers=["dvs", -1], config_modifier=_no_sensor)
    print("deployed", flush=True)

    in_buf = hw.samna_input_buffer
    out_buf = hw.samna_output_buffer

    scale = 1.0 / max(args.speed, 1e-9)
    events = []
    for i in range(n):
        e = samna.speck2f.event.DvsEvent()
        e.x = int(x[i]); e.y = int(y[i]); e.p = bool(p[i])
        e.timestamp = int(t[i] * scale)
        events.append(e)

    _ = out_buf.get_events()
    reset_timestamps(hw.device)
    enable_timestamps(hw.device)

    SLICE = 400
    log_pos, log_counts = [], []
    print("replaying+capturing", flush=True)
    t0 = time.time()
    for s in range(0, n, SLICE):
        in_buf.write(events[s:s + SLICE])
        span = (int(events[min(s + SLICE - 1, n - 1)].timestamp) -
                int(events[s].timestamp)) * 1e-6
        time.sleep(max(0.004, span * 0.85))
        outs = out_buf.get_events()
        c = np.zeros(n_classes, dtype=np.int64)
        for e_ in outs:
            f_ = getattr(e_, "feature", -1)
            if 0 <= f_ < n_classes:
                c[f_] += 1
        # position in the ORIGINAL rebased input timeline (us) at end of slice
        log_pos.append(int(t[min(s + SLICE - 1, n - 1)]))
        log_counts.append(c)
    time.sleep(2.0)
    tail = np.zeros(n_classes, dtype=np.int64)
    for e_ in out_buf.get_events():
        f_ = getattr(e_, "feature", -1)
        if 0 <= f_ < n_classes:
            tail[f_] += 1
    try:
        disable_timestamps(hw.device)
    except Exception:
        pass

    np.savez(args.out,
             pos_us=np.array(log_pos), counts=np.array(log_counts),
             tail=tail,
             bounds=np.array([(b[1], b[2]) for b in bounds]),
             names=np.array([b[0] for b in bounds]))
    print(f"SAVED {args.out}  wall {time.time()-t0:.0f}s  tail {tail.tolist()}", flush=True)


if __name__ == "__main__":
    main()
