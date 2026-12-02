"""LIVE phase-2 demo — real-time sensor stream through the physical Speck2f.

The DVS sensor (watching the gel) feeds the chip directly; this script only
deploys the model and visualizes what comes back. No injection, no replay —
the real deployment scenario.

  --arch tex    surface classification: trailing-window integration, verdict
                + confidence update continuously as you press surfaces
  --arch phase  phase detection: current press-cycle phase streaming live

    python live_demo.py --arch tex   --model runs/dot_evT166_s2/best.pt
    python live_demo.py --arch phase --model runs/ph_dot_base/best.pt

Caveats: continuous non-leaky operation means membrane state accumulates
over many minutes — if decisions get sloppy after a long session, redeploy
(quick) for a fresh start. Idle detection uses output-spike thresholds.
"""
import argparse, os, sys, time
from collections import deque
import numpy as np
import torch
import samna
from sinabs.backend.dynapcnn import DynapcnnNetwork

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

SURFACES = ["flat", "curved", "edge", "soft", "grid"]
PHASES = ["APPROACH", "TOUCH", "RETREAT"]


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
    ap.add_argument("--device", default="speck2fdevkit:0")
    ap.add_argument("--window", type=float, default=0.5, help="display update period s")
    ap.add_argument("--trail", type=int, default=6, help="trailing integration windows")
    ap.add_argument("--threshold", type=int, default=8, help="min spikes for a verdict")
    ap.add_argument("--no_viz", action="store_true")
    args = ap.parse_args()

    names = SURFACES if args.arch == "tex" else PHASES
    model, n_classes = build_model(args.arch, args.model)
    print(f"loaded {os.path.basename(args.model)} — {n_classes} classes", flush=True)

    hw = DynapcnnNetwork(snn=model.spiking_backbone, discretize=True,
                         input_shape=(2, 128, 128), dvs_input=True)

    def _enable_raw_dvs(cfg):
        cfg.dvs_layer.raw_monitor_enable = True
        return cfg

    hw.to(device=args.device, chip_layers_ordering="auto",
          monitor_layers=["dvs", -1], config_modifier=_enable_raw_dvs)
    print(f"deployed — layer->core map: {hw.chip_layers_ordering}", flush=True)
    sink = samna.graph.sink_from(hw.samna_device.get_model().get_source_node())

    viz = None
    if not args.no_viz:
        import matplotlib.pyplot as plt
        plt.ion()
        fig = plt.figure(figsize=(13, 6.5))
        fig.canvas.manager.set_window_title(f"Speck2f LIVE — {args.arch}")
        ax_ev = fig.add_subplot(1, 2, 1)
        ax_ev.set_title("sensor events (live)")
        ax_ev.set_xticks([]); ax_ev.set_yticks([])
        frame = np.zeros((128, 128, 3), dtype=float)
        im = ax_ev.imshow(frame, interpolation="nearest", vmin=0, vmax=1)
        ax_tx = fig.add_subplot(1, 2, 2)
        ax_tx.axis("off")
        big = ax_tx.text(0.5, 0.72, "idle", ha="center", va="center",
                         fontsize=44, fontweight="bold")
        sub = ax_tx.text(0.5, 0.5, "", ha="center", va="center", fontsize=15)
        bars_ax = fig.add_axes([0.58, 0.08, 0.36, 0.30])
        bars = bars_ax.bar(range(n_classes), np.zeros(n_classes), color="#3498db")
        bars_ax.set_xticks(range(n_classes))
        bars_ax.set_xticklabels([n[:5] for n in names], fontsize=9)
        bars_ax.set_title("output spikes (trailing window)")
        fig.tight_layout()
        viz = (fig, im, frame, big, sub, bars, plt)

    print(f"live — {args.window}s updates, Ctrl-C quits", flush=True)
    trail = deque(maxlen=args.trail)
    try:
        while True:
            time.sleep(args.window)
            counts = np.zeros(n_classes, dtype=np.int64)
            dvs_x, dvs_y, dvs_p = [], [], []
            for e in sink.get_events():
                tn = type(e).__name__
                if tn == "Spike" and 0 <= getattr(e, "feature", -1) < n_classes:
                    counts[e.feature] += 1
                elif tn == "DvsEvent":
                    dvs_x.append(e.x); dvs_y.append(e.y); dvs_p.append(1 if e.p else 0)
            trail.append(counts)
            wc = np.sum(np.array(trail), axis=0)
            total = wc.sum()
            if total >= args.threshold:
                order = np.argsort(wc)[::-1]
                margin = 100.0 * (wc[order[0]] - wc[order[1]]) / max(total, 1)
                verdict = names[order[0]]
                ctxt = f"{margin:.0f}% margin | {int(total)} spikes"
            else:
                verdict, ctxt = "idle", f"{int(total)} spikes"
            print(f"{verdict:>9s} | {wc.tolist()} dvs={len(dvs_x)}", flush=True)
            if viz is not None:
                fig, im, frame, big, sub, bars, plt = viz
                frame *= 0.5
                if dvs_x:
                    xa = np.clip(np.array(dvs_x), 0, 127); ya = np.clip(np.array(dvs_y), 0, 127)
                    pa = np.array(dvs_p).astype(bool)
                    frame[ya[pa], xa[pa], 0] = 1.0
                    frame[ya[~pa], xa[~pa], 2] = 1.0
                im.set_data(np.clip(frame, 0, 1))
                big.set_text(verdict)
                sub.set_text(ctxt)
                for b, c in zip(bars, wc):
                    b.set_height(c)
                bars[0].axes.set_ylim(0, max(10, wc.max() * 1.2))
                plt.pause(0.001)
    except KeyboardInterrupt:
        print("\nstopped")


if __name__ == "__main__":
    main()
