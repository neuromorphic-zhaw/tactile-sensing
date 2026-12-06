"""Record the chip's output spikes during live press cycles — ground-truth
capture for offline decode tuning. No GUI: just deploy, stream, log.

Usage:
    python3 record_live_cycle.py --model models/phase_champion.pt --dur 75 --out cycle_rec.npz

While it runs, perform 2-3 deliberate press cycles:
    3s idle -> slow descent (2-3s) -> hold (3-4s) -> decisive liftoff -> 3s idle
Saves: out_t (spike wall-times), out_f (spike class), dvs_counts per 50ms bin.
"""
import argparse, os, sys, time
import numpy as np
import torch
import samna
from sinabs.backend.dynapcnn import DynapcnnNetwork

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_phase import PhaseNet


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--device", default="speck2fdevkit:0")
    ap.add_argument("--dur", type=float, default=75.0)
    ap.add_argument("--out", default="cycle_rec.npz")
    args = ap.parse_args()

    sd = torch.load(args.model, map_location="cpu")
    model = PhaseNet(nt=166)
    model.load_state_dict({k: v for k, v in sd.items() if not k.endswith(".v_mem")}, strict=False)
    with torch.no_grad():
        _ = model(torch.zeros((1, 166, 2, 128, 128)))
    n_classes = 3
    print("model loaded", flush=True)

    hw = DynapcnnNetwork(snn=model.spiking_backbone, discretize=True,
                         input_shape=(2, 128, 128), dvs_input=True)

    def _cfg(cfg):
        cfg.dvs_layer.monitor_enable = True
        cfg.dvs_layer.raw_monitor_enable = True
        cfg.dvs_filter.enable = True
        cfg.dvs_filter.hot_pixel_filter_enable = True
        cfg.dvs_filter.threshold = 10
        return cfg

    hw.to(device=args.device, chip_layers_ordering="auto",
          monitor_layers=["dvs", -1], config_modifier=_cfg)
    print("deployed", flush=True)
    dk = hw.samna_device
    sink = samna.graph.sink_from(dk.get_model().get_source_node())

    BIN = 0.05
    nbins = int(args.dur / BIN) + 2
    dvs_counts = np.zeros(nbins, dtype=np.int64)
    out_t, out_f = [], []

    print(f"RECORDING {args.dur:.0f}s — start your cycles NOW", flush=True)
    t0 = time.time()
    while time.time() - t0 < args.dur:
        now = time.time() - t0
        b = int(now / BIN)
        for e in sink.get_events():
            tn = type(e).__name__
            if tn == "Spike":
                f = getattr(e, "feature", -1)
                if 0 <= f < n_classes:
                    out_t.append(now); out_f.append(f)
            elif hasattr(e, "x"):
                if 0 <= b < nbins:
                    dvs_counts[b] += 1
        el = time.time() - t0
        if int(el) % 5 == 0:
            print(f"\r  t+{el:4.1f}s  spikes={len(out_t)}  dvs_last_bin={dvs_counts[min(b, nbins-1)]}   ",
                  end="", flush=True)
        time.sleep(0.004)

    for e in sink.get_events():
        if type(e).__name__ == "Spike" and 0 <= getattr(e, "feature", -1) < n_classes:
            out_t.append(time.time() - t0); out_f.append(e.feature)

    np.savez(args.out, out_t=np.array(out_t), out_f=np.array(out_f),
             dvs_counts=dvs_counts, bin_s=BIN)
    print(f"\nSAVED {args.out}: {len(out_t)} output spikes, {int(dvs_counts.sum())} dvs events", flush=True)


if __name__ == "__main__":
    main()
