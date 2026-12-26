"""Measure last-core output activity on silicon with the sensor disabled and
zero injected input. This is the control condition for replay validation.

    python probe_chip_noise.py --arch phase \
        --model demo_kit/models/phase_rw2_candidate.pt --seconds 10 \
        --out validation_eventlevel/noise_phase_rw2.json
"""

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from validate_eventlevel_local import build_model, deploy_chip, chip_drain


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=["tex", "phase"], required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--device", default="speck2fdevkit:0")
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    model, n_classes = build_model(args.arch, args.model)
    hw = deploy_chip(model, args.device)
    print(f"deployed {os.path.basename(args.model)}; measuring zero-input output",
          flush=True)
    out_buf = hw.samna_output_buffer
    _ = out_buf.get_events()
    rows = []
    t0 = time.time()
    while time.time() - t0 < args.seconds:
        time.sleep(1.0)
        rows.append(chip_drain(out_buf, n_classes).astype(int).tolist())
        print(f"  {(time.time()-t0):4.0f}s {rows[-1]} total={sum(rows[-1])}",
              flush=True)
    arr = np.array(rows, dtype=np.int64)
    result = {
        "arch": args.arch, "model": os.path.abspath(args.model),
        "seconds": args.seconds, "per_second_counts": arr.tolist(),
        "total_counts": arr.sum(axis=0).astype(int).tolist(),
        "total_spikes": int(arr.sum()),
        "mean_spikes_per_second": float(arr.sum() / max(args.seconds, 1e-9)),
        "note": "sensor disabled; zero injected input; fresh deploy",
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(result, open(args.out, "w"), indent=2)
    print(f"wrote {args.out}; total {result['total_spikes']}", flush=True)


if __name__ == "__main__":
    main()
