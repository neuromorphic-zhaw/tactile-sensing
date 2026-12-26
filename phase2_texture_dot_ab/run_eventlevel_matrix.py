"""Run a matrix of per-clip event-level validation jobs.

Each clip is a separate Python process. That is deliberate:
  * specksim gets fresh neuron state per clip and memory is released at exit
  * silicon gets a fresh deploy per clip (required because on-chip IAF is non-leaky)
  * one bad clip does not contaminate the rest of the matrix

Example:
    python run_eventlevel_matrix.py --engine chip --arch tex \
        --models demo_kit/models/tex_champion.pt demo_kit/models/tex_cw2_candidate.pt
"""

import argparse
import concurrent.futures
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
VALIDATOR = os.path.join(HERE, "validate_eventlevel_local.py")
PY = "/home/ronald/speck/bin/python"


def one_job(model, clip, args):
    stem = os.path.splitext(os.path.basename(model))[0]
    out_json = os.path.join(args.outdir, args.engine, args.arch, stem,
                            f"clip{clip:02d}.json")
    if os.path.exists(out_json):
        return (model, clip, 0, "skip")
    logdir = os.path.join(args.outdir, "logs")
    os.makedirs(logdir, exist_ok=True)
    log = os.path.join(logdir, f"{args.engine}_{args.arch}_{stem}_clip{clip:02d}.log")
    cmd = [PY, "-u", VALIDATOR,
           "--engine", args.engine, "--arch", args.arch,
           "--model", os.path.abspath(model),
           "--cond", args.cond,
           "--clip_idx", str(clip),
           "--outdir", os.path.abspath(args.outdir),
           "--device", args.device,
           "--speed", str(args.speed),
           "--pace", str(args.pace),
           "--settle", str(args.settle),
           "--sim_chunk", str(args.sim_chunk),
           "--sim_pause", str(args.sim_pause)]
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    t0 = time.time()
    with open(log, "w") as lf:
        rc = subprocess.call(cmd, stdout=lf, stderr=subprocess.STDOUT,
                             cwd=os.path.dirname(HERE), env=env)
    status = "ok" if rc == 0 else f"FAIL rc={rc}"
    return (model, clip, rc, f"{status} {time.time()-t0:.0f}s log={log}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", choices=["specksim", "chip"], required=True)
    ap.add_argument("--arch", choices=["tex", "phase"], required=True)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--cond", default="dot", choices=["dot", "nodot"])
    ap.add_argument("--clips", default="0-14",
                    help="comma/range list, e.g. 0-14 or 0,3,6")
    ap.add_argument("--parallel", type=int, default=1)
    ap.add_argument("--outdir", default=os.path.join(HERE, "validation_eventlevel"))
    ap.add_argument("--device", default="speck2fdevkit:0")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--pace", type=float, default=0.05)
    ap.add_argument("--settle", type=float, default=0.4)
    ap.add_argument("--sim_chunk", type=int, default=20000)
    ap.add_argument("--sim_pause", type=float, default=0.05)
    args = ap.parse_args()

    clips = []
    for part in args.clips.split(","):
        if "-" in part:
            a, b = [int(x) for x in part.split("-", 1)]
            clips.extend(range(a, b + 1))
        elif part.strip():
            clips.append(int(part))
    jobs = [(m, c) for m in args.models for c in clips]
    if args.engine == "chip" and args.parallel != 1:
        print("chip validation forced to --parallel 1 (single physical device)")
        args.parallel = 1
    print(f"{len(jobs)} jobs | engine={args.engine} arch={args.arch} parallel={args.parallel}",
          flush=True)
    failures = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.parallel) as ex:
        futs = [ex.submit(one_job, m, c, args) for m, c in jobs]
        for fut in concurrent.futures.as_completed(futs):
            model, clip, rc, msg = fut.result()
            stem = os.path.splitext(os.path.basename(model))[0]
            print(f"[{stem} clip{clip:02d}] {msg}", flush=True)
            failures += int(rc != 0)
    print(f"matrix complete — failures/nonzero exits: {failures}", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
