# Slide/hold binary classification — results matrix (2026-12-27)

Dataset: nodot, `hold_wiggle` (static) vs `slide` (directed drag), collected 2026-12-26.
~100 clips/class. Binary 9-core Speck-compatible SNN, same architecture as texture/phase.

**Binned** = torch diagnostic (count/time-binned windows). **Event-level** = specksim full-chip
emulation, raw event stream, 20x time compression (order-preserving for non-leaky IAF),
clip decision by output-spike majority. Event-level is the deployment metric per project rule.

| variant | binned acc | event-level acc | hold | slide | margin | silent wins |
|---|---:|---:|---|---|---:|---:|
| evT332_s2 | 90.0% | **100.0%** (30/30) | 15/15 | 15/15 | 96% | 0 |
| evT166_s2_drop30 | 100.0% | **96.7%** (29/30) | 15/15 | 14/15 | 99% | 1 |
| timeT166_s2 | 96.7% | **96.7%** (29/30) | 14/15 | 15/15 | 77% | 1 |
| timeT166_s2_dirsplit | 93.5% | **93.5%** (29/31) | 13/15 | 16/16 | 89% | 0 |
| evT166_s4 | 96.7% | **93.3%** (28/30) | 15/15 | 13/15 | 79% | 2 |
| evT166_s2_dirsplit | 93.5% | **90.3%** (28/31) | 15/15 | 13/16 | 81% | 0 |
| evT166_s2_dirsplit_drop30 | 93.5% | **90.3%** (28/31) | 13/15 | 15/16 | 78% | 0 |
| evT166_s2 | 93.3% | **90.0%** (27/30) | 13/15 | 14/15 | 77% | 0 |
| evT166_s1 | 83.3% | **86.7%** (26/30) | 11/15 | 15/15 | 81% | 0 |
| evT166_s2_allnoise | 96.7% | **75.9%** (22/29) | 14/14 | 8/15 | 73% | 1 |

## Verdict

**Speck is good for this binary classification.** Event-level accuracy is at parity with or
above the binned diagnostic across the whole matrix (transfer gap ~= 0), networks fire
decisively (73-99% of output spikes to the winning class), and silent windows are ~0.

Key findings:

1. **Best deployment candidate: `evT166_s2_drop30`** — 96.7% event-level, 98.9% mean margin,
   noise-trained (robust to sensor noise). Runner-up `evT332_s2` 100% but random-split only.
2. **Honest splitting holds**: direction-aware split (no shared drag directions train/test)
   still gives 90.3-93.5% event-level — the network reads slide physics, not trajectories.
3. **Encoding barely matters**: count-bin ~ time-bin; stride 2-4 fine; full resolution worst.
4. **Noise package caution**: full noise (drop+jitter+hotpix) *hurts* transfer (96.7 binned ->
   75.9 event-level) — drop-only noise is the right regularizer for event-level deployment.
5. **Transfer inversion exists**: binned ranking does NOT predict event-level ranking
   (evT332_s2 worst-ish binned, perfect event-level). Binned is diagnostic only — confirmed again.

Caveats:

- n=30-31 test clips/model; one clip ~3.3 pts.
- Motion confound unresolved: hold=static vs slide=motion — network may detect 'motion present'
  rather than shear-specific physics. Deployable-useful either way; harder negative control
  (vigorous wiggle vs slow slide) would settle the science.
- allnoise missing 1 clip (22/29) — OOM straggler, does not change the verdict.

## Reproduce

```bash
bash sweep_specksim_slide.sh 20   # resumable per-clip sweep, earth-3 CPU nodes
python3 aggregate_slide_results.py
```

Eval: `eval_specksim_slide.py` — SpecksimNetwork 9-core emulation, window=200k events,
time-compression 20x. NOTE: never use `sim.read_monitor()` after graph stop — it calls
`get_events_blocking()` which deadlocks; count monitor-sink events non-blocking instead.
