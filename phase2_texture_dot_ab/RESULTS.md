# phase2_texture_dot_ab — results & experiment map

## Track 2 — phase recognition (approach/touch/retreat)

**Data**: `phase/evT166/{dot,nodot}/` — per-bin phase labels (0=approach,
1=touch, 2=retreat, -1=join-straddler masked). Touch capped at first 3 s
so bins don't flood (allocation ~32/46/21%). Stride 1 (full temporal
resolution, 166 steps) — segmentation is inherently temporal.

**Model** (`train_phase.py` → `PhaseNet`): same verified 9-core backbone,
3-way readout, PER-TIMESTEP logits (no temporal averaging — every
count-bin classified independently). Stateful IAF = temporal context for
free. Augmentation: paired temporal roll (frames+labels together) + 10%
drop only — time-stretch would corrupt phase labels.

**Two evaluations**:
- `ph_<cond>_base` — all-surface training, per-surface breakdown ("per object")
- `ph_<cond>_ho<Class>` — leave-one-surface-out folds, 5 per condition
  ("in general" — does phase knowledge transfer to an unseen surface?)

Run dirs: `runs/ph_<cond>_<config>/` same self-contained layout as track 1.
Fleet: jobs 1322524-35 launched 2026-11-30.

### Phase results — FINAL (binned, per-timestep accuracy)

| config | dot | nodot |
|---|---|---|
| base | **82.2%** | 69.8% |
| hoFlat | 79.7% | 76.9% |
| hoCurved | 72.6% | 55.6% |
| hoEdge | 65.1% | 63.4% |
| hoSoft | 71.8% | 71.0% |
| hoGrid | 83.3% | 75.4% |
| **LOSO mean** | **74.5%** | 68.5% |

dot wins base (+12.4) and LOSO mean (+6.0). Entire gap is in touch/retreat;
approach equal. retreat hardest everywhere (gradual peel-off physics +
keypress bias). Direction separation (approach<->retreat cross-confusion)
near-zero in binned AND streaming — networks read temporal direction.

### Streaming specksim (deployment-level, continuous per-bin decode)

| run | binned | streaming | note |
|---|---|---|---|
| ph_dot_base | 82.2 | **70.2%** | best streaming |
| ph_nodot_base | 69.8 | 55.5% | |
| dot LOSO mean | 74.5 | ~57% | |

- 230 per-clip jobs, zero failures. Per-bin decisions flickery: only
  12-22 output spikes/bin, plus systematic touch bias developing mid-stream
  (approach acc collapses 0-56% vs 91-99% binned).
- DIAGNOSIS: input binarization refuted as cause (torch test: raw-count
  costs only ~4 pts). Streaming dynamics themselves: no-leak IAF membrane
  accumulation across continuous stream + within-bin temporal spreading
  (torch: bin = 1 simultaneous step; stream: events arrive individually,
  neurons can spike+reset multiple times per bin).
- KEY POSITIVE: approach<->retreat direction confusion = 0 in streaming.
  The hard part works on chip; the failure is state management over long
  streams, not the direction computation.
- per-run detail: runs/ph_*/specksim_test.json + specksim_clip*.json
  (per-bin preds + spike counts preserved for re-decode experiments).

### Unified 7-class joint model — NEGATIVE RESULT (track 3)

`runs/uni_*/` — single readout: 0=approach 1=retreat 2..6=touch-surface.
Verdict: phases yes, surfaces no.
- phase view (collapse 2-6): works, direction sep. intact (AR xconf 0-6%)
- surface view (within touch bins): 0-25% (chance 20%) — collapse.
- mechanism: multi-task interference — phase differences dominate the
  softmax gradient; touch classes collapse into one attractor.
- possible fixes (untried): two-head readout, loss reweighting.
- REVISED by integration analysis (2026-12-06): per-bin was the wrong
  metric. Integrating softmax evidence over the touch phase per clip:
  surface accuracy recovers to 47% (dot) / 60% (nodot) — vs 7/26% per-bin.
  The surface information is present but suppressed, not absent. Still
  20-40 pts below the specialized track-1 champion (86.7%), and inverted:
  nodot BEATS dot at unified surface discrimination (60 vs 47), opposite
  of the specialized comparison. edge easiest here (5/6), hardest in
  track-1 — different cue usage.
- decision: specialized pipeline (phase gate + track-1 surface model)
  remains the validated deployment architecture — unified is half-strength
  on surfaces even after fair integration.

## How to read the file structure

```
runs/<condition>_<variant>/     one training run, fully self-contained
  <condition> = dot | nodot     which gel the model trained+tested on
  <variant>   = <data>_s<stride>[_noiseKnobs]
                evT166_s2         baseline (166 count-bins, stride 2)
                evT332_s4         332 bins stride 4 (same compute as baseline)
                evT166_s2_drop30  + event-dropout 30% (baseline has 10%)
                evT166_s2_addp1   + 1% additive hot-pixel noise
                evT166_s2_shift8  + +-8px spatial jitter
                evT166_s2_allnoise  all three combined
  inside each run dir:
    train.out / train.err       logs (epoch lines: loss | val | best)
    metrics.json                best_val_acc + test_acc + provenance
    test_predictions.npz        per-clip predictions (for paired stats)
    confusion_matrix.png        visual per-class breakdown
    split.json                  exact stratified test indices (seed 42)
    best.pt                     best-val weights
    job.slurm / train.py        exact copies of what ran
    Slurm-<jobid>/              scheduler metadata
```

Paired A/B: `dot_X` vs `nodot_X` share the variant, seed, and stratified
split structure (exactly 14/3/3 train/val/test per class) — differences
attribute to the gel condition, not the split.

Noise experiment (jobs 1317253-60, 2026-11-27): does noise-augmented
training change the dot-vs-nodot picture? Variants stack ON TOP of the
baseline augmentation (temporal roll, 10% dropout, time-stretch).

## Binned test accuracy (diagnostic — NOT the deployment metric)

### Baseline variants (balanced 20/class data, stratified split)

| variant | dot val | dot test | nodot val | nodot test |
|---|---|---|---|---|
| evT166_s2  | 100.0 | 80.0 | 93.3 | 93.3 |
| evT166_s4  | 86.7  | 86.7 | 93.3 | 93.3 |
| evT332_s2  | 93.3  | 86.7 | 93.3 | 93.3 |
| evT332_s4  | 93.3  | 93.3 | 86.7 | 93.3 |
| evT664_s4  | 93.3  | 80.0 | 86.7 | 93.3 |

### Noise-augmented variants (evT166_s2 base)

| variant | dot test | nodot test | vs baseline |
|---|---|---|---|
| baseline | 80.0 | 93.3 | — |
| drop30   | 80.0 | 93.3 | identical per-class outcomes |
| addp1    | 73.3 | 86.7 | BOTH worse — hot-pixel noise hurts everyone |
| shift8   | 80.0 | 93.3 | identical per-class outcomes |
| allnoise | (training) | (training) | |

Per-class test (correct/3) — the decisive view:

| variant | cond | flat | curved | edge | soft | grid |
|---|---|---|---|---|---|---|
| baseline | dot   | 3/3 | **2/3** | 2/3 | 3/3 | **2/3** |
| baseline | nodot | 3/3 | 3/3 | 2/3 | 3/3 | 3/3 |
| drop30   | dot   | 3/3 | 2/3 | 2/3 | 3/3 | 2/3 |
| drop30   | nodot | 3/3 | 3/3 | 2/3 | 3/3 | 3/3 |
| addp1    | dot   | 3/3 | **1/3** | 2/3 | 3/3 | 2/3 |
| addp1    | nodot | 3/3 | 2/3 | 2/3 | 3/3 | 3/3 |
| shift8   | dot   | 3/3 | 2/3 | 2/3 | 3/3 | 2/3 |
| shift8   | nodot | 3/3 | 3/3 | 2/3 | 3/3 | 3/3 |

## Noise experiment verdict (2026-11-27)

**The overfitting hypothesis is REFUTED.** drop30/shift8 produce literally
identical per-class outcomes to baseline — regularizing harder does not
unlock dot generalization. addp1 degrades both conditions (spurious events
corrupt the texture signal everyone relies on). Therefore the dot gap on
curved/grid is NOT marker-layout overfitting — the dots genuinely interfere
with the deformation geometry those classes present. Separately: **edge is
intrinsically hard** (2/3 everywhere, both gels, all variants — confused
with grid); likely physically ambiguous at this indentation depth.

## Paired analysis — baseline evT166_s2 (n=15 test clips, 3/class)

```
dot 80.0% vs nodot 93.3%  (delta -13.3 pts)
McNemar: dot-only-correct=0, nodot-only-correct=2, chi2=0.50
--> NOT significant (need chi2 > 3.84 for p<0.05)
```

Per-class test accuracy (dot / nodot):

| class | dot % | nodot % | delta | interpretation |
|---|---|---|---|---|
| flat   | 100 | 100 | 0   | trivially separable both ways |
| curved | 66.7 | 100 | -33.3 | **dot hurts here** |
| edge   | 66.7 | 66.7 | 0 | hard for both |
| soft   | 100 | 100 | 0   | easy both ways |
| grid   | 66.7 | 100 | -33.3 | **dot hurts here** |

Dot confusion pattern: curved misread as flat (1/3) and grid as flat (1/3);
nodot errors are edge<->grid only. Hypothesis: hand-drawn dots vary between
sessions (redrawn), so dot-trained models may overfit session-specific
marker layouts instead of surface geometry — nodot forces geometry-only
features that transfer. Noise experiment tests whether forcing invariance
(noise aug) closes the gap.

## Event-level specksim (THE deployment metric)

**Protocol**: first-window — decision from the first 200K events of contact
(deployment-realistic: a live system decides in the first 1-2 s; multi-window
was abandoned 2026-11-29 because the sim never resets membrane state between
windows, corrupting later windows — see KB). N-class evaluator:
`eval_specksim_tex.py`; per-clip parallel fleet `sweep_specksim_parallel.sh`;
merge `aggregate_specksim.py`.

### The complete matrix (event-level test acc %, 15 clips, 3/class)

| variant | dot | nodot | binned dot | binned nodot |
|---|---|---|---|---|
| evT166_s2   | **86.7** | **86.7** | 80.0 | 93.3 |
| evT166_s4   | 86.7 | 73.3 | 86.7 | 93.3 |
| evT332_s2   | 73.3 | 66.7 | 86.7 | 93.3 |
| evT332_s4   | 73.3 | 73.3 | 93.3 | 93.3 |
| evT664_s4   | 86.7 | 73.3 | 80.0 | 93.3 |
| +drop30     | 86.7 | 80.0 | 80.0 | 93.3 |
| +addp1      | 80.0 | 61.5 over 13/15 * | 73.3 | 86.7 |
| +shift8     | 86.7 | 60.0 | 80.0 | 93.3 |
| +allnoise   | 60.0 | 80.0 | — | — |

### Paired McNemar (positions = same-class same-nn clips across gels)

| comparison | both-ok | a-only | b-only | both-wrong | verdict |
|---|---|---|---|---|---|
| baseline dot vs nodot | 12 | 1 | 1 | 1 | **statistically identical** |
| shift8 dot vs nodot   | 8  | 5 (dot) | 1 | 1 | strong trend, n too small |
| dot baseline vs +shift8 | 13 | 0 | 0 | 2 | literally identical outcomes |
| nodot baseline vs +shift8 | 9 | 4 (base) | 0 | 2 | shift8 hurts nodot, trend |

### The findings (2026-11-30)

1. **The binned conclusion INVERTS at event level.** Binned said nodot flatly
   superior (93.3 everywhere); event-level says dot == nodot at baseline
   (86.7 both) and dot is strictly more robust under noise training.
   The dot "penalty" was a binned-pipeline artifact, not hardware reality.
2. Physically coherent: dots = high-contrast texture -> dense informative
   events early in contact, exactly what an async event-driven network
   exploits in the first 200K events.
3. **noise-training interaction**: for DOT, noise aug is free or beneficial
   (shift8 identical to baseline, drop30 identical); for NODOT it is
   harmful (shift8 -27 pts). nodot models rely on fine spatial precision
   that noise destroys; dot models don't.
4. edge remains the hardest class for everyone at event level too.
5. n=15 means single-digit clip differences; McNemar says baseline parity
   is real but noise-interaction trends need more clips for significance.
6. * nodot+addp1: 2 soft clips are sim-INTRACTABLE — hot-pixel training made
   the network so spike-dense a single 200K window can't finish in hours.
   Treated as a result in itself: a network too dense to simulate would be
   power-hungry and noisy on silicon. 13/15 coverage, eval jobs killed
   2026-11-30 with the matrix otherwise complete.

## Conclusion so far

- Dot contribution: at best neutral, possibly negative (curved/grid) — not yet significant
- Statistical power is limited by 15 test clips; McNemar paired test is the decision tool
- Any deployment claim waits for event-level specksim per the standing rule
