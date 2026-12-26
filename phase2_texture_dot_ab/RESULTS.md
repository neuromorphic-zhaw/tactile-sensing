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

## Planned track 4 — slide/shear-state detection

**Status (2026-12-26): first dataset collected and transferred; offline baseline training in progress — no validated result yet.**

Objective: classify the *contact state during sustained touch*, after the
approach transient has completed and before retreat begins:

| class | physical meaning |
|---|---|
| `hold_wiggle` | near-static contact with only small-amplitude wiggle / incidental micro-motion |
| `slide` | deliberate tangential drag of the gel over the surface, mimicking sliding touch |

Initial target is binary `hold_wiggle` vs `slide`. Directional slide
recognition (left/right/up/down or continuous direction) is a later
extension, not the first milestone.

This is distinct from track-2 phase recognition: approach and retreat are
not classes here and should be masked/excluded. It is also distinct from
track-1 surface identity: the surface may remain fixed while the contact
state changes. In deployment this would complement the phase gate —
first establish that the sensor is in contact, then estimate whether the
contact is stationary or sliding.

Required new data:

- sustained-contact whole-clip recordings labeled `hold_wiggle` or
  `slide` — the first dataset does not mix behaviors within one clip;
- **markerless (`nodot`) gel as the primary and initially only condition**
  — repeated dragging erases hand-drawn marker dots, making a
  dot-dependent slide detector impractical for deployment;
- approach/retreat transitions excluded: the operator establishes contact
  before pressing SPACE, then the 10 s labeled behavior begins;
- required drag direction plus surface, gel serial/batch, and operator
  logged per clip; drag speed is not a required label in the first dataset;
- balanced drag directions plus repeated sessions and natural speed
  variation, so the model cannot memorize one trajectory or hand motion.

Implemented collection protocol (`record_slide.py`):

- setup selects surface + whole-clip behavior; slide clips cannot start
  without a direction label;
- SPACE starts recording;
- a wall-clock watchdog hard-stops acquisition at 10 s independently of
  GUI timing; SPACE during recording is ignored;
- ESC aborts the active clip without saving;
- output: `data/dataset_slide/<condition>/<behavior>/`
  `<date>_<behavior>_<surface>_<direction>_<nn>.h5` with protocol metadata
  in H5 attrs and behavior/hard-stop marks in `phase_*` datasets.

A small dotted-gel control can still be recorded later if we want to
quantify how much shear information markers add, but the core deliverable
is markerless-gel slide detection.

First dataset status (2026-12-26):

- 200 valid whole-behavior clips collected on the flat surface:
  100 `hold_wiggle` + 100 `slide`, with 25 slide clips in each direction
  (`left/right/up/down`);
- raw H5 dataset transferred to HPC with all 200 SHA256 hashes verified at
  `data/phase2_texture_dot_ab/dataset_slide_raw/`;
- first baseline training job launched with the existing count-bin recipe:
  `job_slide.slurm`, job `1561647`, `evT166` + stride 2, classes
  `[hold_wiggle, slide]`. `--slice all` is correct here because the recorder
  already trims each file at the 10 s hard stop;
- a fixed-time-bin direction-stratified ablation was also launched as job
  `1561760` (`timeT166` + stride 2), preserving absolute event-rate
  differences while keeping the same 166-step input length;
- count-binning is only the first controlled baseline: it normalizes away
  absolute event-rate differences that may be physically relevant for
  sliding, so fixed-time-window rasters remain an important ablation;
- collection-order caveat: all 100 hold clips were recorded first, followed
  by direction-blocked slide clips (`left`, `right`, `up`, `down`). Offline
  train/test accuracy can therefore exploit session drift, lighting changes,
  or gel-state changes in addition to physical sliding. This dataset is a
  useful prototype, but a conclusive dataset should interleave hold and
  slide directions within each session; leave-one-direction-out evaluation
  is the minimum additional control.

Scientific question: does the markerless gel carry enough shear,
micro-slip, and surface-motion structure to distinguish sliding from
near-static contact? This is a harder sensing problem than marker-assisted
shear detection, but it is the practical deployment condition.

Evaluation doctrine: because sliding is inherently spatiotemporal,
offline count-binned accuracy is only a training diagnostic. The claim
must be evaluated as continuous streaming inference in Specksim and then
on physical Speck2f silicon with deterministic event replay.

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


## Track 5 — continuous fixed-event unified training (2026-12-13)

Motivation: live deployment is a continuous stream (approach -> touch ->
retreat), but curated-phase training never shows the network what non-contact
looks like. New dataset family `continuous/evN{2000,4000}/{dot,nodot}`:
each clip kept as ONE continuous episode, cut into bins of exactly N events
(variable bins per clip: 99-495 at evN2000/dot), boundary-straddling bins
masked, unified 7-class target (approach / retreat / 5 touch-surfaces),
state carried across the whole episode. 100 clips, same balanced 20/class
protocol.

Controlled loss comparison (identical data/split, seed 42) — the question:
does the natural touch-dominated event stream overtrain surface firing?

| final test (dot/evN2000) | flat (naive mean CE) | phase-balanced | weighted (0;.25;.5;.25) |
|---|---|---|---|
| surface-within-touch | 53.8% | 50.8% | 48.9% |
| contact detection | 94.3% | 90.8% | 81.5% |
| **false surface during non-contact** | **27.3%** | 11.8% | **9.3%** |
| approach accuracy | 66.6% | **93.6%** | 91.6% |
| retreat accuracy | 60.9% | 78.8% | **88.0%** |
| curved (hardest class) | **29.8%** | 6.3% | 17.0% |
| selection score | 64.9% | **69.4%** | 67.7% |

Bin-size comparison (dot, balanced loss): evN4000 vs evN2000 final test —
selection 68.0 vs 69.4, falseSurf **7.4 vs 11.8**, approach 96.8 vs 93.6,
retreat **85.6 vs 78.8**, curved **28.1 vs 6.3**, but contact detection
78.5 vs 90.8. Coarser bins cost nothing in surface accuracy, improve
false-firing/phase behavior at half the compute — bin-size sensitivity
points AWAY from smaller N, not toward it.

Findings so far:
1. **The allocation hypothesis is confirmed.** Naive flat loss buys +3%
   surface accuracy at the cost of 2.3x false surface firing and much worse
   approach/retreat recognition. Loss normalization per phase+clip is not
   optional for continuous training.
2. **Training instability is universal across variants**: all runs reach
   peak behavior around ep19-40, then regress/collapse toward surface
   suppression. Flat additionally diverges in raw loss even at halved LR.
   Best checkpoints are captured at the peaks; root cause open (long-episode
   BPTT / non-leaky state accumulation / single-softmax multi-task
   interference are the candidates).
3. Retreat errors in continuous models go to surface classes
   (membrane carry-over), never to approach — same failure shape as the
   silicon "dead retreat readout".
4. curved is the hardest surface class and gets squeezed further by loss
   normalization (6.3% balanced vs 29.8% flat) — tension between false-fire
   suppression and minority-class surface learning.
5. Weighted-t50 is the best deployment compromise: lowest false firing,
   best retreat protection (88%), mid surface accuracy. Strict balanced
   squeezes curved hardest.
6. nodot replication + evN4000 loss-variant matrix in progress at time of
   writing.


### Replication matrix complete (2026-12-14 morning)

False surface firing during non-contact across all finished conditions:

| falseSurf | flat | balanced | weighted-t50 |
|---|---|---|---|
| dot/evN2000 | 27.3% | 11.8% | 9.3% |
| dot/evN4000 | 37.1% | 7.4% | 22.0% |
| nodot/evN2000 | 55.6% | 11.6% | 17.1% |

- Allocation hypothesis replicated in every condition; nodot/flat is the
  extreme pathology: 55.6% false firing AND retreat accuracy literally 0.0%.
- dot beats nodot on continuous surface learning everywhere (sel ~68-69 vs ~64)
  — consistent with dense early-contact events on the dot gel.
- Known caveat: checkpoint selection rewards surfTouch heavily, so some "best"
  checkpoints are high-surface/high-falsefire tradeoffs; comparisons should
  read falseSurf alongside selection score.

## Demo-model loss rebalancing (2026-12-13/14)

Motivation: silicon live demo — retreat readout dead, flat/curved over-fire.
Same-deployment-architecture retraining with class-weighted CE only:

| phase model | approach | touch | retreat |
|---|---|---|---|
| ph_dot_base | 90.9% | 83.8% | 64.2% |
| ph_dot_rw2 (retreat x2) | 91.1% | 73.0% | **84.4%** |

retreat->touch absorption halved (170->74 bins); pendulum cost is touch->retreat
confusion up (95->205) — acceptable for silicon since dead retreat was the
hard failure, but dose-response rw3 pending.

| surface model (per-clip, n=15) | test acc | notes |
|---|---|---|
| dot_evT166_s2 champion | 80.0% | grid->flat absorption |
| dot_evT166_s2_cw15 (c/e/g x1.5) | 86.7% | grid fixed 3/3; curved/edge unchanged |
| dot_evT166_s2_cw2 (c/e/g x2) | **93.3%** | curved fixed 3/3; only edge->curved remains (physically sensible) |

| phase dose-response | approach | touch | retreat | verdict |
|---|---|---|---|---|
| ph_dot_base | 90.9% | 83.8% | 64.2% | retreat dead on silicon |
| ph_dot_rw2 (x2) | 91.1% | 73.0% | **84.4%** | **optimum** |
| ph_dot_rw3 (x3) | 98.6%* | 34.9% | 78.9% | overcorrects: touch destroyed (*app inflated by overprediction) |

Texture weighting improves monotonically (80 -> 86.7 -> 93.3) with no
collateral absorption; phase weighting has a clear interior optimum at x2.
tex_cw2_candidate.pt staged in demo_kit alongside rw2.

Note: n=3 clips/class means single-clip resolution; direction positive but
needs chip-level replay eval. tex_cw2 (x2) + ph_rw3 (x3) queued behind
cluster image-update maintenance (both GPU nodes draining 2026-12-14).

## Conclusion so far

- Dot contribution: at best neutral, possibly negative (curved/grid) — not yet significant
- Statistical power is limited by 15 test clips; McNemar paired test is the decision tool
- Any deployment claim waits for event-level specksim per the standing rule
