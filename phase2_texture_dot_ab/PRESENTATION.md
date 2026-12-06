# Work-in-progress presentation — neuromorphic tactile sensing
~12 slides covering both project phases. Slide content + speaker notes.

---

## Slide 1 — Title

**Neuromorphic tactile sensing on the Speck2f:
from proving the pipeline to feeling textures and press dynamics**

Progress update — SynSense × ZHAW collaboration

*Note: framing sentence — "This project asks whether a neuromorphic chip
can be a sense of touch. Phase one proved the pipeline end-to-end on a
simple problem; phase two scaled it to real texture recognition — and
it now runs on the physical chip."*

---

## Slide 2 — The system

**Hardware**
- GelSight-style optical tactile sensor: a DVS event camera watches a
  gel surface deform (two gel variants: with/without fiducial marker dots)
- SynSense Speck2f: 9-core neuromorphic processor — all inference on-chip

**Why event-based?** The camera reports only change — sparse, fast,
low-power. Tactile transients (contact, shear, release) are exactly
what event sensors are built for.

*Note: sensor photo or event-frame render here.*

---

## Slide 3 — The two-phase arc

**Phase 1 — prove it**: binary curvature (flat vs curved). The question
wasn't the problem itself — it was whether the *entire pipeline* works:
train a spiking CNN, fit it on 9 cores, deploy, evaluate honestly.

**Phase 2 — scale it**: real texture recognition (5 surfaces), temporal
press-cycle dynamics, marker-dot A/B study, noise robustness, physical
silicon validation.

---

## Slide 4 — Phase 1: the chip constraint as design driver

- Kernel memory is the hard wall: the first architectures — the ones that
  "looked nice on paper" — **could not fit the chip at all**
- Solution: architecture sized by the chip's own memory solver → the
  9-core "MAX-taper" spiking CNN (182K params, one conv layer per core)
- Trained with surrogate gradients (sinabs), int8 discretization,
  count-binning (fixed-event-count frames → uniform input regardless
  of event rate)

*Note: this is a methods slide but it's really a mindset slide — in
neuromorphic work the hardware constraints come first, not last.*

---

## Slide 5 — Phase 1: the key scientific finding

**The network is a sequence classifier, not a frame classifier.**
Class information lives in the contact *dynamics* — the temporal
evolution of the press — not in any instantaneous snapshot.

Evidence: mean-rate and single-frame readouts plateau; integrating
decisions over windows of the event stream performs best. A learned
temporal readout (SSM hybrid) was built to exploit this — and the simple
windowed vote matched it: the front-end CNN had already internalized
the temporal structure.

**And the evaluation doctrine was born here**: offline "binned" accuracy
is a diagnostic only. Deployment truth = event-level accuracy in chip
emulation — several models that looked good on paper failed this test
completely.

---

## Slide 6 — Phase 1 outcome + Phase 2 setup

**Phase 1 champion**: count-binned evT166 model — 70–77% event-level
on held-out clips, deployed and demonstrated live on the devkit.
Pipeline proven end-to-end.

**Phase 2 scales the difficulty**:
- 5 surface textures (flat / curved / edge / soft / grid) instead of 2 classes
- 2 gel conditions (dotted vs markerless) — the marker A/B question
- press-cycle phase labels in every clip (approach / touch / retreat)
- 211 balanced clips: exactly 20 per class per condition

*Note: the marker question is practical, not academic — GelSight systems
universally use printed dots, but nobody had checked what they cost or
buy a neural network.*

---

## Slide 7 — Phase 2 result: texture recognition works on-chip

**86.7% event-level accuracy, 5 classes** (chance = 20%), full chip
emulation, held-out test clips.

The surprise: **dotted and markerless gels tie exactly at baseline** —
the apparent markerless advantage in offline analysis was a pipeline
artifact. On chip dynamics, dots cost nothing.

Under noise they diverge: spatial jitter training leaves the dotted model
at 86.7% while the markerless model collapses to 60%. The dots provide
crisp high-contrast shear features that are inherently robust; the
markerless network depends on fragile spatial precision.

---

## Slide 8 — Phase 2 result: the network reads temporal direction

Phase recognition, streaming: **82.2%** best model.

The hard question: approach and retreat are physically similar — both
motion without full contact — differing only in temporal direction.
**Cross-confusion ≈ 0%.** The stateful network genuinely reads expansion
vs contraction optic flow, not just instantaneous density.

Honest complications: retreat is intrinsically fuzzy (peel-off is gradual,
unlike touchdown), and continuous streaming exposes state accumulation
in non-leaky neurons — the active engineering frontier.

---

## Slide 9 — Phase 2 result: physical silicon validation

**5/5 held-out surfaces correct on the real Speck2f.**

What hardware taught us that simulation didn't:
- Events injected too fast **die in the input path** — paced delivery
  matters (60 vs 1300 output spikes on identical input)
- Continuous operation noise floor (~500 spikes/0.3 s) — naive output
  thresholds useless; real deployment needs a state-machine decoder
  (idle → motion → contact → retreat — implemented and working)
- Demo-room lighting shifts event rates to ~55% of training rates —
  models still work: noise robustness paying off in practice

---

## Slide 10 — Negative results (the honest slide)

- **The all-in-one model fails at surfaces**: one network trained for
  both tasks learns phases fine but surfaces collapse — easy task starves
  the hard one (multi-task interference): 47-60% vs 87% specialist
- **Retreat is physically ambiguous**: gradual peel-off means the label
  itself is fuzzy near the boundary
- Phase-1 dead ends count too: augmentation families that hurt,
  time-binned models that can't transfer to hardware at all
- n=15 test clips/condition — directionally solid, statistically modest;
  claims calibrated accordingly

---

## Slide 11 — Engineering rigor (worth one slide)

- Three silent training-pipeline bugs found and fixed (non-stratified
  splits, eval-time sample dropping, batch-shape traps) — all pre-fix
  results purged; every number reported descends from verified pipelines
- Balanced data, identical stratified splits across conditions → paired
  statistical comparisons (McNemar), not just leaderboard numbers
- Every run self-contained: exact code, config, split, and predictions
  archived with the weights
- Measured my own labeling noise (keypress reaction time +1.4 s at
  contact) and corrected the evaluation for it

---

## Slide 12 — Next steps + summary

**Now**: testing the 6-class deployment design (surface classes + "idle"
output — one clean network for the whole job); demo video this week.
**Next**: phase 3 — force/pressure estimation.

**Summary in one line**: a neuromorphic chip can feel — binary curvature
in phase 1, then five textures at 87% with press-cycle awareness, all
computation on-chip, validated on real silicon — and the marker dots
everyone uses turn out to be free.

