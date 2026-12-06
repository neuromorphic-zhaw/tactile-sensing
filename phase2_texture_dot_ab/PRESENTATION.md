# Work-in-progress presentation — tactile sensing on Speck2f
~10 slides, slide content + speaker notes. Transfer into your template.

---

## Slide 1 — Title

**Neuromorphic tactile sensing: texture recognition and press-cycle
dynamics on the Speck2f**

Progress update — SynSense × ZHAW collaboration

*Note: one sentence framing — "I'm teaching a neuromorphic chip to feel:
classify what it's touching and understand the phases of a press, with all
computation happening on the chip itself."*

---

## Slide 2 — The system

**Hardware**
- GelSight-style optical tactile sensor — a DVS event camera watches a
  gel surface deform (with and without marker dots — more on that later)
- SynSense Speck2f: 9-core neuromorphic processor, spiking CNN deployed
  entirely on-chip

**Why event-based?** The camera only reports change — sparse, fast,
low-power. Tactile transients (contact, shear, release) are exactly the
kind of signal event sensors are built for.

*Note: one image here — sensor photo or event-frame render if you have it.*

---

## Slide 3 — The questions

1. Can a spiking CNN on-chip classify **what** it's touching?
   (5 surface textures: flat / curved / edge / soft / grid)
2. Can it track **when** — the press cycle live: approach → touch → retreat?
3. Do the fiducial marker dots **help or hurt**? (they're standard in
   GelSight systems, but nobody checked what they cost a neural network)

---

## Slide 4 — Methods: data

- 211 press-cycle clips, hand-collected: 5 surfaces × 2 gel conditions
  (dotted vs markerless), balanced to exactly 20 clips/class/condition
- Spacebar-marked phases in every clip: approach / touch / retreat
  (I later measured my own reaction time in the labels: +1.4 s at contact,
  +0.9 s at release — this matters for evaluation honesty)
- **Count-binning**: events grouped by fixed count, not fixed time —
  every sample exactly 166 bins regardless of event rate

*Note: the key methodological point — count-binning removes the trivial
"more events = touching" cue, forcing the network to learn spatial-temporal
patterns rather than rate detection.*

---

## Slide 5 — Methods: the chip constraint as design driver

- Spiking CNN, 9 convolutional layers, one per DYNAP-CNN core
- Kernel memory is the hard wall — the architecture was sized by the
  chip's memory solver, not by what looked nice on paper
- Trained with surrogate gradients (sinabs), then discretized to int8
- Every model verified against the real memory solver before deployment

**The evaluation doctrine**: offline "binned" accuracy is a diagnostic
only. The deployment metric is event-level accuracy in full chip
emulation (specksim) — and ultimately, physical silicon.

---

## Slide 6 — Result 1: surface classification works on-chip

**86.7% event-level accuracy, 5 classes** (chance = 20%), evaluated in
full chip emulation on held-out test clips.

The surprise: dotted and markerless gels are **exactly tied** at baseline.
The binned analysis had suggested markerless was superior — that turned
out to be a pipeline artifact. *On the chip dynamics, dots cost nothing.*

**But under noise they diverge**: with spatial jitter during training,
the dotted model keeps 86.7% — the markerless model collapses to 60%.
Interpretation: the dots give crisp high-contrast features that are robust;
the markerless network depends on fragile spatial precision.

---

## Slide 7 — Result 2: the network reads temporal direction

Phase recognition (per-bin, streaming): **82.2%** best model.

The hard scientific question: approach and retreat are physically similar
(both motion, no/less contact) — they differ only in temporal direction.
**Cross-confusion between them: ~0%.** The stateful spiking network
exploits temporal structure — expansion vs contraction optic flow —
not just instantaneous frames.

Honest complications: retreat is intrinsically fuzzy (peel-off is gradual,
unlike touchdown), and continuous streaming exposes state accumulation
in non-leaky neurons — active engineering work, more in a moment.

---

## Slide 8 — Result 3: it runs on real silicon

**5/5 held-out surfaces correct on the physical Speck2f** — replay
injection of recorded clips, first end-to-end validation.

What the hardware taught us that simulation didn't:
- Events injected too fast **die in the input path** — paced delivery
  matters (60 vs 1300 output spikes on identical input!)
- Continuous non-leaky operation has a noise floor (~500 spikes/0.3 s) —
  naive output thresholds are useless; decode needs a state machine
- Demo-room lighting shifts event rates to ~55% of training rates —
  and the models still work (the noise-robustness result, in practice)

---

## Slide 9 — Negative results (the honest slide)

- **The all-in-one model fails at surfaces**: one network trained to do
  both phases and textures learns phases fine but surfaces collapse —
  the easy task starves the hard one of training signal
  (multi-task interference). 47-60% vs 87% for the specialist.
- **Retreat is physically ambiguous**: peel-off is gradual, so "retreat"
  is intrinsically fuzzy near the boundary — the model isn't wrong,
  the label is.
- n=15 test clips per condition — enough for direction, not for
  hair-splitting. Claims are calibrated accordingly.

---

## Slide 10 — Where this goes next

- **Now**: testing a simpler deployment design — the surface classifier
  with a 6th "idle" output class, one network doing both jobs cleanly
- **This week**: full demo video — live press cycles through the chip
- **Phase 3**: force/pressure estimation — the next sensing modality
- Longer term: leave-one-session-out validation, live closed-loop demos

**One-line summary**: a neuromorphic chip can already feel what it's
touching — 87% on five textures, all computation on-chip — and the
marker dots everyone uses turn out to be free.

