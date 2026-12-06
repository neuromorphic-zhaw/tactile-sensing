# Per-Slide Information — Neuromorphic Tactile Sensing on Speck2f (final deck)

*For each slide: what it means, what to say, and how to defend it. Cross-reference PRESENTATION_REFERENCE.md for deep technical background.*

---

## Slide 1 — Title

**What it is**: Collaboration framing + the two-act arc in one line: proving the pipeline (phase 1) → textures and press dynamics on silicon (phase 2).

**Say**: "This is the story of taking spiking tactile sensing from a proof-of-concept pipeline all the way to physical neuromorphic hardware — including the honest measurements of where simulation and silicon diverge."

---

## Slide 2 — Hardware & Sensing Architecture

**What it means**: The sensor is GelSight-principle — a gel membrane deforms on contact, a DVS event camera watches the deformation. No frames: events only, microsecond timestamps, ON/OFF polarity. Two gel variants (dotted/markerless) enable the controlled A/B. Speck2f: 9 spiking cores, all inference on-chip.

**Defense**:
- *Why events?* Touch is transient — contact, shear, release. Events report exactly that, nothing else.
- *Why neuromorphic?* Sparse events in → sparse spikes through the network; power scales with activity.

---

## Slide 3 — Research Roadmap

**What it means**: Phase 1 deliberately de-risked everything with the simplest task (binary curvature) and established the evaluation doctrine. Phase 2 scaled: 5 textures, press-cycle dynamics, marker A/B, silicon.

**Say**: "The discipline was the point of phase 1 — every number you'll see later exists because the evaluation harness was proven trustworthy first."

---

## Slide 4 — Phase 1 Architecture Design

**What it means**: Standard CNNs don't fit the cores' SRAM. The MAX-taper (182,290 params) was found by greedy sweep using the real chip mapper — the architecture is designed BY the chip's memory geometry. Count-binned input, surrogate-gradient training, int8 deployment.

**Defense**:
- *Memory wall numbers*: per-core SRAM caps weights+state; paper architectures exceed it naively.
- *Surrogate gradients*: backward-pass-only approximation; forward pass is truly spiking. Standard method (sinabs/snnTorch).

---

## Slide 5 — Phase 1 Key Finding

**What it means**: The discriminative signal is temporal — how contact evolves, not snapshots. Evidence: windowed integration beats single-frame; simple voting matches a learned SSM hybrid (the stateful non-leaky neurons internalize dynamics themselves). Plus the doctrine: chip-emulation accuracy replaces offline metrics.

**Why it matters**: this slide is the scientific soul of phase 1 — it justified the architecture used everywhere afterward.

**Defense**: *Why no recurrent network needed?* Non-leaky IAF membranes persist indefinitely — temporal context is free.

---

## Slide 6 — Transition to Phase 2

**Numbers check**: 70–77% = phase-1 champion range (76.67 val / 70.00 test) ✓. 5 classes ✓. "200 Clips — Balanced" — defensible: the balanced paired core is 100 clips/gel (20/class × 5); 211 total were recorded (110 dot + 101 nodot). If asked, say "200 in the balanced paired design, 211 recorded in total."

**What it means**: every clip carries phase annotations (approach/touch/retreat) — the infrastructure that enables track 2 and the future continuous-stream labeling.

---

## Slide 7 — Texture Classification

**What it means**: 13/15 held-out clips correct per gel — 86.7% through the full chip-emulation pipeline (int8, spiking dynamics, core mapping — NOT plain PyTorch). Both gels tie at 86.7%. 4× the 20% chance floor.

**The hidden story** (spoken if asked): offline torch metric said nodot 93.3 beats dot 80.0 — chip emulation says tie. The convenient metric reverses the conclusion. This inversion is why the doctrine exists.

**Marker robustness**: noise stress-tests separate the tie — dot shrugs off spatial jitter and 30% dropout literally unchanged; nodot degrades. Overfitting hypothesis tested and refuted.

**Defense**: *edge is intrinsically hard* — 2/3 everywhere, both gels, all variants — physically ambiguous at this indentation depth, not a model deficiency.

---

## Slide 8 — Press-Cycle Dynamics

**FIXED CORRECTLY**: "82.2% (dot gel, chip emulation)" — the mislabel is gone.

**What it means**: direction is read directly — expansion flow vs contraction flow, ~0% cross-confusion, not inferred from event density. Retreat is hardest (gradual peel-off physics + 1.4 s keypress latency, quantified and corrected).

**Defense — THE critical one**:
- *Does this work on silicon?* These are emulation numbers. On silicon, the live system tracks the full cycle — but the raw retreat readout is weak/dead there; the system uses constraint decoding (once contact is confirmed, approach is impossible, so withdrawal bursts read as retreat). State-management over long streams is honestly flagged on the slide itself.

---

## Slide 9 — Physical Hardware

**FIXED CORRECTLY**: "injected through real silicon" — the honest framing is in.

**What it means**: 5/5 held-out surfaces correct on the physical chip, decisive margins, one uniform readout calibration vector [1,0.8,1.2,1,1.3]. Real silicon computation — events in through samna, spikes out, host only counts.

**Two wording cautions** (be ready, slide itself is fine):
1. "Live press-cycle tracking: real-time on-chip decoding" — strictly: SNN inference is on-chip; the state-machine decode is host-side. If probed: "inference on-chip, decode host-side — standard readout architecture."
2. "Blasting events drops spikes per-neuron" — precise version: blasting drops EVENTS in the input path before they reach neurons, yielding 60 vs 1300 output spikes for identical input.

**Defense**: *How do you know it's really the chip?* Rate-dependent input path (impossible in software), noise floor, device physics, reproducible across fresh deploys — plus the pipeline produces quantified negative results.

---

## Slide 10 — Lessons & Limitations

**What it means**: four honest negative results, each carrying a design consequence:
1. Multi-task interference → two-model architecture justified
2. Retreat fuzziness → ground-truth limits, not just model limits
3. Time-binning dead end → count-binning is the transferable encoding
4. n=15/condition → pilot-scale but paired-rigorous

**Defense**: McNemar paired testing on identical splits — differences attribute to gel, never split luck.

---

## Slide 11 — Verification & Reproducibility

**What it means**: three silent bugs purged, all contaminated runs discarded and redone; identical split structure across gel conditions; self-contained run directories (code+config+split+predictions+weights).

**Say**: this is the slide you can skip verbally under time pressure — it radiates rigor on its own. But if credibility is questioned, every answer lives here.

---

## Slide 12 — Summary & Next Steps

**FIXED CORRECTLY**: emulation/silicon distinction is explicit.

**What it means**: the summary line order matters — emulation accuracy, silicon verification, live awareness, the marker-dot punchline. Then the honest roadmap: retry the unified phase+surface model toward a real live demo, with the two measured difficulties named on-slide.

**Defense**:
- *Why retry the unified model when it failed?* Because now the failure mechanism is understood (loud phase gradients starve quiet texture gradients in shared capacity) — attack routes: two-head readout, loss reweighting. The gate-6 idle-class experiment is already the first step: teaching the network what "nothing" looks like — minimal continuous-stream training.
- *The 100:1 swamp*: in live streams, motion/onset/macro-deformation events excite shape pathways generically. Training input was 100% curated contact — the network never saw distractors. Fix = continuous-stream training data, which the phase-annotation infrastructure is built to produce.

**If time is short**: read only the three summary bullets and stop.

---

## Accuracy verdict on the final deck

✓ Slide 8 mislabel fixed — 82.2% now correctly binned/dot/emulation
✓ Slide 9 honest framing — "injected" present, resilience overclaim gone
✓ Slide 12 emulation/silicon blur fixed
✓ Slide 13 removed — verify remaining images carry small caption credits if still used
⚠️ Slide 6 "200 clips" — defensible as the balanced paired core; know the 211 total if asked
⚠️ Two spoken-defense nuances on slide 9 (host-side decode; events-dropped phrasing) — above
