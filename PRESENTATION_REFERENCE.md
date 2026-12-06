# Neuromorphic Tactile Sensing on Speck2f — Full Reference for Presentation Editing

*Everything below is verified against training records, evaluation artifacts, and silicon measurements. Where a number is chip-emulation vs physical-silicon, it is explicitly labeled — keep that distinction sharp in the slides.*

---

## 1. The Hardware System

**Sensor**: Optical tactile sensor (GelSight-principle) — a deformable gel membrane whose surface deformation is imaged by an event camera (DVS). Instead of frames, the sensor emits sparse asynchronous events: pixel, timestamp, polarity (ON/OFF). Two gel variants were tested in a controlled A/B design:

- **Dot gel** — embedded high-contrast fiducial marker dots (the standard GelSight practice)
- **Nodot gel** — markerless; the sensor sees only the gel's own surface deformation

**Processor**: SynSense Speck2f devkit — a 9-core neuromorphic processor. Spiking CNN inference runs entirely on-chip; the host computer only reads out spikes and displays verdicts. The chip's cores have hard SRAM constraints that dictate maximum layer sizes — the network architecture is literally designed by the chip's memory geometry.

**Why events for touch**: contact, shear, and release are inherently transient phenomena. Event sensing reports only change — sparse, low-latency, high-temporal-resolution — a natural match for both the physics of touch and the neuromorphic processor.

---

## 2. The Model Architecture (shared by both phases)

**9-core MAX-taper spiking CNN — 182,290 parameters.**

- Layer channel counts `(16, 64, 32, 32, 32, 64, 64, 64)` — found by greedy channel-growth sweep using the real chip mapper (`ChipFactory.map_layers_to_cores`), i.e. the largest network that fits the 9 cores' SRAM. The memory wall is real: standard CNN topologies from papers do not fit.
- **Neuron model**: IAF (integrate-and-fire), stateful — membrane potentials persist across input, giving temporal context "for free" with no recurrent weights.
- **Input encoding**: events are count-binned into temporal frames (166 bins per clip in the champion configuration, forward stride 2 → 83 effective steps) — the "evT166" family.
- **Training**: backpropagation-through-time with surrogate gradients; weights discretized to int8 for deployment (`discretize=True`).
- **Readout**: spike-count per class over the evaluation window; host-side argmax.

**Key architecture finding (phase 1)**: the discriminative signal lives in the temporal evolution of contact, not static snapshots. Simple windowed voting matched or beat a learned SNN+SSM temporal hybrid — the network internalizes the dynamics itself. This is why the architecture is a *sequence* classifier, not a frame classifier.

---

## 3. Phase 1 — Foundation: Prove the Pipeline End-to-End

**Task**: binary curvature classification — flat vs curved surface — from contact event streams.

**What was established**:

| Result | Value | Context |
|---|---|---|
| Champion model | `evT166_s2_ft` | count-binned, stride 2, fine-tuned |
| Devkit (chip-emulation) event accuracy | **76.67% val / 70.00% test** | evaluated *through the chip-emulation pipeline*, not offline torch metrics |
| Evaluation doctrine | chip-emulation event accuracy replaces offline metrics | offline accuracy proved misleading — what matters is what the chip computes |

**Engineering outcomes beyond the number**:
- The full train→deploy pipeline: training in torch, deployment through sinabs/DynapcnnNetwork, chip-emulation validation harness
- Live demo architecture that survives the WSL display environment: samnagui native Qt binary for DVS+power plots + text-only tkinter prediction window + background drain thread (matplotlib/JIT visualizers die silently in this environment)
- Live binary classification demonstrated on the physical devkit (approach-and-press curvature verdicts in real time)

**Honest caveat for slides**: phase-1 live accuracy was ~55–65% in uncontrolled conditions — the sim→silicon gap existed there too and was carried as a known workstream into phase 2.

---

## 4. Phase 2 — Scaling: Textures, Dynamics, Silicon

### 4.1 Data — the controlled A/B design

- **211 press-cycle clips**: 110 dot + 101 nodot, balanced 20/class
- **5 surface classes**: flat, curved, edge, soft, grid
- Every clip annotated with press-cycle phases: **approach / touch / retreat** (spacebar-driven collection protocol, `record_touch.py`; precise 10.00 s contact windows; on-chip DVS filter enabled, matching deployment)
- **Paired stratified splits** (14/3/3 train/val/test per class, seed 42) — dot and nodot models see identical split structure, so differences attribute to the gel, not the split. Paired McNemar testing throughout
- Pipeline hygiene: three silent bugs (unstratified splits, sample drops, batch traps) were found and purged; all prior runs discarded. Every run directory is self-contained: weights, exact code, splits, predictions, logs, scheduler metadata

### 4.2 Track 1 — Texture classification

**Result (chip emulation): 86.7% event-level accuracy — for BOTH gel conditions — vs 20% chance.**

The dot-vs-nodot inversion story:
- Binned/diagnostic metrics favored nodot (93.3 vs 80.0 test)
- Deployment-level event accuracy: **equal** (86.7% both)
- **Noise robustness is where they separate**: dot is noise-robust (shift8/drop30 identical to baseline), nodot is noise-fragile. The fiducial markers everyone uses for tracking turn out to be free robustness regularization
- Overfitting hypothesis for the dot gap was tested and **refuted**: harder regularization (drop30, shift8) produces literally identical outcomes; additive hot-pixel noise hurts both gels
- **edge is intrinsically hard** (2/3 everywhere, both gels, all variants — confused with grid; physically ambiguous at this indentation depth)

### 4.3 Track 2 — Press-cycle phase detection

**Model**: `PhaseNet` — same 9-core backbone, 3-way readout with per-timestep logits (every count-bin classified independently; stateful IAF membranes supply temporal context).

**Results (binned, per-timestep accuracy)**:

| | dot | nodot |
|---|---|---|
| base (all surfaces) | **82.2%** | 69.8% |
| LOSO mean (leave-one-surface-out) | **74.5%** | 68.5% |

- dot wins base (+12.4) and LOSO (+6.0); the entire gap is in touch/retreat — approach is equal across gels
- **Direction separation is near-perfect**: approach↔retreat cross-confusion ≈ 0 in both binned and streaming evaluations. The networks read temporal motion direction — expansion flow vs contraction flow — not density cues
- retreat is the hardest phase everywhere: gradual peel-off physics blurs the transition, plus keypress annotation bias (+1.4 s label latency was quantified and corrected)

**Streaming deployment-level evaluation** (continuous per-bin decode in chip emulation): best 70.2% (dot base). Diagnosis of the gap: non-leaky IAF membrane accumulation over continuous streams + within-bin temporal spreading — a *state management* problem, **not** a direction-computation problem. Direction confusion stays at zero even in streaming.

### 4.4 Track 3 — Unified single-model — honest negative result

A single 7-class network (approach/retreat + 5 touch-surfaces):
- Phase detection works; surface discrimination collapses to near-chance per-bin (multi-task interference: phase gradients dominate the softmax)
- **Revised by integration analysis**: integrating softmax evidence over the touch phase, surface accuracy recovers to 47% (dot) / 60% (nodot) — suppressed, not absent — but still 20–40 points below the specialized champion
- Inverted cue usage: nodot *beats* dot at unified surface discrimination (opposite of track 1); edge easiest here, hardest in track 1
- **Decision**: deployment architecture = phase gate + specialized surface model. This is a validated architectural finding, not a failure

### 4.5 Physical silicon validation — the demo-day results

**Surface classification on physical Speck2f: all 5 held-out surfaces classified correctly** (flat, curved, edge, soft, grid — the held-out test clips, decisive margins: flat 1277v806, curved 1401v937, edge 1005v473, soft 1289v695, grid 1274v792) — with one uniform host-side readout calibration vector `[1, 0.8, 1.2, 1, 1.3]` (standard analog-readout practice).

**Critical hardware finding — paced injection**: events injected into the chip too fast die in the input path. The same clip produces ~60 output spikes with fast injection vs ~1300 with paced delivery. What initially looked like a silicon ceiling (sparse output, dead classes) was substantially an *injection artifact*. Soft — hopeless under fast injection — classifies decisively with faithful delivery.

**Live phase detection on silicon**: the full contact-state machine runs in real time on the physical chip — `idle → APPROACH → TOUCH → RETREAT → idle` tracking a live press cycle:
- The classifier evidence is ratio-structured: contact = touch-dominant output 2–5×; withdrawal = approach-dominant 5–10× (measured on a 1.8M-spike live ground-truth capture)
- **Retreat readout is dead on silicon even for pure retreat input** (41 vs 352 approach spikes in isolated injection) — intrinsic, measured, not fixable by decoding thresholds
- The working system uses **constraint decoding**: a finite-state automaton over the noisy classifier evidence — once contact is confirmed, approach is logically impossible, so withdrawal bursts are correctly interpreted as retreat. Standard practice in speech/gesture recognition, applied here to neuromorphic readout
- DVS-rate-driven episode detection handles the continuous noise floor (~500 output spikes per 0.3 s at idle)

**Environment shift quantified**: press-cycle clips re-recorded in the demo room show transient phases (approach/retreat) inside the training distribution; sustained-touch micro-dynamics run at ~55–70% of training rates (lighting-dependent). Transient classification is environment-robust; sustained-contact regimes are not.

**Remaining honest frontier (measured, not speculative)**:
- Live continuous surface classification: in continuous input streams, motion/onset/macro-deformation events excite the flat/curved shape pathways ~100× more than texture pathways — texture evidence exists in curated contact windows (hence replay success) but is swamped in continuous operation. Fix direction: event-selective decoding or training on continuous streams
- Classifier-level retreat-direction discrimination in continuous silicon operation

---

## 5. The Numbers Table (quick copy source)

| Claim | Value | Emulation or silicon? |
|---|---|---|
| Parameters | 182,290 | — |
| Cores | 9 (all inference on-chip) | — |
| Phase-1 champion accuracy | 76.67 val / 70.00 test | chip emulation |
| Texture event accuracy | 86.7% (both gels) vs 20% chance | chip emulation |
| Phase detection | dot 82.2 / nodot 69.8 binned; LOSO 74.5/68.5 | chip emulation |
| Streaming phase | 70.2% best | chip emulation |
| Approach↔retreat confusion | ≈0% | chip emulation AND streaming |
| Surfaces on physical chip | 5/5 correct, decisive margins | **silicon** |
| Unified joint model | 47–60% (suppressed not absent) | chip emulation |
| Noise robustness | dot robust / nodot fragile | chip emulation |
| Injection fidelity | 1300 vs 60 spikes (paced vs fast) | **silicon** |
| Live phase machine | full 4-state cycle in real time | **silicon** |
| Environment shift | transients in-distribution, touch ~55–70% | **silicon** |
| Dataset | 211 clips (110 dot / 101 nodot), 5 surfaces, paired splits | — |
| Test set size | n=15 per condition (paired McNemar) | — |

## 6. Narrative arc in one paragraph

We proved a spiking tactile pipeline end-to-end on binary curvature (phase 1), then scaled to 5-class texture and press-cycle dynamics with a rigorously controlled marker/markerless A/B design (phase 2). Chip emulation says the networks learn both tasks well — 86.7% texture, direction-perfect phase reading — and a controlled inversion shows fiducial dots are free noise-robustness, not a crutch. On physical silicon we verified all five surfaces and a live real-time contact-state machine; along the way we measured exactly where chip emulation and silicon diverge — injection fidelity, input composition in continuous operation, and context-dependent retreat — which is the honest frontier and the next workstream. A neuromorphic chip can feel; the engineering question is no longer whether, but how continuously.
