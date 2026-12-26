# INSTRUCTIONS FOR GEMINI — READ FIRST

You are building a scientific presentation (PowerPoint, ~12-14 slides) for a neuromorphic computing research project: event-based tactile sensing on the SynSense Speck2f spiking-neural-network chip. Audience: research supervisors and SynSense engineers — technically expert, allergic to marketing language.

## HARD DESIGN CONSTRAINTS
- Body text minimum 18pt, titles minimum 24-28pt. Fewer words per slide, never shrink text to fit.
- NO marketing tone. No adjectives like "revolutionary/cutting-edge/seamless". State measured facts and numbers only.
- Every quantitative claim must carry its evaluation level: SILICON (physical chip), EMULATION (specksim full chip emulation), or TORCH (offline count-binned). Never mix them in one number.
- Prefer plots, output examples, tables, and diagrams over bullet lists. Suggest where each figure goes: confusion matrices, training curves, spike-count output examples (e.g. the RETREAT [4762, 1189, 131] format = spikes per class channel), the results table, a photo placeholder for the physical setup (PHOTO NEEDED markers where I must insert real photos).
- Negative results are first-class content — include them explicitly; they are scientifically valuable.
- Layout: plain background, single accent color, generous whitespace. Less is more.

## SLIDE-BY-SLIDE CONTENT (use this structure)
The two source documents below contain everything: per-slide notes with talking points, and the full technical reference. Key numbers that MUST appear, all verified:
- Silicon validation: 5/5 surfaces correct via paced injection of recorded contact clips
- Texture 5-class: 86.7% EMULATION both gels (chance 20%); torch offline 80/93.3 (misleading, inverted ordering)
- Phase recognition: 82.2% torch binned, 70.2% streaming EMULATION, champion 76.7 val/70.0 test torch win-vote
- Architecture: 9-core MAX-taper conv SNN, 182,290 params, count-binning (evT166 = 166 equal-event-count bins/clip, s2 = forward stride 2), surrogate-gradient BPTT, int8, IAF neurons
- Injection pacing finding: 60 vs ~1300 output spikes same input — events die in input path when blasted
- Live phase demo on silicon: working, ratio decoding + forward-only grammar state machine; honest limitation = press-cycle tracker not general direction classifier
- Negative results: unified multi-task collapse (47/60%), live continuous texture classification fails (10-100x swamping), retreat channel dead on silicon (352/353/41)
- NEW continuous-stream results: naive loss 27-56% false firing + 0% retreat; phase-normalized loss fixes at no cost; retreat class-weight x2 recovers 64->84% offline; evN4000 = evN2000 at half compute
- Live-streaming failure mechanism: motion/onset/macro-deformation evidence swamps texture micro-structure; generic pathways (flat/curved) absorb everything; soft/grid/edge emit 0-1 spikes live; static contact = information starvation (DVS sees change only)
- Next steps: continuous-stream retraining (underway), balanced phase allocation, silicon streaming validation ladder

---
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


---

# Neuromorphic Tactile Sensing on Speck2f — Full Reference for Presentation Editing

*Everything below is verified against training records, evaluation artifacts, and silicon measurements. Where a number is chip-emulation vs physical-silicon, it is explicitly labeled — keep that distinction sharp in the slides.*

---

# PART A — TECHNICAL FOUNDATIONS (for understanding & Q&A defense)

## A1. Spiking Neural Networks — what they are and why

A conventional neural network (ANN) computes with continuous numbers: every neuron outputs a value every timestep, whether or not anything changed. A **spiking neural network (SNN)** computes with discrete events — **spikes**. A neuron is silent until its internal state crosses a threshold, emits exactly one spike, and resets. Information lives in *timing and count of spikes*, not in continuous activation values.

Why this matters:
- **Event-driven computation**: no input change → no spikes → no compute. Matches the DVS sensor philosophy exactly. Power scales with activity, not with clock cycles.
- **Temporal native**: neurons carry state over time, so temporal processing is intrinsic rather than bolted on.
- **Hardware efficiency**: spikes are binary — multiplication-heavy floating-point arithmetic is replaced by integer accumulation. This is why neuromorphic chips like Speck2f can run inference in milliwatts.

The cost: spikes are non-differentiable, which makes training hard (see A3).

## A2. The IAF neuron — the neuron model on Speck2f

**IAF = Integrate-And-Fire.** Each neuron:
1. **Integrates**: incoming spikes add to (or subtract from) a membrane potential — an integer accumulator, the neuron's "memory"
2. **Fires**: when the membrane crosses a threshold, the neuron emits a spike
3. **Resets**: after firing, the membrane resets (subtract-reset on Speck)

**Critical Speck fact: the neurons are NON-LEAKY.** A biological-ish neuron leaks — its membrane decays toward rest over time, forgetting old input. Speck's IAF neurons do not decay: membrane state persists indefinitely until a spike resets it. Consequences:
- **Free temporal context**: the network integrates evidence across arbitrarily long input without any recurrent weights — this is why windowed voting matched the SSM hybrid in phase 1
- **State drift hazard**: over long continuous streams, leftover membrane state from earlier input contaminates new decisions — one of the measured deployment difficulties
- **Nothing ever forgets** unless it spikes — silence doesn't reset context

## A3. Training: BPTT + surrogate gradients

**Why normal training fails:** backpropagation needs to know "if I nudge this weight slightly, does the error rise or fall?" For a spiking neuron the answer is useless — output is a step function: a tiny nudge changes nothing (gradient exactly 0), except precisely at threshold where the tiniest nudge flips everything (gradient infinite). Zero almost everywhere, infinite at a point: no learning signal reaches the weights. 182K parameters, all dead.

**BPTT — backpropagation through time:** because the network is stateful, time is part of the computation. Training unrolls the network across the input's time steps into one long computational graph — the same weights applied at every step — and backpropagates error backward through the whole unrolled sequence. This lets the network learn temporal credit assignment: which early events mattered for the final decision. Standard practice for sequence models, applied here to spikes.

**The surrogate gradient trick:** the cheat that makes it all work —
- **Forward pass: true spikes.** The network computes exactly what the chip will compute — hard step function, real discrete events. No approximation.
- **Backward pass: pretend the step is smooth.** When computing weight updates, substitute the derivative of a smooth curve (sigmoid/triangle-shaped) for the step function's unusable derivative. The gradient is technically "wrong" — it's the gradient of a different function — but it points in approximately the right direction, and that suffices.

Key fact for Q&A: **the surrogate exists only in training's backward pass.** The forward computation — everything the deployed chip executes — is true spiking in training and deployment alike. So there is no train/deploy mismatch from the surrogate itself. This is the standard method, used by sinabs/snnTorch/Norse — not a bespoke hack.

Analogy: adjusting a catapult in fog. You can't measure the exact trajectory function, but you know roughly how launch angle affects distance — that rough smooth knowledge tells you which direction to adjust. Wrong in detail, right in direction, converges anyway.

## A4. The Speck2f chip — hardware facts

- **9 convolutional spiking cores.** All inference runs on-chip; the host only injects events and counts output spikes.
- **Per-core SRAM limits** dictate maximum weights+state per layer. This is a hard wall: standard CNN topologies from papers do not fit. Our architecture was sized by running a greedy sweep with the real chip mapper (`ChipFactory.map_layers_to_cores`) — the MAX-taper (16,64,32,32,32,64,64,64 channels) = 182,290 params is the largest network that fits. Hardware-aware architecture design, not after-the-fact compression.
- **int8 weights.** No floating point exists on the chip. `discretize=True` at deployment quantizes the trained weights.
- **Direct DVS input**: the chip is designed to couple to an event camera — events stream into a dedicated input layer. In our system the PC mediates (sensor → host processing → injection), but the input path is event-native.
- **Input path has finite bandwidth** — the pacing discovery: events written too fast are dropped before reaching neurons. Same clip: ~60 output spikes blasted vs ~1300 paced. This is a physical property, absent in emulation.
- **Continuous noise floor**: silicon neurons fire spontaneously — ~500 output spikes per 0.3 s at idle. Emulation has no noise floor. Any real deployment must decode around this.
- **Output spikes carry a class-channel tag** (`feature` attribute) — readout = count spikes per class channel over a window.

**Software stack:**
- **samna** — SynSense's SDK: device connection, configuration, event IO buffers, graph API (source → layers → sink)
- **sinabs** — training/deployment library: `DynapcnnNetwork` converts a torch SNN into a deployable object; `hw.to(device=...)` programs the silicon
- **specksim** — SynSense's hardware-faithful emulator: same samna graph API, software execution. Reproduces int8 arithmetic, spiking dynamics, core mapping. Does NOT reproduce input-path bandwidth limits, noise floor, or analog quirks.

## A5. DVS event sensing — the input modality

An event camera (DVS) has no frames. Each pixel independently watches its own brightness and fires an **event** the moment brightness changes beyond a threshold:
```
event = (x, y, t, p)   pixel column, row, timestamp (μs), polarity (ON=brighter / OFF=darker)
```
- **Sparse**: static scenes produce nothing. Output bandwidth tracks scene change, not scene complexity
- **High temporal resolution**: microsecond timestamps, no frame rate
- **Why perfect for touch**: contact, shear, release are transient phenomena — exactly what the sensor reports. Our tactile sensor is GelSight-principle: a gel membrane deforms on contact, the DVS watches the deformation. Two gel variants: dotted (fiducial markers, standard practice) and markerless (nodot)

## A6. Input encoding — count-binning vs time-binning

Spike-based networks consume events, but training needs tensors. Events are grouped into temporal frames:
- **Time-binning**: fixed wall-clock windows (e.g. 10 ms per frame) — FAILED for deployment transfer. Event rates vary with conditions; fixed time windows capture variable amounts of signal. Dead end, measured.
- **Count-binning**: fixed number of events per frame — each bin carries a fixed quantum of information regardless of rate. This is what survived sim→hardware transfer. "evT166" = 166 count-bins per clip; stride 2 (forward step of 2 bins per network step) → 83 effective steps. This is a practical lesson worth stating: bin by information, not by clock.

## A7. The full pipeline — one picture

```
TRAIN      torch, GPU: BPTT + surrogate gradients, float32, count-binned input
QUANTIZE   int8 weights (discretize) — the only precision the chip has
MAP        layers → 9 cores via the real chip mapper (memory-verified)
EMULATE    specksim: hardware-faithful software execution — same samna graph API,
           same injection mechanics as silicon. Evaluation doctrine: report
           accuracy HERE, not in torch (the inversion proved torch misleads)
SILICON    physical devkit over USB. Same events, same injection — but input
           pacing is a correctness requirement, noise floor exists, and
           continuous-operation behavior diverges. The sim→silicon gap is
           measured, not assumed.
```

**Emulation vs silicon is a controlled experiment**: identical input, identical network, backend is the only variable. Agreements validate the model; disagreements measure the hardware gap — both are results.

## A8. Readout & decoding — how spikes become verdicts

- **Basic readout**: count output spikes per class channel over a window; argmax wins. Host-side bookkeeping — all neural computation happened on-chip.
- **Host-side gain calibration**: per-class multipliers [1, 0.8, 1.2, 1, 1.3] on counts — standard analog-readout calibration practice, compensating systematic per-channel firing-rate imbalance.
- **Constraint decoding (the phase demo)**: a finite-state machine over classifier evidence. Once contact is confirmed, approach is logically impossible — so approach-like bursts during contact are correctly interpreted as withdrawal. Standard practice in speech/gesture recognition, applied to neuromorphic readout. This is how live retreat works despite the retreat readout being weak/dead on silicon — the SYSTEM is correct, and the deck must attribute it to the system, not the classifier.

---

# PART B — THE PROJECT RESULTS (verified numbers)

## 1. The Hardware System

**Sensor**: Optical tactile sensor (GelSight-principle) — deformable gel membrane imaged by a DVS event camera. Two variants in controlled A/B: **dot gel** (fiducial markers) vs **nodot gel** (markerless).

**Processor**: SynSense Speck2f devkit — 9-core neuromorphic, 100% on-chip inference.

**Why events for touch**: contact/shear/release are transient; events report only change — sparse, low-latency — matching both the physics of touch and the neuromorphic processor.

## 2. The Model Architecture (shared by both phases)

**9-core MAX-taper spiking CNN — 182,290 parameters.**
- Channels (16,64,32,32,32,64,64,64) — largest fitting config, found by greedy sweep with the real chip mapper
- IAF stateful non-leaky neurons — free temporal context
- evT166 count-binned input, stride 2 → 83 steps
- BPTT + surrogate gradients; int8 at deployment
- Readout: spike counts per class, host argmax

**Key architecture finding (phase 1)**: the signal lives in temporal evolution of contact, not static frames. Windowed voting matched/beat a learned SNN+SSM hybrid — the network internalizes dynamics itself. Sequence classifier, not frame classifier.

## 3. Phase 1 — Foundation

**Task**: binary curvature (flat vs curved).

| Result | Value | Context |
|---|---|---|
| Champion | `evT166_s2_ft` | count-binned, stride 2, fine-tuned |
| Devkit accuracy | **76.67% val / 70.00% test** | chip-emulation event-level |
| Doctrine | chip-emulation evaluation replaces offline metrics | established here, governs everything after |

Engineering outcomes: full train→deploy→validate pipeline; live demo architecture (samnagui + tkinter) that survives the display environment; live binary classification on the physical chip. Honest caveat: live accuracy ~55–65% in uncontrolled conditions.

## 4. Phase 2 — Scaling

### 4.1 Data
- **211 clips** (110 dot / 101 nodot), 5 surfaces, balanced 20/class
- Every clip phase-annotated: approach/touch/retreat (spacebar protocol, precise 10.00 s contact windows, on-chip DVS filter matching deployment)
- **Paired stratified splits** 14/3/3 seed 42 — dot/nodot identical structure; differences attribute to gel, not split. Paired McNemar throughout
- Three silent bugs purged (unstratified splits, sample drops, batch traps); all contaminated runs discarded. Self-contained run dirs

### 4.2 Track 1 — Texture
- **86.7% event-level, BOTH gels, chip emulation** — vs 20% chance
- THE INVERSION: offline torch says nodot 93.3 beats dot 80.0; chip emulation says tie 86.7/86.7. The convenient metric reverses the conclusion — proof of the doctrine
- Noise: dot robust (shift8/drop30 identical to baseline), nodot fragile; additive noise hurts both. Overfitting hypothesis refuted — harder regularization changes nothing
- edge intrinsically hard (2/3 everywhere, confused with grid)

### 4.3 Track 2 — Phase
- PhaseNet: same backbone, per-timestep 3-way logits
- Binned: dot 82.2 / nodot 69.8; LOSO 74.5/68.5. Gap entirely in touch/retreat
- **Direction separation ≈ perfect**: approach↔retreat confusion ~0, binned AND streaming
- Streaming best 70.2% (dot base); failure = state management over long streams, NOT direction computation
- retreat hardest: gradual peel-off + keypress bias (+1.4 s latency quantified and corrected)

### 4.4 Track 3 — Unified: negative result
- One 7-class net: phases work, surfaces collapse per-bin (0–25%, chance 20)
- Integration revision: surface recovers to 47% dot / 60% nodot over touch windows — suppressed not absent; still far below 86.7%
- Mechanism: multi-task interference — loud easy phase gradients dominate; quiet subtle texture gradients starved; shared 182K capacity evicted by the loud task; input features are context-dependent (texture meaningless in approach, direction noise in touch) requiring internal gating the simple net can't learn
- Fix directions for the retry: two-head readout, loss reweighting
- Decision: phase gate + specialized surface model is the validated architecture

### 4.5 Silicon validation
- **5/5 held-out surfaces correct on physical silicon**, decisive margins (flat 1277v806, curved 1401v937, edge 1005v473, soft 1289v695, grid 1274v792), mild uniform calibration [1,0.8,1.2,1,1.3]. Framing: validated contact recordings INJECTED through the chip — real silicon computation
- **Paced injection**: fast injection drops events in the input path — 60 vs 1300 spikes same clip. Software emulators are rate-independent; this is a physical finding
- **Live phase machine**: full idle→APPROACH→TOUCH→RETREAT cycle in real time on silicon — constraint decoding over ratio-structured evidence (contact = touch-dominant 2–5×; withdrawal = approach-dominant 5–10×; measured on 1.8M-spike ground-truth capture)
- **Retreat readout dead on silicon** even for pure retreat input (41 vs 352) — the system works; the classifier doesn't. Attribute correctly
- Environment shift quantified: transients in-distribution, sustained touch 55–70% of training rates in the demo room
- **Frontier, measured**: live continuous surface classification unsolved — motion/onset/macro-deformation events swamp texture channels ~100:1 in continuous streams. Train/deployment distribution mismatch: training input was 100% curated contact. Fix: continuous-stream training data (gate-6 idle class is the first step), event-selective decoding

## 5. The Numbers Table

| Claim | Value | Emulation or silicon? |
|---|---|---|
| Parameters | 182,290 | — |
| Cores | 9 (all inference on-chip) | — |
| Phase-1 champion | 76.67 val / 70.00 test | chip emulation |
| Texture event accuracy | 86.7% (both gels) vs 20% chance | chip emulation |
| Phase detection | dot 82.2 / nodot 69.8 binned; LOSO 74.5/68.5 | chip emulation |
| Streaming phase | 70.2% best | chip emulation |
| Approach↔retreat confusion | ≈0% | emulation AND streaming |
| Surfaces on physical chip | 5/5 correct, decisive | **silicon** |
| Unified joint model | 47–60% | chip emulation |
| Noise robustness | dot robust / nodot fragile | chip emulation |
| Injection fidelity | 1300 vs 60 spikes | **silicon** |
| Live phase machine | full 4-state cycle real-time | **silicon** |
| Environment shift | touch ~55–70% of training rates | **silicon** |
| Dataset | 211 clips, 5 surfaces, paired splits | — |
| Test set | n=15 per condition, McNemar | — |

## 6. Narrative arc in one paragraph

We proved a spiking tactile pipeline end-to-end on binary curvature (phase 1), then scaled to 5-class texture and press-cycle dynamics with a rigorously controlled marker/markerless A/B design (phase 2). Chip emulation says the networks learn both tasks well — 86.7% texture, direction-perfect phase reading — and a controlled inversion shows fiducial dots are free noise-robustness, not a crutch. On physical silicon we verified all five surfaces and a live real-time contact-state machine; along the way we measured exactly where chip emulation and silicon diverge — injection fidelity, input composition in continuous operation, and context-dependent retreat — which is the honest frontier and the next workstream. A neuromorphic chip can feel; the engineering question is no longer whether, but how continuously.

---

# PART C — ANTICIPATED Q&A (short answers)

**"Why surrogate gradients — isn't that approximate?"**
Only the backward pass is approximate; the forward pass — everything the chip runs — is truly spiking. It's the standard training method for SNNs.

**"Is 86.7% on the chip?"**
Full chip emulation — hardware-faithful: int8, spikes, core mapping. Silicon validation is the separate 5/5 result. We keep them distinct deliberately.

**"Can I walk up and press any surface live right now?"**
Not yet — continuous-input composition swamps texture channels ~100:1. Live phase tracking works now; continuous surface classification is the measured frontier and the active workstream — the gate-6 idle class is the first step.

**"Why does joint training fail?"**
Multi-task interference: phase gradients are loud and easy, texture gradients quiet and subtle; shared capacity gets evicted by the loud task. Evidence: surface information is suppressed not absent (recovers to 47–60% under integration).

**"Why count-binning?"**
Fixed information per bin regardless of event rate. Time-binning failed hardware transfer — measured dead end.

**"How do you know the chip really computes?"**
Rate-dependent input path (60 vs 1300 spikes — impossible in software), noise floor, device physics, and the system produces quantified negative results — it's not a yes-machine. Only torch forward in the pipeline runs once at startup on zeros (sinabs init requirement).

**"Why does retreat work in the demo if the readout is dead?"**
Constraint decoding: once contact is confirmed, approach is impossible, so withdrawal bursts are correctly interpreted as retreat. System-level solution, honestly attributed.
