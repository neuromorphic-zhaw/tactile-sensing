# INSTRUCTIONS FOR GEMINI — READ FIRST

You are writing/expanding a scientific technical report (prose, not slides) on a neuromorphic tactile sensing project: event-based touch sensing on the SynSense Speck2f spiking-neural-network chip. Audience: research supervisors and SynSense engineers.

## RULES
- Scientific register: precise, measured, no marketing language whatsoever.
- Every quantitative claim carries its evaluation level: SILICON (physical chip), EMULATION (specksim), or TORCH (offline binned). Never cite a number without it.
- Negative results are reported with the same prominence as positive ones — they are scientifically valuable.
- Structure: abstract, introduction/motivation, hardware platform, methods (encoding, architecture, training), results (emulation, silicon validation, live demo), failure analysis, continuous-stream frontier, conclusions, next steps.
- Use the source documents below for ALL facts and numbers — do not invent or paraphrase numbers loosely; copy them exactly.

---
# Neuromorphic Tactile Sensing on Speck2f — Technical Briefing for SynSense

ZHAW / SynSense collaboration — status and findings from the tactile sensing workstream.
All numbers below are measured results, validated in emulation and/or on physical silicon.

---

## 1. Silicon validation — headline result

**Recorded tactile contact clips were injected through real Speck2f silicon and all 5/5 surface classes were classified correctly.**

Methodology details that matter:

- The host's role is strictly limited to writing events into samna's input buffer and counting output spikes. All neural computation happens on-chip; torch is not involved in inference.
- **Injection pacing is essential.** The physical input path drops events when blasted at full speed: the same input clip produces roughly **60 vs ~1300 output spikes** depending on pacing. With paced delivery, silicon behavior closely tracks emulation.

## 2. Results across evaluation levels

Every figure below is labeled with its evaluation level: **SILICON** = physical chip, **EMULATION** = full chip emulation (specksim, event-level), **TORCH** = offline count-binned evaluation, no hardware in the loop. The evaluation level changes the meaning of a number radically in this project, so no figure should ever be cited without it.

| Task | Evaluation level | Result | Chance |
|---|---|---|---|
| Texture, 5-class, dot gel | **EMULATION** | **86.7%** | 20% |
| Texture, 5-class, nodot gel | **EMULATION** | **86.7%** | 20% |
| Texture, 5-class, dot gel | TORCH (offline binned) | 80.0% | 20% |
| Texture, 5-class, nodot gel | TORCH (offline binned) | 93.3% | 20% |
| Texture, 5-class, injected contact clips | **SILICON** | **5/5 correct** (paced injection) | — |
| Phase recognition, dot-gel data | TORCH (count-binned) | 82.2% | 33% |
| Phase recognition, champion model | TORCH (win-vote, clip-level) | 76.7% val / 70.0% test | 33% |
| Phase recognition | **EMULATION** (continuous streaming) | **70.2%** | 33% |
| Phase recognition, live free-running demo | **SILICON** | working, via ratio decoding (§6) | — |

Two lessons visible directly in the table: (1) TORCH and EMULATION numbers diverge — the torch binned evaluation even inverted the dot/nodot ordering (93.3 vs 80) that emulation refuted (both 86.7, McNemar-identical), so torch figures are methodology context only, never headline claims; (2) the SILICON-validated results are the ones that ultimately count, which is why injection validation and the live demo are the center of this briefing.

**Data quality disclosure:** the phase dataset was collected manually — recordings were annotated by hand with keypress markers during live collection — and therefore carries the significant label errors typical of manually-collected datasets: keypress latency bias (measured at ~1.4 s), fuzzy class boundaries (gradual peel-off has no clean onset), class imbalance (retreat 21% vs 46% touch / 32% approach), and occasional mislabels. These are known and quantified where measurable, and they place a ceiling on achievable phase-classification accuracy independent of the network or hardware — part of why continuous-stream collection with better annotation methodology is the prioritized next step (§7).

## 3. Network architecture

Phase-1 champion (`evT166_s2_ft`): **76.7% validation / 70.0% test** — *offline torch evaluation*, count-binned with windowed majority vote at clip level. These are **not** chip-emulation figures; the hardware-path phase results are the streaming-emulation 70.2% (§2) and the live silicon demo (§6). This model was selected as the deployment champion and it is what runs in both.

*Reading the name and the numbers:* `evT166` = count-binning with **166 equal-event-count bins per clip**; `s2` = the network consumes the bin sequence at **forward stride 2** (every second bin, ~83 effective timesteps per clip); `ft` = fine-tuned variant. **Validation** accuracy is measured on held-out clips used for model selection during training (checkpoint/early-stopping decisions); **test** accuracy is the final unbiased estimate on clips never touched in any way — no training, no selection. Both splits are clip-disjoint (a recording appears in exactly one split), so test accuracy reflects generalization to unseen interactions, not memorization of seen ones. The val–test gap (76.7 → 70.0) is the honest cost of small-sample selection noise plus the manual-label errors disclosed in §2.

- 9-core MAX-taper conv SNN, **182,290 parameters**, channels `(16,64,32,32,32,64,64,64)`
- Count-binned input encoding, surrogate-gradient training (BPTT), int8 quantization for deployment
- IAF neuron dynamics throughout; no recurrence — temporal integration is feedforward over event bins

**5-class texture champion** (`evT166_s2` recipe, N-class port): the **86.7% event-level** result on both gels comes from the same backbone recipe ported to the 5-class surface task — same count-binned encoding, training procedure, and quantization path. One architecture family therefore covers both tasks (phase + texture), which is what makes the specialized-pipeline deployment practical on a single chip. Notably, `evT166_s2` remained the champion recipe across both thesis stages: finer input granularity (evT332) scored worse event-level (66–73%), and the two gel variants are statistically identical in emulation (McNemar) even though binned offline scoring had suggested otherwise.

## 4. Key scientific findings

**Count-binning is the transfer-critical encoding.** Time-binning fails hardware transfer; count-binning (fixed events per bin, variable duration) survives. Volume normalization removes the event-rate shortcut from the representation — inference depends on spatial structure, not event volume. Verified by inversion: the highest-rate phase (touch, 21–46k ev/s) produces touch-dominant output while a mid-rate withdrawal burst (5.5k ev/window) produces approach-dominant output — opposite of any volume artifact.

**Direction information in continuous streams is encoded in output ratios, not dedicated channels.** During contact the touch output dominates approach ~2–5×; during withdrawal approach dominates touch ~5–10×; idle noise is roughly symmetric. Direction-specific output channels did not survive on silicon (see §5), but the ratio structure did — enough for reliable decoding with application-layer constraints.

**Noise-robustness asymmetry between gels:** the dot-patterned gel is noise-robust; the flat (nodot) gel is noise-fragile. Texture micro-structure in the input stream is what carries classification through the noisy pathway.

**Negative result — unified multi-task models collapse.** A single network trained jointly for phase + surface loses per-bin surface discrimination (recovers only 47% dot / 60% nodot integrated over contact phases, vs 86.7% for the specialized texture model). Specialized task-specific pipelines are justified, at least at this network scale.

**Negative result — live continuous surface classification does not work** in the current setup: motion/onset/macro-deformation evidence swamps texture pathways by roughly 100:1 in a live stream. Texture classification succeeds on isolated validated contact windows, not on free-running input. This is a measured boundary condition, not an artifact.

## 5. Hardware-level observations of interest to SynSense

These are silicon/devkit behaviors we believe are worth your attention:

1. **Input-path event dropping under high-rate injection.** Burst delivery of large event batches loses most events before neurons see them (the 60-vs-1300 output spike discrepancy). If there is flow control, buffer sizing, or firmware-level throttling on the input path, documentation or control of it would directly improve reproducibility of injected-input experiments.
2. **Channel-specific output degradation.** The retreat-class output readout is effectively dead on silicon even for ideal isolated retreat input (output spikes: approach 352 / touch 353 / retreat 41). The same network in emulation produces clean direction separation. This looks like core- or channel-specific degradation rather than a network-level failure — worth knowing whether such asymmetric readout decay is a known Speck2f behavior.

## 6. Live demo status

Real-time contact-phase classification runs live on silicon: idle → approach → touch → retreat cycles decode correctly in a continuous free-running stream. Architecture of the demo:

- All neural computation on-chip; host counts output spikes per 200 ms window (trailing 400 ms integration)
- Application-layer state machine enforces the physically-valid forward-only grammar (approach→touch→retreat); it consumes only chip output spikes — trivially embeddable logic, not a computational crutch
- Contact state deliberately cannot time out: perfect stillness produces almost no events and is physically indistinguishable from absence, so contact can only end through motion

**Honest limitation:** the system is a press-cycle tracker, not a general direction classifier. Withdrawal-type motion without prior registered contact cannot be recognized — true generalization requires training on continuous streams with full temporal context, which is the planned next step. All boundary behaviors (idle-during-hold, missed-contact liftoffs, motion-from-quiet ambiguity) trace to context deficit at episode boundaries and are information-theoretic, not incidental.

## 7. Next steps

1. **Continuous-stream training data collection and retraining** — the single highest-value workstream; expected to close the generalization gap and potentially restore direction-specific readout
2. Balanced phase allocation in data (retreat currently 21% vs 46% touch / 32% approach, with the noisiest labels — a known contributor to weak retreat pathways independent of silicon)
3. Replay-injection validation extended across more surfaces/conditions as new data lands
4. Open questions for SynSense: input-path flow control documentation (§5.1), channel-specific readout degradation (§5.2)

---


*Contact: Ronald Albert Mathew, ZHAW. Raw data, trained models, injection tooling (`replay_demo.py`, `eval_specksim_tex.py`) and the live demo kit are all in the project repository: **https://github.com/neuromorphic-zhaw/tactile-sensing***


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
