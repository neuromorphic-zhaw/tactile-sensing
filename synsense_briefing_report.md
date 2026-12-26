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
