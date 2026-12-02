# Speck2f Phase-2 Demo — what this is

**Live neuromorphic tactile sensing on the physical SynSense Speck2f chip.**
Every spike you see is computed on the chip's 9 DYNAP-CNN cores — no host
inference. Two independent demos ("acts"), two separate models:

## Act 1 — surface texture classification

```bash
python3 live_demo.py --arch tex --model models/tex_champion.pt
```

The model: spiking CNN trained to classify 5 surface textures
(**flat / curved / edge / soft / grid**) from the event stream of a DVS
camera watching a marker-dotted gel sensor.

Validated performance (chip-emulation event-level, held-out test clips):
**86.7% on 5 classes** (chance = 20%) — and noise-robust: spatial jitter,
event dropout and hot-pixel noise during training change its predictions
little, unlike the markerless-gel variant which collapses under the same
perturbations.

In the live demo: press a surface against the sensor. Output spikes
accumulate per class; the big readout shows the current winner with its
margin. Verdicts stabilize within a second or two of contact.

## Act 2 — press-cycle phase detection

```bash
python3 live_demo.py --arch phase --model models/phase_champion.pt
```

The model: same backbone family, but classifies the *temporal phase* of
the press cycle — **APPROACH / TOUCH / RETREAT** — as a continuous stream.
This is the gating primitive a deployed system needs: detect contact onset,
classify during contact, detect release.

Validated: 82.2% per-bin accuracy; approach vs retreat separation is
near-perfect even in continuous streaming — the network genuinely reads
temporal direction (expansion vs contraction optic flow), not just
contact density.

In the live demo: the readout should track your press — APPROACH as you
descend, TOUCH during contact, RETREAT as you pull away. Per-moment
flicker is normal (decisions are integrated over a ~3 s trailing window,
as they would be in deployment).

## Modes

Both acts run **live** (sensor streams into the chip in real time) or in
**replay** (recorded clip injected — deterministic, same computation since
the non-leaky neurons only care about event order):

```bash
python3 replay_demo.py --arch tex   --model models/tex_champion.pt  --clip clips/2026-11-26_flat_02.h5
python3 replay_demo.py --arch phase --model models/phase_champion.pt --clip clips/2026-11-25_curved_01.h5
```

`clips/` holds one **held-out test clip per surface** — the models never
trained on them. Replay is the fallback if live is finicky on demo day.

## Practical notes

- `--no_viz` if matplotlib won't open (terminal readout still works)
- **Redeploy between takes** (Ctrl-C, rerun): the chip's neurons are
  non-leaky, so state accumulates over minutes in continuous operation —
  fresh starts are crisp starts
- Idle = few output spikes; that's correct behavior, not a failure
- Full details in `README_WSL.md`; experiment writeup in `../RESULTS.md`
