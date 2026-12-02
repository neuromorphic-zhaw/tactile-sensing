# SynSense demo — runbook (devkit machine)

Two acts, separate models (the validated deployment architecture).
Everything replays RECORDED clips through the physical chip — deterministic,
repeatable, honest: the chip really computes every spike live.

## 0. One-time setup on the devkit machine

```bash
cd <repo>                                 # this repo, pull latest (branch ronald)
git pull origin ronald
# needs: samna + sinabs + torch + matplotlib + h5py  (the env that ran phase-1 demos)
# plug in the Speck2f devkit, then sanity-check it's visible:
python -c "import samna; print([d.device_type_name for d in samna.device.get_all_devices()])"
```

## LIVE MODE (real-time sensor — the impressive one)

```bash
cd phase2_texture_dot_ab
python live_demo.py --arch tex   --model runs/dot_evT166_s2/best.pt    # surfaces live
python live_demo.py --arch phase --model runs/ph_dot_base/best.pt      # phases live
```

Sensor must be wired to the devkit as in the phase-1 live demos. Press
surfaces by hand; verdict updates every 0.5s. Caveats: continuous non-leaky
operation accumulates membrane state — if decisions degrade after many
minutes, Ctrl-C and redeploy for a fresh start. Idle = few output spikes.

If live misbehaves on recording day, fall back to replay mode below —
deterministic, same chip computation.

## 1. ACT 1 — surface classification REPLAY (the fallback, deterministic)

```bash
cd phase2_texture_dot_ab
python replay_demo.py --arch tex --model runs/dot_evT166_s2/best.pt \
    --clip ../data/phase2_texture_dot_ab/dataset_tex_raw/dot/curved/2026-11-25_curved_01.h5   # HELD-OUT test clip — the model never trained on it
```

What you should see: matplotlib window — left: live event frames (red=ON,
blue=OFF polarity); right: big current verdict + per-class spike bars
converging as the touch window streams. Ends with FINAL VERDICT line.
Held-out test clips, one per surface (model never saw them):
  flat   ../data/phase2_texture_dot_ab/dataset_tex_raw/dot/flat/2026-11-26_flat_02.h5
  curved ../data/phase2_texture_dot_ab/dataset_tex_raw/dot/curved/2026-11-25_curved_01.h5
  edge   ../data/phase2_texture_dot_ab/dataset_tex_raw/dot/edge/2026-11-26_edge_02.h5
  soft   ../data/phase2_texture_dot_ab/dataset_tex_raw/dot/soft/2026-11-25_soft_03.h5
  grid   ../data/phase2_texture_dot_ab/dataset_tex_raw/dot/grid/2026-11-25_grid_04.h5

Speed it up with `--speed 2` (computation identical — non-leaky IAF cares
only about event order, not timing).

## 2. ACT 2 — phase detection streaming (approach/touch/retreat)

```bash
python replay_demo.py --arch phase --model runs/ph_dot_base/best.pt \
    --clip ../data/phase2_texture_dot_ab/dataset_tex_raw/dot/curved/2026-11-25_curved_01.h5   # HELD-OUT test clip — the model never trained on it
```

The full press cycle streams: verdict should read APPROACH early,
flip to TOUCH at contact, flip to RETREAT near the end. Per-bin flicker
is normal (known characteristic — decision integration over ~1s windows
is the deployment decode).

## 3. Recording the video

Simplest reliable path: screen-record the matplotlib window + terminal
(e.g. `obs`, `simplescreenrecorder`, or x11grab ffmpeg). Narration beats
perfection: explain that every spike is computed on the physical chip.

## Troubleshooting

| symptom | fix |
|---|---|
| `No valid mapping` / crash in `.to()` | should not happen — verified offline; tell me exact error |
| no output spikes at all | timestamps: FPGA drops events in wrong mode — the script handles it; if zero spikes after ~5s, Ctrl-C and rerun |
| device not found | check cable/`samna.device.get_all_devices()`; try `--device speck2fdevkit:1` |
| matplotlib missing | add `--no_viz` — terminal readout alone is still demoable |
