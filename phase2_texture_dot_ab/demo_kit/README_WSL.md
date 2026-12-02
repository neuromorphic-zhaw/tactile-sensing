# Demo kit — WSL live testing (self-contained, 19 MB)

Everything needed is in this folder: scripts, both champion models,
5 held-out test clips. No other repo files required.

## Setup (once)

```bash
# 1. attach the devkit (Powershell admin): usbipd attach --wsl --busid <id>
# 2. in WSL ubuntu:
source speck/bin/activate          # the env from phase-1 demos
cd ~/tactile-sensing/phase2_texture_dot_ab/demo_kit
pip list | grep -i -E "matplotlib|h5py"   # if missing: pip install matplotlib h5py
python3 -c "import samna; print('samna OK')" || echo "use the phase-1 speck env"
```

## LIVE (real-time sensor — the real demo)

```bash
python3 live_demo.py --arch tex   --model models/tex_champion.pt
python3 live_demo.py --arch phase --model models/phase_champion.pt
```

Press surfaces by hand. Big readout + spike bars update every 0.5s.
Ctrl-C to stop; redeploy between takes for fresh neuron state.
If matplotlib errors (headless WSL): either use X-forwarding as in phase-1,
or add --no_viz and screen-record the terminal.

## REPLAY (deterministic fallback — same chip computation)

```bash
python3 replay_demo.py --arch tex   --model models/tex_champion.pt --clip clips/2026-11-26_flat_02.h5
python3 replay_demo.py --arch phase --model models/phase_champion.pt --clip clips/2026-11-25_curved_01.h5
```

clips/ = one held-out test clip per surface — the models never trained on them.
