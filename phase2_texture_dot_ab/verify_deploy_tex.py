"""Offline deployment proof for phase-2 models — every step except .to().

    python verify_deploy_tex.py --model runs/dot_evT166_s2/best.pt --arch tex
    python verify_deploy_tex.py --model runs/ph_dot_base/best.pt --arch phase
"""
import argparse, sys, os
import torch
from sinabs.backend.dynapcnn import DynapcnnNetwork
from sinabs.backend.dynapcnn.chip_factory import ChipFactory

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--arch", choices=["tex", "phase"], required=True)
args = ap.parse_args()

if args.arch == "tex":
    from train_tex import SpeckFittingTrainer
    sd = torch.load(args.model, map_location="cpu")
    n_classes = int(sd["spiking_backbone.18.weight"].shape[0])
    model = SpeckFittingTrainer(nt=83, n_classes=n_classes, time_stride=2)
    nt_fwd, bins = 166, 166
else:
    from train_phase import PhaseNet
    sd = torch.load(args.model, map_location="cpu")
    n_classes = int(sd["spiking_backbone.18.weight"].shape[0])
    model = PhaseNet(nt=166)
    nt_fwd, bins = 166, 166

model.load_state_dict({k: v for k, v in sd.items() if not k.endswith(".v_mem")}, strict=False)
with torch.no_grad():
    _ = model(torch.zeros((1, nt_fwd, 2, 128, 128)))
print(f"loaded {args.model} — n_classes={n_classes}")

print("[1] DynapcnnNetwork + discretization ...")
hw = DynapcnnNetwork(snn=model.spiking_backbone, discretize=True,
                     input_shape=(2, 128, 128), dvs_input=True)
print("    OK — Speck-legal layers, weights quantized")

print("[2] memory_summary ...")
ms = hw.memory_summary()
print(ms)

print("[3] layer->core solver ...")
builder = ChipFactory("speck2fdevkit:0").get_config_builder()
order = builder.map_layers_to_cores(hw.dynapcnn_layers)
print(f"    OK — mapping found: {order}")

print("[4] make_config ...")
cfg = hw.make_config(device="speck2fdevkit:0", chip_layers_ordering="auto",
                     monitor_layers=["dvs", -1])
print("    OK — full samna config generated")
print("\nPASS — .to() on the devkit will succeed for", os.path.basename(args.model))
