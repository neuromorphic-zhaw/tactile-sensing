"""Specksim dilution test: does live-rate streaming (55%) produce the
flat/curved bias in chip emulation? Feeds edge/soft/grid training clips
at full vs diluted rate — same content, different arrival rate."""
import sys, os, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import importlib.util
spec = importlib.util.spec_from_file_location("es", "eval_specksim_tex.py")
es = importlib.util.module_from_spec(spec2 := spec)
spec.loader.exec_module(es)

# reuse everything from eval_specksim_tex via subprocess-free direct calls is complex;
# instead: monkeypatch load_touch_events dilution then exec its main logic inline
import torch, time
import sinabs
import sinabs.layers as sl
import samna
from sinabs.backend.dynapcnn import DynapcnnNetwork
from sinabs.backend.dynapcnn.specksim import (SpecksimNetwork, convert_convolutional_layer,
    convert_iaf_layer, convert_pooling_layer)
from train_tex import SpeckFittingTrainer

SURF = ["flat","curved","edge","soft","grid"]
run = "runs/dot_evT166_s2"
split = json.load(open(f"{run}/split.json"))
files = es.npz_file_list("dot")
# one clip each of edge(2)/soft(3)/grid(4) + curved(1) control
picks = []
for want in [1, 2, 3, 4]:
    for i in split["test_indices"]:
        if int(np.load(files[i])["label"]) == want:
            picks.append(files[i]); break

sd = torch.load(f"{run}/best.pt", map_location="cpu")
model = SpeckFittingTrainer(nt=83, n_classes=5, time_stride=2)
model.load_state_dict({k: v for k, v in sd.items() if not k.endswith(".v_mem")}, strict=False)
with torch.no_grad():
    _ = model(torch.zeros((1, 166, 2, 128, 128)))
hw = DynapcnnNetwork(snn=model.spiking_backbone, discretize=True,
                     input_shape=(2, 128, 128), dvs_input=True)

def build():
    graph = samna.graph.EventFilterGraph()
    filters = [samna.BasicSourceNode_specksim_events_spike()]
    cur = (2, 128, 128); wscale = 1.0
    n_layers = len(hw.dynapcnn_layers)
    for li, (idx, dl) in enumerate(sorted(hw.dynapcnn_layers.items())):
        conv = iaf = None
        for m in dl.children():
            if isinstance(m, torch.nn.Conv2d): conv = m
            elif isinstance(m, sl.IAFSqueeze): iaf = m
        f, cur = convert_convolutional_layer(conv, cur, wscale)
        filters.append(f); wscale = 1.0
        f, cur = convert_iaf_layer(iaf, cur)
        filters.append(f)
        if li == n_layers - 2:
            f, cur = convert_pooling_layer(torch.nn.AvgPool2d(2, 2), cur)
            filters.append(f); wscale = 4.0
    filters.append(samna.BasicSinkNode_specksim_events_spike())
    return SpecksimNetwork(graph, graph.sequential(filters),
                           initial_sleep_duration=3.0, subsequent_sleep_duration=0.5)

rng = np.random.RandomState(0)
for npz in picks:
    h5 = es.raw_h5_for(npz, "dot")
    ev0, label = es.load_touch_events(h5, 200000)
    row = []
    for frac in [1.0, 0.55]:
        ev = ev0.copy()
        if frac < 1.0:
            sel = np.sort(rng.choice(len(ev0), int(len(ev0)*frac), replace=False))
            ev = ev0[sel]
        sim = build()
        sim.add_monitor(len(hw.dynapcnn_layers) - 1)
        spikes = sim.xytp_to_specksim_spikes(ev)
        sim.network.start()
        mons = list(sim.monitors.values())
        for m in mons:
            _ = m["sink"].get_events(); m["graph"].start()
        counts = np.zeros(5, dtype=int)
        for s in range(0, len(spikes), 20000):
            sim.members[0].write(spikes[s:s+20000])
            time.sleep(0.03)
            for m in mons:
                for e_ in m["sink"].get_events():
                    p_ = getattr(e_, "feature", getattr(e_, "p", -1))
                    if 0 <= p_ < 5: counts[p_] += 1
        time.sleep(2.0)
        for m in mons:
            for e_ in m["sink"].get_events():
                p_ = getattr(e_, "feature", getattr(e_, "p", -1))
                if 0 <= p_ < 5: counts[p_] += 1
            m["graph"].stop()
        sim.network.stop()
        pred = int(np.argmax(counts))
        row.append(f"{int(frac*100)}%: pred={SURF[pred]} {counts.tolist()}")
    print(f"{SURF[label]:7s} | " + " | ".join(row), flush=True)
