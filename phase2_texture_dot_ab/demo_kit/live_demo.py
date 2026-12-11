"""LIVE phase-2 demo — real-time sensor stream through the physical Speck2f.

GUI architecture = the proven phase-1 pattern (see KB live_gui_pipeline.md):
  samnagui  : DVS ActivityPlot + Power plot — native Qt binary, pure
              converters, zero JIT (in-process interactive matplotlib is
              unreliable in this WSL env — that was the matplotlib demo bug)
  tkinter   : big verdict label + per-class counts — text-only, can't lag
  drain     : event drain in a BACKGROUND thread, never on the GUI thread

  --arch tex    surface classification: trailing-window integration, verdict
                + confidence update continuously as you press surfaces
  --arch phase  phase detection: current press-cycle phase streaming live

    python live_demo.py --arch tex   --model models/tex_champion.pt
    python live_demo.py --arch phase --model models/phase_champion.pt

Caveats: continuous non-leaky operation means membrane state accumulates
over many minutes — if decisions get sloppy after a long session, redeploy
(quick) for a fresh start. Idle detection uses output-spike thresholds.
"""
import argparse, os, subprocess, sys, threading, time
from collections import deque
import numpy as np
import torch
import samna
import tkinter as tk
from PIL import Image, ImageTk
from sinabs.backend.dynapcnn import DynapcnnNetwork

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

SURFACES = ["flat", "curved", "edge", "soft", "grid"]
PHASES = ["APPROACH", "TOUCH", "RETREAT"]
ENDPOINT = "tcp://0.0.0.0:40001"
SAMNAGUI = "/home/ronald/speck/bin/samnagui"

COLORS = {"flat": "#2e8b57", "curved": "#d2691e", "edge": "#4466aa",
          "soft": "#8844cc", "grid": "#bb3333", "APPROACH": "#4466aa",
          "TOUCH": "#2e8b57", "RETREAT": "#bb3333"}


def build_model(arch, model_path):
    sd = torch.load(model_path, map_location="cpu")
    n_classes = int(sd["spiking_backbone.18.weight"].shape[0])
    if arch == "tex":
        from train_tex import SpeckFittingTrainer
        model = SpeckFittingTrainer(nt=83, n_classes=n_classes, time_stride=2)
    else:
        from train_phase import PhaseNet
        model = PhaseNet(nt=166)
    model.load_state_dict({k: v for k, v in sd.items() if not k.endswith(".v_mem")}, strict=False)
    with torch.no_grad():
        _ = model(torch.zeros((1, 166, 2, 128, 128)))
    return model, n_classes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=["tex", "phase"], required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--device", default="speck2fdevkit:0")
    ap.add_argument("--no_plots", action="store_true",
                    help="hide the samnagui DVS input window (default on)")
    ap.add_argument("--sliders", action="store_true", help="show per-class gain sliders")
    ap.add_argument("--window", type=float, default=0.5, help="display update period s")
    ap.add_argument("--trail", type=int, default=6, help="trailing integration windows")
    ap.add_argument("--threshold", type=int, default=8, help="min spikes for a verdict")
    ap.add_argument("--ep_start", type=int, default=600,
                    help="output spikes in one window to open a contact episode")
    ap.add_argument("--ep_quiet", type=int, default=4,
                    help="consecutive quiet windows that close the episode -> idle")
    ap.add_argument("--record", default=None,
                    help="log every output spike + dvs bin counts to this .npz for offline tuning")
    args = ap.parse_args()

    names = SURFACES if args.arch == "tex" else PHASES
    model, n_classes = build_model(args.arch, args.model)
    print(f"loaded {os.path.basename(args.model)} — {n_classes} classes", flush=True)

    hw = DynapcnnNetwork(snn=model.spiking_backbone, discretize=True,
                         input_shape=(2, 128, 128), dvs_input=True)

    def _enable_monitors(cfg):
        cfg.dvs_layer.monitor_enable = True
        cfg.dvs_layer.raw_monitor_enable = True   # only tap that emits under a model config
        cfg.dvs_filter.enable = True              # phase-2 training data WAS filtered
        cfg.dvs_filter.hot_pixel_filter_enable = True
        cfg.dvs_filter.threshold = 10             # exact record_touch.py config
        return cfg

    hw.to(device=args.device, chip_layers_ordering="auto",
          monitor_layers=["dvs", -1], config_modifier=_enable_monitors)
    print(f"deployed — layer->core map: {hw.chip_layers_ordering}", flush=True)
    dk = hw.samna_device

    # --- samnagui (pure converters — no JIT anywhere) ---
    # raw_monitor is PRE-filter -> python-side denoise (spatiotemporal
    # correlation: keep only events with a recently-active 8-neighbour),
    # clean events forwarded to the visualizer. Display path only.
    clean_src = None
    gui = None
    if not args.no_plots:
        gui = subprocess.Popen([SAMNAGUI, ENDPOINT, "-W", "0.85", "-H", "0.85"])
        graph = samna.graph.EventFilterGraph()
        clean_src = samna.BasicSourceNode_speck2f_event_output_event()
        _, _, streamer = graph.sequential(
            [clean_src, "Speck2fDvsToVizConverter", "VizEventStreamer"])
        cfg_src, _ = graph.sequential(
            [samna.BasicSourceNode_ui_event(), streamer])
        streamer.set_streamer_endpoint(ENDPOINT)

        pm = dk.get_power_monitor()
        graph.sequential([pm.get_source_node(),
                          "MeasurementToVizConverter", streamer])

        for _ in range(300):
            if streamer.wait_for_receiver_count(100) > 0:
                break
            if gui.poll() is not None:
                raise RuntimeError("samnagui exited before connecting")
        else:
            raise RuntimeError("no visualizer receiver")
        graph.start()
        pm.start_auto_power_measurement(100.0)
        cfg_src.write([samna.ui.VisualizerConfiguration(plots=[
            samna.ui.ActivityPlotConfiguration(
                128, 128, "DVS Layer", layout=[0, 0, 1, 0.7]),
            samna.ui.PowerMeasurementPlotConfiguration(
                "Power Consumption", 5, ["io", "ram", "logic", "vddd", "vdda"],
                [0, 0.7, 1, 1], 10, 2),
        ])])
        print("samnagui live: DVS + power", flush=True)

    # --- readout sink -> background drain thread ---
    sink = samna.graph.sink_from(dk.get_model().get_source_node())
    shared = {"counts": np.zeros(n_classes, dtype=np.int64), "dvs": 0}
    drain_alive = [True]
    last_ev = np.full((128, 128), -1.0)   # last event time per pixel
    pix_act = np.zeros((128, 128))        # leaky per-pixel activity
    last_decay = [time.time()]
    CORR_T = 0.02                          # 20 ms correlation window
    ACT_TAU = 0.25                         # activity decay (s)
    ACT_MAX = 20.0                         # sustained-firing -> noise pixel

    # --- optional ground-truth recording (offline decode tuning) ---
    rec = None
    if args.record:
        rec = {"t0": time.time(), "out_t": [], "out_f": [], "dvs_bins": {}}

    def drain():
        nonlocal pix_act
        while drain_alive[0]:
            keep = []
            now = time.time()
            pix_act *= np.exp(-(now - last_decay[0]) / ACT_TAU)
            last_decay[0] = now
            for e in sink.get_events():
                tn = type(e).__name__
                if tn == "Spike":
                    if 0 <= getattr(e, "feature", -1) < n_classes:
                        shared["counts"][e.feature] += 1
                        if rec is not None:
                            rec["out_t"].append(now - rec["t0"])
                            rec["out_f"].append(e.feature)
                    continue
                if not hasattr(e, "x"):     # forward real DVS events only
                    continue
                shared["dvs"] += 1
                if rec is not None:
                    b = int((now - rec["t0"]) / 0.05)
                    rec["dvs_bins"][b] = rec["dvs_bins"].get(b, 0) + 1
                x, y = e.x, e.y
                pix_act[y, x] += 1.0
                if pix_act[y, x] > ACT_MAX:
                    continue                # sustained-firing -> line/hot pixel
                x0, x1 = max(0, x - 1), min(128, x + 2)
                y0, y1 = max(0, y - 1), min(128, y + 2)
                nb = last_ev[y0:y1, x0:x1].copy()
                nb[y - y0, x - x0] = -1.0     # exclude self -> hot pixels die
                if (now - nb < CORR_T).any():
                    keep.append(e)
                last_ev[y, x] = now
            if keep and clean_src is not None:
                clean_src.write(keep)
            time.sleep(0.005)

    threading.Thread(target=drain, daemon=True).start()

    # --- prediction window (text-only tk) ---
    root = tk.Tk()
    root.title(f"Speck2f LIVE — {args.arch}")
    root.geometry("1440x780")
    panel = tk.Frame(root)
    panel.pack(fill="both", expand=True)
    img_l = tk.Label(panel, bg="black")
    img_l.pack(side="left", padx=12, pady=12)
    rframe = tk.Frame(panel)
    rframe.pack(side="left", fill="both", expand=True)
    pred = tk.Label(rframe, text="idle", font=("Arial", 72, "bold"), fg="#777777")
    pred.pack(pady=(200, 0), expand=True)
    ctxt_l = tk.Label(root, text="", font=("Consolas", 12))
    counts_l = tk.Label(root, text="", font=("Consolas", 11), justify="left")
    hint = tk.Label(root, text="", font=("Consolas", 9), fg="#888888")

    # --- episode-aware trailing-window decode ---
    # Episode opens when one window exceeds EP_START output spikes (contact
    # burst); closes after EP_QUIET consecutive windows below 20% of the
    # episode's own peak (liftoff). Closing CLEARS the trailing window, so
    # the next surface starts with zero stale evidence — you can change
    # surfaces cleanly. Manual RESET button forces the same clear.
    trail = deque(maxlen=args.trail)
    last_win = time.time()
    ep = {"active": False, "peak": 0, "quiet": 0, "id": 0}
    last_verdict = [""]
    # --- constraint decode automaton (phase arch): once sustained contact is
    # confirmed, APPROACH is logically impossible — you cannot approach a
    # surface you are already touching. Withdrawal flow is the only remaining
    # interpretation, so a burst during contact means RETREAT. Standard
    # grammar-constrained decoding on top of the noisy classifier evidence.
    sm = {"state": "idle", "touch_seq": 0}   # idle/motion -> contact -> retreat

    def force_reset():
        trail.clear()
        ep["active"] = False
        ep["peak"] = ep["quiet"] = 0
        sm["state"] = "idle"; sm["touch_seq"] = 0
        pred.config(text="idle", fg="#777777")
        print("  [reset — evidence cleared]", flush=True)

    reset_btn = tk.Button(root, text="RESET", font=("Arial", 10, "bold"),
                          command=force_reset, takefocus=0)
    reset_btn.pack(pady=(4, 0))

    # --- per-class gain calibration (host-side silicon-debias) ---
    gains = [1.0] * n_classes
    sliders = []
    gframe = tk.Frame(root)
    if args.sliders:
        gframe.pack(pady=(4, 0))
    for i, nm in enumerate(names):
        sl = tk.Scale(gframe, from_=0.2, to=60.0, resolution=0.2,
                      orient="horizontal", length=110, label=nm,
                      takefocus=0)
        sl.set(1.0)
        sl.grid(row=0, column=i)
        sliders.append(sl)
    def read_gains():
        return [sl.get() for sl in sliders]

    def tick():
        nonlocal last_win
        now = time.time()
        if now - last_win >= args.window:
            counts = shared["counts"].copy()
            nd = shared["dvs"]
            shared["counts"][:] = 0
            shared["dvs"] = 0
            wtot = int(counts.sum())

            if not ep["active"] and nd >= 500:     # dvs-driven open: idle floor ~150/win, motion is 1000+
                ep["active"] = True
                ep["id"] += 1
                ep["peak"] = ep["quiet"] = 0
                trail.clear()          # fresh episode, fresh evidence
                if args.arch == "phase":
                    sm["state"] = "motion"; sm["touch_seq"] = 0
                print(f"  EP{ep['id']} opened (dvs burst {nd})", flush=True)

            if ep["active"]:
                ep["peak"] = max(ep["peak"], nd)
                # state-dependent close: contact almost never closes on quiet
                # (stillness == absence by input rate — only the retreat burst
                # or very long silence may end it); retreat closes fast.
                ep["quiet"] = ep["quiet"] + 1 if nd < 250 else 0
                close_need = {"motion": 6, "contact": 10**9, "retreat": 3}.get(sm["state"], 6) \
                    if args.arch == "phase" else args.ep_quiet
                trail.append(counts)
                if ep["quiet"] >= close_need:
                    ep["active"] = False
                    trail.clear()
                    sm["state"] = "idle"; sm["touch_seq"] = 0
                    print(f"  EP{ep['id']} closed -> idle "
                          f"(peak {ep['peak']})", flush=True)

            if ep["active"]:
                wc = np.sum(np.array(trail), axis=0).astype(float)
                wc_raw = wc.copy()          # ungained — ratio decode needs true A/T balance
                wc = wc * np.array(read_gains())
                total = int(wc.sum())
                if total >= args.threshold:
                    order = np.argsort(wc)[::-1]
                    margin = 100.0 * (wc[order[0]] - wc[order[1]]) / max(total, 1)
                    verdict = names[order[0]]
                    ctxt = f"{margin:.0f}% margin | {total} spikes"
                    if args.arch == "phase":
                        # ratio decode — measured on live ground-truth capture:
                        # contact = touch-dominant 2-5x; withdrawal = approach-
                        # dominant 5-10x; idle noise is symmetric (A ~= T).
                        wcA, wcT = wc_raw[0], wc_raw[1]
                        touch_dom = wcT > 1.3 * max(wcA, 1) and wcT >= 150
                        appr_dom = wcA > 1.6 * max(wcT, 1) and (wcA + wcT) >= 400
                        raw_v = verdict
                        if sm["state"] == "motion":
                            verdict = "APPROACH"
                            if touch_dom:
                                sm["touch_seq"] += 1
                            elif appr_dom:
                                sm["touch_seq"] = 0
                            if sm["touch_seq"] >= 3:
                                sm["state"] = "contact"
                                verdict = "TOUCH"
                        elif sm["state"] == "contact":
                            if appr_dom and (wcA + wcT) >= 800:
                                sm["state"] = "retreat"     # withdrawal burst
                            verdict = "TOUCH" if sm["state"] == "contact" else "RETREAT"
                        elif sm["state"] == "retreat":
                            verdict = "RETREAT"
                        if verdict != raw_v:
                            ctxt += f"  [sm:{raw_v}->{verdict}]"
                    last_verdict[0] = verdict
                    pred.config(text=verdict, fg=COLORS.get(verdict, "#222222"))
                else:
                    if args.arch == "phase" and sm["state"] in ("contact", "retreat"):
                        # contact persists through quiet windows — low evidence
                        # is not counter-evidence. Hold the automaton state.
                        verdict = "TOUCH" if sm["state"] == "contact" else "RETREAT"
                        ctxt = f"contact state ({total} spikes)"
                        last_verdict[0] = verdict
                        pred.config(text=verdict, fg=COLORS.get(verdict, "#222222"))
                    else:
                        verdict, ctxt = "touch…", f"integrating ({total} spikes)"
                        pred.config(text="touch…", fg="#4466aa")
                ctxt_l.config(text=ctxt)
                counts_l.config(text="\n".join(
                    f"{n:>9s}  {int(c):6d}  {'#' * min(40, int(c) // max(1, total // 40 + 1))}"
                    for n, c in zip(names, wc)))
                print(f"{verdict:>9s} | {wc.tolist()} dvs={nd}", flush=True)
            else:
                wc = np.zeros(n_classes, dtype=np.int64)
                pred.config(text="idle", fg="#777777")
                ctxt_l.config(text="press a surface"
                              + (f"   (last: {last_verdict[0]})" if last_verdict[0] else ""))
                counts_l.config(text="\n".join(f"{n:>9s}  {0:6d}" for n in names))
                print(f"     idle | win={wtot} dvs={nd}", flush=True)
            hint.config(text=f"dvs {nd} ev/{args.window}s   ep{'ON' if ep['active'] else 'off'}"
                             f"  quiet {ep['quiet']}/{args.ep_quiet}")
            last_win = now
        root.after(50, tick)

    def on_close():
        drain_alive[0] = False
        root.destroy()
    root.protocol("WM_DELETE_WINDOW", on_close)

    print("LIVE — close either window or Ctrl-C to stop.", flush=True)
    tick()
    try:
        while True:
            root.update()
            if gui is not None and gui.poll() is not None:
                break
            time.sleep(0.05)
    except (KeyboardInterrupt, tk.TclError):
        pass
    finally:
        drain_alive[0] = False
        if rec is not None:
            nbins = (max(rec["dvs_bins"]) + 2) if rec["dvs_bins"] else 2
            dc = np.zeros(nbins, dtype=np.int64)
            for b, c in rec["dvs_bins"].items():
                dc[b] = c
            np.savez(args.record, out_t=np.array(rec["out_t"]),
                     out_f=np.array(rec["out_f"]), dvs_counts=dc, bin_s=0.05)
            print(f"RECORDING SAVED {args.record}: {len(rec['out_t'])} spikes, "
                  f"{int(dc.sum())} dvs events", flush=True)
        try:
            graph.stop()
            pm.stop_auto_power_measurement()
        except Exception:
            pass
        if gui is not None and gui.poll() is None:
            gui.terminate()
        print("done", flush=True)


if __name__ == "__main__":
    main()
