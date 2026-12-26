"""record_slide.py — guided slide/shear-state recorder for phase 2.

Collection protocol agreed for the slide-detection track:

* the whole 10 s clip has one behavior label: `hold_wiggle` or `slide`
* SPACE starts recording
* recording hard-stops automatically after 10 s — SPACE does not stop it
* ESC aborts the active clip without saving
* slide clips require a preselected drag direction
* markerless (`nodot`) gel is the default/intended condition

Data are saved as raw x/y/t/p event streams under:

    <root>/<condition>/<behavior>/<date>_<behavior>_<surface>_<direction>_<nn>.h5

The H5 label is the contact-state behavior (`hold_wiggle` or `slide`), so
binary-state training can use the folder/attr directly. Surface, direction,
speed, protocol, and duration are stored as attrs. `phase_t/phase_name/
phase_idx` contain two marks: behavior onset at t=0 and `hard_stop` at the
nominal 10 s boundary.

Hardware acquisition reuses record_touch.EventSource, including the DVS
hot-pixel filter. `--mock` runs the same GUI/save path with synthetic events:

    python record_slide.py --mock
    python record_slide.py --root ../data/dataset_slide
"""

import argparse
import os
import re
import threading
import time
import tkinter as tk
from datetime import datetime

from record_touch import EventSource, save_clip

BEHAVIORS = ["hold_wiggle", "slide"]
BEHAVIOR_COLORS = {"idle": "#9e9e9e", "hold_wiggle": "#1e88e5",
                   "slide": "#e53935"}
DEFAULT_CLIP_SECONDS = 10.0


def _csv(value):
    return [x.strip() for x in value.split(",") if x.strip()]


def _slug(value):
    value = str(value).strip().lower().replace(" ", "_")
    return re.sub(r"[^a-z0-9_.-]+", "", value) or "unknown"


class SlideRecorderGUI:
    def __init__(self, args):
        self.args = args
        self.src = EventSource(args.mock)
        self.state = "setup"  # setup|ready|recording
        self.recording = False
        self.t0 = 0.0
        self.deadline = 0.0
        self.last_n = 0
        self.last_t = 0.0
        self.phases = []
        self.surface = None
        self.behavior = None
        self.direction = None
        self.speed = None
        self.clip_no = 1
        self._timer_after = None
        self._tick_after = None
        self._watchdog_cancel = None
        self._hard_stop_triggered = False
        self.deadline_stop_idx = None

        self.surfaces = _csv(args.surfaces)
        self.directions = _csv(args.directions)
        self.speeds = _csv(args.speeds)

        self.root = tk.Tk()
        self.root.title("Speck slide/shear recorder — phase2")
        self.root.geometry("560x620")
        self.frame = tk.Frame(self.root)
        self.frame.pack(expand=True, fill="both")
        self.root.bind("<space>", self._space)
        self.root.bind("<Escape>", self._escape)
        self._setup_screen()

    # ---------- generic GUI helpers ----------
    def _clear(self):
        for w in self.frame.winfo_children():
            w.destroy()

    def _btn(self, parent, **kw):
        kw.setdefault("takefocus", 0)  # SPACE must never click a button
        return tk.Button(parent, **kw)

    def _setup_screen(self):
        if self.recording:
            self.status_lbl.config(
                text="finish or ESC-abort the active clip before changing setup",
                fg="#b71c1c")
            return
        self.state = "setup"
        self._clear()
        tk.Label(self.frame, text="SLIDE / HOLD SESSION SETUP",
                 font=("Arial", 15, "bold")).pack(pady=8)
        tk.Label(self.frame,
                 text=(f"gel condition: {self.args.condition}   |   "
                       f"clip: SPACE start, {self.args.duration:.0f} s hard stop"),
                 font=("Arial", 10), fg="#555").pack()

        tk.Label(self.frame, text="1. Surface being touched:",
                 font=("Arial", 11, "bold")).pack(pady=(12, 2))
        surf_grid = tk.Frame(self.frame); surf_grid.pack()
        self.surface_btns = []
        for i, surface in enumerate(self.surfaces):
            b = self._btn(surf_grid, text=surface.upper(), width=11, height=1,
                          command=lambda v=surface: self._pick_surface(v))
            b.grid(row=i // 3, column=i % 3, padx=3, pady=2)
            self.surface_btns.append((b, surface))
        self.surface_lbl = tk.Label(self.frame, text="surface: (none)", fg="#666")
        self.surface_lbl.pack()

        tk.Label(self.frame, text="2. Whole-clip behavior:",
                 font=("Arial", 11, "bold")).pack(pady=(12, 2))
        beh_row = tk.Frame(self.frame); beh_row.pack()
        self.behavior_btns = []
        for behavior, text in [
                ("hold_wiggle", "HOLD / slight wiggle"),
                ("slide", "SLIDE / drag")]:
            b = self._btn(beh_row, text=text, width=20, height=2,
                          bg=BEHAVIOR_COLORS[behavior], fg="white",
                          command=lambda v=behavior: self._pick_behavior(v))
            b.pack(side="left", padx=6)
            self.behavior_btns.append((b, behavior))
        self.behavior_lbl = tk.Label(self.frame, text="behavior: (none)", fg="#666")
        self.behavior_lbl.pack()

        tk.Label(self.frame, text="3. Drag direction (required for SLIDE):",
                 font=("Arial", 11, "bold")).pack(pady=(12, 2))
        dir_grid = tk.Frame(self.frame); dir_grid.pack()
        self.direction_btns = []
        for i, direction in enumerate(self.directions):
            b = self._btn(dir_grid, text=direction.upper(), width=10, height=1,
                          command=lambda v=direction: self._pick_direction(v))
            b.grid(row=i // 4, column=i % 4, padx=3, pady=2)
            self.direction_btns.append((b, direction))
        self.direction_lbl = tk.Label(self.frame, text="direction: (none)", fg="#666")
        self.direction_lbl.pack()

        self.speed_btns = []
        if self.speeds:
            tk.Label(self.frame, text="4. Approximate drag speed (optional):",
                     font=("Arial", 11, "bold")).pack(pady=(12, 2))
            speed_row = tk.Frame(self.frame); speed_row.pack()
            for speed in self.speeds:
                b = self._btn(speed_row, text=speed.upper(), width=10, height=1,
                              command=lambda v=speed: self._pick_speed(v))
                b.pack(side="left", padx=3)
                self.speed_btns.append((b, speed))
            self.speed_lbl = tk.Label(self.frame, text="speed: unspecified", fg="#666")
            self.speed_lbl.pack()

        self.setup_status = tk.Label(self.frame, text="", fg="#b71c1c",
                                     wraplength=520)
        self.setup_status.pack(pady=(8, 0))
        self.start_btn = self._btn(self.frame, text="OPEN RECORDER",
                                   width=22, height=2, bg="#c8e6c9",
                                   state="disabled",
                                   command=self._record_screen)
        self.start_btn.pack(pady=12)
        if len(self.surfaces) == 1:
            self._pick_surface(self.surfaces[0])
        else:
            self._update_setup_state()

    # ---------- setup selections ----------
    def _mark(self, buttons, selected):
        for b, value in buttons:
            b.config(relief="sunken" if value == selected else "raised")

    def _pick_surface(self, value):
        self.surface = value
        self.surface_lbl.config(text=f"surface: {value}", fg="#000")
        self._mark(self.surface_btns, value)
        self._update_setup_state()

    def _pick_behavior(self, value):
        self.behavior = value
        self.behavior_lbl.config(text=f"behavior: {value}", fg="#000")
        self._mark(self.behavior_btns, value)
        self._update_setup_state()

    def _pick_direction(self, value):
        self.direction = value
        self.direction_lbl.config(text=f"direction: {value}", fg="#000")
        self._mark(self.direction_btns, value)
        self._update_setup_state()

    def _pick_speed(self, value):
        self.speed = value
        self.speed_lbl.config(text=f"speed: {value}", fg="#000")
        self._mark(self.speed_btns, value)
        self._update_setup_state()

    def _setup_error(self):
        if not self.surface:
            return "choose a surface"
        if not self.behavior:
            return "choose hold_wiggle or slide"
        if self.behavior == "slide" and not self.direction:
            return "slide clips require a direction"
        return ""

    def _update_setup_state(self):
        err = self._setup_error()
        self.setup_status.config(text=err)
        self.start_btn.config(state="disabled" if err else "normal")

    # ---------- recording screen ----------
    def _record_screen(self):
        self.state = "ready"
        self._clear()
        direction = self.direction if self.behavior == "slide" else "static"
        self.header_lbl = tk.Label(
            self.frame,
            text=(f"gel: {self.args.condition}   behavior: {self.behavior}   "
                  f"surface: {self.surface}   direction: {direction}   "
                  f"clip: {self.clip_no:02d}"),
            font=("Arial", 11, "bold"), wraplength=540)
        self.header_lbl.pack(pady=8)

        self.state_lbl = tk.Label(self.frame, text="READY",
                                  font=("Arial", 17, "bold"), fg="white",
                                  bg=BEHAVIOR_COLORS["idle"], width=24)
        self.state_lbl.pack(pady=4)
        if self.behavior == "slide":
            instruction = (f"SPACE = start; drag {direction} continuously "
                           f"for the full {self.args.duration:.0f} s")
        else:
            instruction = (f"SPACE = start; maintain contact with only slight "
                           f"wiggle for the full {self.args.duration:.0f} s")
        self.hint_lbl = tk.Label(self.frame, text=instruction,
                                 font=("Arial", 11), fg="#333",
                                 wraplength=520)
        self.hint_lbl.pack()

        self.timer_lbl = tk.Label(self.frame, text="",
                                  font=("Courier", 30, "bold"), fg="#b71c1c")
        self.timer_lbl.pack(pady=(8, 0))
        self.count_lbl = tk.Label(self.frame, text="0",
                                  font=("Courier", 24, "bold"))
        self.count_lbl.pack()
        self.rate_lbl = tk.Label(self.frame, text="0 events/s",
                                 font=("Courier", 12), fg="#555")
        self.rate_lbl.pack()

        self.status_lbl = tk.Label(
            self.frame,
            text=("press SPACE to start. The clip stops automatically; "
                  "SPACE during recording does nothing. ESC aborts without saving."),
            fg="#666", wraplength=520)
        self.status_lbl.pack(pady=8)

        row = tk.Frame(self.frame); row.pack(pady=8)
        self._btn(row, text="CHANGE SETUP", width=16,
                  command=self._setup_screen).pack(side="left", padx=4)
        self._btn(row, text="QUIT", width=8,
                  command=self.root.destroy).pack(side="left", padx=4)

    # ---------- keyboard state machine ----------
    def _space(self, _evt):
        if self.state == "ready":
            self._begin()
        return "break"

    def _escape(self, _evt):
        if self.state == "recording":
            self._abort()
        return "break"

    def _begin(self):
        self.recording = True
        self.state = "recording"
        self.phases = []
        self.src.phase = self.behavior  # used by the mock source
        self.src.start()
        self.t0 = time.perf_counter()
        self.deadline = self.t0 + float(self.args.duration)
        self.last_n, self.last_t = 0, self.t0
        self._hard_stop_triggered = False
        self.deadline_stop_idx = None
        self._watchdog_cancel = threading.Event()
        threading.Thread(target=self._hard_stop_watchdog,
                         args=(self.deadline, self._watchdog_cancel),
                         daemon=True).start()
        self.phases.append((0.0, self.behavior, 0))
        self.state_lbl.config(text="RECORDING",
                              bg=BEHAVIOR_COLORS[self.behavior])
        self.hint_lbl.config(text="recording — hard stop is automatic; ESC aborts")
        self.status_lbl.config(text="")
        self._tick()
        self._deadline_tick()

    def _hard_stop_watchdog(self, deadline, cancel):
        """Stop acquisition at the wall-clock deadline even if Tk is busy.

        Tk timers are normally responsive, but high-rate event recording and
        gzip saving can starve the GUI loop. This watchdog is the actual hard
        stop; the Tk countdown only notices the resulting state and saves.
        """
        if cancel.wait(max(0.0, deadline - time.perf_counter())):
            return
        self.deadline_stop_idx = len(self.src.dvs)
        self._hard_stop_triggered = True
        self.src.stop()

    def _abort(self):
        self.recording = False
        if self._watchdog_cancel is not None:
            self._watchdog_cancel.set()
        self.src.stop()
        self._cancel_timers()
        self.state = "ready"
        self.state_lbl.config(text="READY", bg=BEHAVIOR_COLORS["idle"])
        self.timer_lbl.config(text="")
        self.status_lbl.config(text="clip aborted — nothing saved", fg="#b71c1c")

    def _cancel_timers(self):
        if self._timer_after is not None:
            self.root.after_cancel(self._timer_after)
            self._timer_after = None
        if self._tick_after is not None:
            self.root.after_cancel(self._tick_after)
            self._tick_after = None

    # ---------- precise hard stop ----------
    def _deadline_tick(self):
        if not self.recording:
            return
        rem = self.deadline - time.perf_counter()
        if rem <= 0 or self._hard_stop_triggered:
            self.timer_lbl.config(text="0.00 s")
            self._finish_hard_stop()
            return
        self.timer_lbl.config(text=f"{rem:5.2f} s")
        self._timer_after = self.root.after(5, self._deadline_tick)

    def _finish_hard_stop(self):
        if not self.recording:
            return
        # Use the event count captured by the wall-clock watchdog when
        # available, then trim the saved stream to this prefix. Events read
        # while the acquisition thread shuts down cannot extend the clip.
        if self.deadline_stop_idx is None:
            stop_idx = len(self.src.dvs)
        else:
            stop_idx = min(self.deadline_stop_idx, len(self.src.dvs))
        duration = float(self.args.duration)
        self.phases.append((duration, "hard_stop", stop_idx))
        self.recording = False
        if self._watchdog_cancel is not None:
            self._watchdog_cancel.set()
        self.src.stop()
        self._cancel_timers()
        dvs = list(self.src.dvs[:stop_idx])
        pwr = list(self.src.pwr)
        path = self._save(dvs, pwr)
        self.state = "ready"
        self.state_lbl.config(text="READY", bg=BEHAVIOR_COLORS["idle"])
        self.timer_lbl.config(text="")
        self.hint_lbl.config(text="SPACE = start next clip")
        self.status_lbl.config(
            text=f"saved {os.path.basename(path)} ({len(dvs):,} events)",
            fg="#1b5e20")
        self.root.bell()
        self.clip_no += 1
        self._update_header()

    # ---------- live counters ----------
    def _tick(self):
        if not self.recording:
            return
        n = len(self.src.dvs)
        now = time.perf_counter()
        dt = now - self.last_t
        rate = (n - self.last_n) / dt if dt > 0 else 0
        self.last_n, self.last_t = n, now
        self.count_lbl.config(text=f"{n:,}")
        self.rate_lbl.config(text=f"{rate:,.0f} events/s   {now - self.t0:4.1f}s")
        self._tick_after = self.root.after(100, self._tick)

    # ---------- save ----------
    def _save(self, dvs, pwr):
        date_str = datetime.now().strftime("%Y-%m-%d")
        behavior = _slug(self.behavior)
        surface = _slug(self.surface)
        direction = _slug(self.direction) if self.behavior == "slide" else "static"
        if self.behavior == "slide":
            if self.speed:
                speed = _slug(self.speed)
            elif self.speeds:
                speed = "unspecified"
            else:
                speed = "not_recorded"
        else:
            speed = "not_applicable"
        save_dir = os.path.join(self.args.root, self.args.condition, behavior)
        os.makedirs(save_dir, exist_ok=True)
        i = 1
        while True:
            name = (f"{date_str}_{behavior}_{surface}_{direction}_{i:02d}.h5")
            path = os.path.join(save_dir, name)
            if not os.path.exists(path):
                break
            i += 1
        extra_attrs = {
            "task": "slide_detection",
            "contact_state": self.behavior,
            "surface": self.surface,
            "drag_direction": direction,
            "drag_speed": speed,
            "operator": self.args.operator,
            "gel_batch": self.args.gel_batch,
            "clip_duration_s": float(self.args.duration),
            "recording_protocol": "space_start_hard_stop_v1",
            "whole_clip_label": True,
        }
        save_clip(path, dvs, pwr, self.phases, self.behavior,
                  self.args.condition, extra_attrs=extra_attrs)
        return path

    def _update_header(self):
        direction = self.direction if self.behavior == "slide" else "static"
        self.header_lbl.config(
            text=(f"gel: {self.args.condition}   behavior: {self.behavior}   "
                  f"surface: {self.surface}   direction: {direction}   "
                  f"clip: {self.clip_no:02d}"))

    def run(self):
        if not self.args.mock:
            self.src.open_hardware(viz=not self.args.no_viz)
        try:
            self.root.mainloop()
        finally:
            self.src.stop()
            self.src.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock", action="store_true",
                    help="no devkit — synthetic events, full GUI path")
    ap.add_argument("--condition", default="nodot", choices=["nodot", "dot"],
                    help="nodot is the intended slide-track deployment condition")
    ap.add_argument("--surfaces", default="flat,curved,edge,soft,grid")
    ap.add_argument("--directions", default="left,right,up,down")
    ap.add_argument("--speeds", default="",
                    help="optional comma-separated speed choices; empty hides speed selection")
    ap.add_argument("--operator", default="unspecified",
                    help="operator name/initials stored in every clip")
    ap.add_argument("--gel_batch", default="unspecified",
                    help="gel serial/batch identifier stored in every clip")
    ap.add_argument("--duration", type=float, default=DEFAULT_CLIP_SECONDS,
                    help="hard-stop clip duration in seconds (default 10)")
    ap.add_argument("--root", default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "data", "dataset_slide"))
    ap.add_argument("--no_viz", action="store_true",
                    help="do not launch the samnagui DVS/power visualizer")
    SlideRecorderGUI(ap.parse_args()).run()
