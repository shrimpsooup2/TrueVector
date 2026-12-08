"""Main window (tkinter) + tray icon."""

from __future__ import annotations

import base64
import ctypes
import io
import math
import subprocess
import sys
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, simpledialog, ttk

from . import __version__, flicknet, pipeline, touchpad, trainer
from .fit import FitResult
from .icon import icon_image
from .learner import Learner
from .rawaccel import Directional, RawAccel, RawAccelError, detect_install, profile_warnings
from .store import Store

BEFORE = "#7a8296"
AFTER = "#f5b800"


def _calibrate_cmd(slug: str, out: Path) -> list[str]:
    if getattr(sys, "frozen", False):
        return [sys.executable, "calibrate", "--profile", slug, "--out", str(out)]
    return [sys.executable, "-m", "truevector", "calibrate", "--profile", slug, "--out", str(out)]


class App:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.store = Store()
        self.model = flicknet.load(log=lambda s: None)
        self.result: FitResult | None = None
        self.cal_proc: subprocess.Popen | None = None
        self.cal_out: Path | None = None
        self._dirty = False
        self._save_job = None
        self._loading = False
        self.speed_sug: pipeline.SpeedSuggestion | None = None   # trackpad profiles
        self.viewed = self.store.active_slug     # profile shown in the window
        self.cal_slug: str | None = None
        self.tray = None

        root.title(f"TrueVector {__version__}")
        self._icon = tk.PhotoImage(data=self._png(icon_image(64)))
        root.iconphoto(True, self._icon)
        self._build()
        root.update_idletasks()
        root.minsize(root.winfo_reqwidth(), root.winfo_reqheight())
        self._load_profile_into_form()

        self.learner = Learner(self.store, self.model, on_update=self._mark_dirty, log=self._log)
        self.learner.start()
        self._start_tray()
        root.protocol("WM_DELETE_WINDOW", self.hide)
        root.after(1000, self._tick)

    # ---------------------------------------------------------------- layout
    @staticmethod
    def _png(img) -> bytes:
        buf = io.BytesIO()
        img.save(buf, "PNG")
        return base64.b64encode(buf.getvalue())

    def _build(self):
        r = self.root
        top = ttk.Frame(r, padding=(10, 8))
        top.pack(fill="x")
        ttk.Label(top, text="Profile").pack(side="left")
        self.profile_var = tk.StringVar()
        self.profile_box = ttk.Combobox(top, textvariable=self.profile_var, state="readonly", width=34)
        self.profile_box.pack(side="left", padx=6)
        self.profile_box.bind("<<ComboboxSelected>>", lambda e: self.switch_profile())
        for text, cmd in (("New", self.new_profile), ("Duplicate", self.duplicate_profile),
                          ("Rename", self.rename_profile), ("Delete", self.delete_profile)):
            ttk.Button(top, text=text, command=cmd).pack(side="left", padx=2)
        self.active_var = tk.StringVar()
        ttk.Label(top, textvariable=self.active_var, foreground="#555").pack(side="right")

        bar = ttk.Frame(r, relief="sunken")
        bar.pack(fill="x", side="bottom")
        self.status = tk.StringVar()
        ttk.Label(bar, textvariable=self.status, anchor="w", padding=(6, 2)).pack(side="left", fill="x", expand=True)
        ttk.Label(bar, foreground="#555", padding=(6, 2),
                  text=f"AI: FlickNet on {self.model.label}" if self.model
                  else "AI: unavailable, using velocity heuristic").pack(side="right")

        body = ttk.Frame(r, padding=(10, 0, 10, 10))
        body.pack(fill="both", expand=True)
        left = ttk.Frame(body)
        left.pack(side="left", fill="y")
        right = ttk.Frame(body)
        right.pack(side="left", fill="both", expand=True, padx=(12, 0))

        # Raw Accel
        ra = self.ra_frame = ttk.LabelFrame(left, text="Raw Accel", padding=8)
        ra.pack(fill="x")
        self.ra_dir = tk.StringVar(value=self.store.config.get("rawaccel_dir") or "")
        row = ttk.Frame(ra)
        row.pack(fill="x")
        ttk.Entry(row, textvariable=self.ra_dir, width=34, state="readonly").pack(side="left")
        ttk.Button(row, text="Browse…", command=self.browse_rawaccel).pack(side="left", padx=2)
        ttk.Button(row, text="Detect", command=self.detect_rawaccel).pack(side="left")
        row = ttk.Frame(ra)
        row.pack(fill="x", pady=(6, 0))
        ttk.Label(row, text="Target profile").pack(side="left")
        self.ra_profile = tk.StringVar()
        self.ra_profile_box = ttk.Combobox(row, textvariable=self.ra_profile, state="readonly", width=22)
        self.ra_profile_box.pack(side="left", padx=6)
        self.ra_profile_box.bind("<<ComboboxSelected>>", lambda e: self.choose_rawaccel_profile())
        ttk.Button(ra, text="Re-capture baseline from Raw Accel", command=self.recapture).pack(anchor="w", pady=(6, 0))
        self.ra_warn = ttk.Label(ra, foreground="#b35c00", wraplength=330, justify="left")
        self.ra_warn.pack(anchor="w")

        # Windows touchpad (trackpad profiles; shown instead of Raw Accel)
        self.tp_frame = ttk.LabelFrame(left, text="Windows touchpad", padding=8)
        self.tp_info = ttk.Label(self.tp_frame, justify="left", wraplength=330)
        self.tp_info.pack(anchor="w")

        # Calibration
        cal = self.cal_frame = ttk.LabelFrame(left, text="Calibration", padding=8)
        cal.pack(fill="x", pady=(8, 0))
        self.vars = {
            "dpi": tk.StringVar(), "cm360": tk.StringVar(), "fov": tk.StringVar(),
            "rounds": tk.StringVar(), "round_seconds": tk.StringVar(), "anchor": tk.StringVar(),
        }
        fields = (("Mouse DPI", "dpi"), ("In-game cm/360", "cm360"), ("In-game horizontal FOV (°)", "fov"),
                  ("Rounds", "rounds"), ("Seconds per round", "round_seconds"))
        self._game_widgets = []     # hidden for work and trackpad profiles
        for i, (label, key) in enumerate(fields):
            lab = ttk.Label(cal, text=label)
            lab.grid(row=i, column=0, sticky="w", pady=1)
            ent = ttk.Entry(cal, textvariable=self.vars[key], width=10)
            ent.grid(row=i, column=1, sticky="w", padx=6)
            if key in ("dpi", "cm360", "fov"):
                self._game_widgets += [lab, ent]
        btn = ttk.Button(cal, text="From game sens…", command=self.game_sens_dialog)
        btn.grid(row=1, column=2, sticky="w")
        self._game_widgets.append(btn)
        ttk.Label(cal, text="Keep sensitivity of").grid(row=len(fields), column=0, sticky="w", pady=1)
        ttk.Combobox(cal, textvariable=self.vars["anchor"], values=("strongest", "mean"), state="readonly",
                     width=10).grid(row=len(fields), column=1, sticky="w", padx=6)
        for v in self.vars.values():
            v.trace_add("write", lambda *a: self._schedule_save())
        self.cal_btn = ttk.Button(cal, text="Start calibration", command=self.calibrate)
        self.cal_btn.grid(row=len(fields) + 1, column=0, columnspan=2, sticky="we", pady=(8, 0))

        # Everyday learning
        lr = ttk.LabelFrame(left, text="Everyday learning", padding=8)
        lr.pack(fill="x", pady=(8, 0))
        self.learning = tk.BooleanVar()
        self.auto_apply = tk.BooleanVar()
        ttk.Checkbutton(lr, text="Learn from everyday clicks", variable=self.learning,
                        command=self._save_toggles).pack(anchor="w")
        ttk.Checkbutton(lr, text="Auto-apply small corrections", variable=self.auto_apply,
                        command=self._save_toggles).pack(anchor="w")
        self.counts = ttk.Label(lr, justify="left")
        self.counts.pack(anchor="w", pady=(4, 0))
        row = ttk.Frame(lr)
        row.pack(fill="x", pady=(6, 0))
        ttk.Button(row, text="Reset everyday data", command=lambda: self.reset_data("live")).pack(side="left")
        ttk.Button(row, text="Reset all data", command=lambda: self.reset_data(None)).pack(side="left", padx=4)

        # Results
        res = self.res_frame = ttk.LabelFrame(right, text="", padding=8)
        res.pack(fill="both", expand=True)
        self.chart = tk.Canvas(res, width=420, height=360, bg="white", highlightthickness=0)
        self.chart.pack(fill="both", expand=True)
        self.chart.bind("<Configure>", lambda e: self.draw_chart())

        tbl = ttk.Frame(right)
        tbl.pack(fill="x", pady=(8, 0))
        self.table = ttk.Treeview(tbl, columns=("base", "cur", "sug"), height=5)
        for c, t in (("#0", "Raw Accel setting"), ("base", "Baseline"), ("cur", "Current"), ("sug", "Suggested")):
            self.table.heading(c, text=t)
            self.table.column(c, width=165 if c == "#0" else 80, minwidth=60, anchor="w" if c == "#0" else "e")
        self.table.pack(fill="x")

        row = ttk.Frame(right)
        row.pack(fill="x", pady=(8, 0))
        ttk.Button(row, text="Analyze all data", command=self.analyze).pack(side="left")
        self.apply_btn = ttk.Button(row, text="Apply suggested", command=self.apply_suggested)
        self.apply_btn.pack(side="left", padx=4)
        self.restore_btn = ttk.Button(row, text="Restore baseline", command=self.restore)
        self.restore_btn.pack(side="left")

    # ---------------------------------------------------------------- profile form
    @property
    def profile(self):
        try:
            return self.store.load(self.viewed)
        except OSError:     # deleted
            self.viewed = self.store.active_slug
            return self.store.load(self.viewed)

    def _refresh_profile_list(self):
        profiles = self.store.list_profiles()
        self._profiles = profiles
        self.profile_box["values"] = [p.label for p in profiles]
        self.profile_var.set(self.profile.label)
        tp = self.store.active_touchpad_slug
        self.active_var.set(f"Active: {self.store.load(self.store.active_slug).label}  ·  "
                            + (self.store.load(tp).label if tp else "trackpad: off"))

    def _load_profile_into_form(self):
        self._loading = True
        try:
            self._refresh_profile_list()
            p = self.profile
            for k in self.vars:
                self.vars[k].set(str(getattr(p, k)))
            self.learning.set(p.learning)
            self.auto_apply.set(p.auto_apply)
            self._apply_layout(p)
            self._refresh_rawaccel()
            self.result = None
            self.speed_sug = None
            self._refresh_counts()
            self._refresh_table()
            self.draw_chart()
        finally:
            self._loading = False
        self._update_tray()

    def _apply_layout(self, p):
        """Show the settings that apply to the profile's mode and device."""
        for w in self._game_widgets:
            if p.is_game:
                w.grid()
            else:
                w.grid_remove()
        if p.is_trackpad:
            self.ra_frame.pack_forget()
            self.tp_frame.pack(fill="x", before=self.cal_frame)
            self.res_frame.config(text="Trackpad reach per direction (measured only; 1.0 = lands on target)")
            self.apply_btn.config(text="Apply suggested speed")
            self.restore_btn.config(text="Restore Windows speed")
            self.table.heading("#0", text="Windows touchpad")
        else:
            self.tp_frame.pack_forget()
            self.ra_frame.pack(fill="x", before=self.cal_frame)
            self.res_frame.config(text="Primary-movement reach per direction (1.0 = lands on target)")
            self.apply_btn.config(text="Apply suggested")
            self.restore_btn.config(text="Restore baseline")
            self.table.heading("#0", text="Raw Accel setting")

    def _schedule_save(self):
        if self._loading:
            return
        if self._save_job:
            self.root.after_cancel(self._save_job)
        self._save_job = self.root.after(600, self._save_form)

    def _save_form(self):
        self._save_job = None
        game = self.profile.is_game
        try:
            vals = {"rounds": int(self.vars["rounds"].get()), "round_seconds": int(self.vars["round_seconds"].get()),
                    "anchor": self.vars["anchor"].get()}
            if game:
                vals |= {"dpi": int(self.vars["dpi"].get()), "cm360": float(self.vars["cm360"].get()),
                         "fov": float(self.vars["fov"].get())}
        except ValueError:
            self.status.set("Invalid number in calibration settings.")
            return
        ok = 1 <= vals["rounds"] <= 20 and 10 <= vals["round_seconds"] <= 600
        if game:
            ok = ok and 100 <= vals["dpi"] <= 64000 and 3 <= vals["cm360"] <= 300 and 30 <= vals["fov"] <= 150
        if not ok:
            self.status.set("Calibration settings out of range.")
            return
        with self.store.lock:
            p = self.profile
            for k, v in vals.items():
                setattr(p, k, v)
            self.store.save(p)
        self.status.set("Settings saved.")

    def game_sens_dialog(self):
        """Fill cm/360 (and FOV where the game fixes it) from a game's sensitivity value."""
        try:
            dpi = int(self.vars["dpi"].get())
        except ValueError:
            messagebox.showerror("From game sens", "Enter your mouse DPI first.", parent=self.root)
            return
        dlg = tk.Toplevel(self.root)
        dlg.title("From game sensitivity")
        dlg.transient(self.root)
        dlg.resizable(False, False)
        f = ttk.Frame(dlg, padding=10)
        f.pack()
        game, sens = tk.StringVar(value=next(iter(trainer.GAMES))), tk.StringVar()
        ttk.Label(f, text="Game").grid(row=0, column=0, sticky="w")
        ttk.Combobox(f, textvariable=game, values=list(trainer.GAMES), state="readonly",
                     width=24).grid(row=0, column=1, padx=6, pady=2)
        ttk.Label(f, text="In-game sensitivity").grid(row=1, column=0, sticky="w")
        entry = ttk.Entry(f, textvariable=sens, width=10)
        entry.grid(row=1, column=1, sticky="w", padx=6, pady=2)
        ttk.Label(f, foreground="#555", wraplength=300, justify="left",
                  text=f"Uses {dpi} DPI and the baseline Raw Accel sensitivity of this profile.").grid(
            row=2, column=0, columnspan=2, sticky="w", pady=(4, 0))

        def ok(*_):
            try:
                v = float(sens.get().replace(",", "."))
                if v <= 0:
                    raise ValueError
            except ValueError:
                messagebox.showerror("From game sens", "Enter a positive sensitivity.", parent=dlg)
                return
            yaw, fov = trainer.GAMES[game.get()]
            self.vars["cm360"].set(f"{trainer.cm360_from_game(v, yaw, dpi, self.profile.base_d.s):.1f}")
            if fov is not None:
                self.vars["fov"].set(f"{fov:g}")
            dlg.destroy()

        row = ttk.Frame(f)
        row.grid(row=3, column=0, columnspan=2, sticky="e", pady=(8, 0))
        ttk.Button(row, text="OK", command=ok).pack(side="left", padx=4)
        ttk.Button(row, text="Cancel", command=dlg.destroy).pack(side="left")
        dlg.bind("<Return>", ok)
        dlg.bind("<Escape>", lambda e: dlg.destroy())
        entry.focus_set()
        dlg.grab_set()

    def _save_toggles(self):
        with self.store.lock:
            p = self.profile
            p.learning, p.auto_apply = self.learning.get(), self.auto_apply.get()
            self.store.save(p)
        self._update_tray()

    def _flush_save(self):
        """Save pending form edits to the profile they were made on, before the view changes."""
        if self._save_job is not None:
            self.root.after_cancel(self._save_job)
            self._save_form()

    def switch_profile(self):
        label = self.profile_var.get()
        self.activate(next(p for p in self._profiles if p.label == label).slug)

    def activate(self, slug: str) -> None:
        """Manual mode switch: make ``slug`` the active profile of its device type and apply its settings."""
        self._flush_save()
        p = self.store.load(slug)
        self.viewed = slug
        self.store.set_active(slug)
        if p.is_trackpad:
            st = touchpad.state()
            if p.touchpad_speed is not None and st is not None and st.speed != p.touchpad_speed:
                self._run_touchpad(p, p.touchpad_speed, "activate")
        else:
            ra = pipeline.rawaccel(self.store)
            if ra and ra.can_apply and p.baseline is not None:
                self._run_apply(p, p.current_d, "activate")
        self._load_profile_into_form()

    def deactivate_touchpad(self) -> None:
        self.store.deactivate_touchpad()
        self._load_profile_into_form()

    def _profile_op(self, title: str, op) -> None:
        self._flush_save()
        try:
            p = op()
        except ValueError as e:
            messagebox.showerror(title, str(e), parent=self.root)
            return
        if p is not None:
            self.viewed = p.slug
            self.store.set_active(p.slug)
        self._load_profile_into_form()

    PROFILE_TYPES = {"Game · mouse (Raw Accel)": ("game", "mouse"),
                     "Work · mouse (Raw Accel)": ("work", "mouse"),
                     "Work · trackpad (Windows touchpad speed)": ("work", "trackpad")}

    def new_profile(self):
        dlg = tk.Toplevel(self.root)
        dlg.title("New profile")
        dlg.transient(self.root)
        dlg.resizable(False, False)
        f = ttk.Frame(dlg, padding=10)
        f.pack()
        name, kind = tk.StringVar(), tk.StringVar(value=next(iter(self.PROFILE_TYPES)))
        ttk.Label(f, text="Name").grid(row=0, column=0, sticky="w")
        entry = ttk.Entry(f, textvariable=name, width=30)
        entry.grid(row=0, column=1, sticky="w", padx=6, pady=2)
        ttk.Label(f, text="Type").grid(row=1, column=0, sticky="w")
        ttk.Combobox(f, textvariable=kind, values=list(self.PROFILE_TYPES), state="readonly",
                     width=38).grid(row=1, column=1, sticky="w", padx=6, pady=2)
        ttk.Label(f, foreground="#555", wraplength=380, justify="left",
                  text="Game: matches your in-game sensitivity; work: desktop pointing at your Windows "
                       "pointer settings. Trackpad profiles measure directional bias and correct only "
                       "the overall touchpad speed.").grid(row=2, column=0, columnspan=2, sticky="w", pady=(4, 0))

        def ok(*_):
            mode, device = self.PROFILE_TYPES[kind.get()]
            dlg.destroy()
            self._profile_op("New profile", lambda: self.store.create(name.get(), mode=mode, device=device))

        row = ttk.Frame(f)
        row.grid(row=3, column=0, columnspan=2, sticky="e", pady=(8, 0))
        ttk.Button(row, text="OK", command=ok).pack(side="left", padx=4)
        ttk.Button(row, text="Cancel", command=dlg.destroy).pack(side="left")
        dlg.bind("<Return>", ok)
        dlg.bind("<Escape>", lambda e: dlg.destroy())
        entry.focus_set()
        dlg.grab_set()

    def duplicate_profile(self):
        src = self.profile
        name = simpledialog.askstring("Duplicate profile", "New name:", initialvalue=f"{src.name} copy",
                                      parent=self.root)
        if name is not None:
            self._profile_op("Duplicate profile", lambda: self.store.create(name, copy_from=src.slug))

    def rename_profile(self):
        p = self.profile
        name = simpledialog.askstring("Rename profile", "Name:", initialvalue=p.name, parent=self.root)
        if name is not None:
            self._profile_op("Rename profile", lambda: self.store.rename(p.slug, name))

    def delete_profile(self):
        p = self.profile
        if not messagebox.askyesno("Delete profile", f"Delete '{p.name}' and all its data?", parent=self.root):
            return
        try:
            self.store.delete(p.slug)
        except ValueError as e:
            messagebox.showerror("Delete profile", str(e), parent=self.root)
        self.viewed = self.store.active_slug
        self._load_profile_into_form()

    # ---------------------------------------------------------------- Raw Accel
    def _refresh_rawaccel(self):
        p = self.profile
        if p.is_trackpad:
            self._refresh_touchpad(p)
            return
        ra = pipeline.rawaccel(self.store)
        warn = []
        names = []
        if ra is None:
            warn.append("Set the Raw Accel folder to apply results. Learning still runs.")
        else:
            try:
                names = ra.profile_names()
                if p.rawaccel_profile not in names:
                    p.rawaccel_profile = names[0] if names else None
                    p.baseline = None
                    self.store.save(p)
                if p.baseline is None and names:
                    pipeline.capture_baseline(self.store, p)
                    p = self.profile
                warn += profile_warnings(p.baseline or {})
                if not ra.can_apply:
                    warn.append("writer.exe not found; cannot apply.")
            except RawAccelError as e:
                warn.append(str(e))
        self.ra_profile_box["values"] = names
        self.ra_profile.set(p.rawaccel_profile or "")
        self.ra_warn.config(text="\n".join(warn))
        can = bool(ra and ra.can_apply)
        for b in (self.apply_btn, self.restore_btn):
            b.state(["!disabled"] if can else ["disabled"])

    def _refresh_touchpad(self, p):
        st = touchpad.state()
        if st is None:
            text = "Windows exposes no touchpad settings here (needs Windows 11 24H2): measuring only."
        elif not st.present:
            text = "No Precision Touchpad found."
        else:
            text = f"Cursor speed {st.speed} of 20" + ("" if st.enabled else " (touchpad turned off)")
            if p.touchpad_base is not None:
                text += f"\nBefore TrueVector: {p.touchpad_base}"
        text += ("\nWindows has one touchpad speed for every direction, so directional bias is shown "
                 "but only the overall speed is corrected.")
        self.tp_info.config(text=text)
        can = st is not None and st.present
        self.apply_btn.state(["!disabled"] if can else ["disabled"])
        self.restore_btn.state(["!disabled"] if can and p.touchpad_base is not None else ["disabled"])

    def _set_rawaccel_dir(self, d: Path):
        if not RawAccel(d).valid:
            messagebox.showerror("Raw Accel", f"No settings.json in {d}.\nOpen Raw Accel once and press Apply.",
                                 parent=self.root)
            return
        self.store.config["rawaccel_dir"] = str(d)
        self.store.save_config()
        self.ra_dir.set(str(d))
        for prof in self.store.list_profiles():
            prof.baseline = None
            self.store.save(prof)
        self._refresh_rawaccel()
        self._refresh_table()

    def browse_rawaccel(self):
        d = filedialog.askdirectory(title="Raw Accel folder (contains writer.exe)", parent=self.root)
        if d:
            self._set_rawaccel_dir(Path(d))

    def detect_rawaccel(self):
        self.status.set("Searching for Raw Accel…")
        self.root.update_idletasks()
        d = detect_install()
        if d:
            self._set_rawaccel_dir(d)
            self.status.set(f"Found Raw Accel in {d}")
        else:
            self.status.set("Raw Accel not found. Download it from github.com/a1xd/rawaccel and use Browse.")

    def choose_rawaccel_profile(self):
        p = self.profile
        p.rawaccel_profile = self.ra_profile.get()
        p.baseline = None
        self.store.save(p)
        self._refresh_rawaccel()
        self._refresh_table()

    def recapture(self):
        try:
            pipeline.capture_baseline(self.store, self.profile)
        except RawAccelError as e:
            messagebox.showerror("Raw Accel", str(e), parent=self.root)
            return
        self._refresh_rawaccel()
        self._refresh_table()
        self.status.set("Baseline captured. Directional correction reset; data is kept, press Analyze.")

    def _run_apply(self, p, params: Directional, source: str, n: int = 0) -> bool:
        try:
            pipeline.apply(self.store, p, params, source, n)
        except (RawAccelError, OSError, subprocess.SubprocessError) as e:
            messagebox.showerror("Apply to Raw Accel", str(e), parent=self.root)
            return False
        self.status.set(f"Applied to Raw Accel profile '{p.rawaccel_profile}' at {time.strftime('%H:%M:%S')}.")
        self._refresh_table()
        return True

    def _run_touchpad(self, p, speed: int, source: str, n: int = 0) -> bool:
        try:
            pipeline.apply_touchpad(self.store, p, speed, source, n)
        except (OSError, ValueError) as e:
            messagebox.showerror("Touchpad speed", str(e), parent=self.root)
            return False
        self.speed_sug = None     # it described the previous speed
        self.status.set(f"Touchpad cursor speed set to {speed} at {time.strftime('%H:%M:%S')}.")
        self._refresh_rawaccel()
        self._refresh_table()
        return True

    def apply_suggested(self):
        p = self.profile
        if p.is_trackpad:
            if self.speed_sug is None:
                self.analyze()
            s = self.speed_sug
            if s is None:
                return
            if s.suggested == s.current:
                self.status.set(f"Touchpad speed {s.current} already fits (reach {s.gain:.2f}).")
            else:
                self._run_touchpad(p, s.suggested, "manual", s.n)
            return
        if self.result is None:
            self.analyze()
        if self.result is not None:
            self._run_apply(p, self.result.params, "manual", self.result.n)

    def restore(self):
        p = self.profile
        if p.is_trackpad:
            if p.touchpad_base is not None:
                self._run_touchpad(p, p.touchpad_base, "restore")
            return
        self._run_apply(p, p.base_d, "restore")

    # ---------------------------------------------------------------- data
    def analyze(self):
        p = self.profile
        try:
            self.result = pipeline.analyze(self.store, p)
        except ValueError as e:
            self.status.set(str(e))
            self.result = None
        else:
            msg = f"Analyzed {self.result.n} movements; anchor: {self.result.anchor}."
            if self.result.warnings:
                msg += " " + " ".join(self.result.warnings)
            self.status.set(msg)
        if p.is_trackpad:
            self.speed_sug = pipeline.suggest_touchpad_speed(self.store, p)
            s = self.speed_sug
            if s is not None:
                self.status.set(f"Trackpad: {s.n} movements at speed {s.current}, reach {s.gain:.2f}; "
                                f"suggested speed {s.suggested}.")
            elif self.result is not None:
                self.status.set(f"Analyzed {self.result.n} movements. Not enough movements at the current "
                                f"touchpad speed for a speed suggestion yet.")
        self._refresh_table()
        self.draw_chart()

    def reset_data(self, src):
        what = "everyday" if src == "live" else "all"
        if messagebox.askyesno("Reset data", f"Delete {what} movement data for this profile?", parent=self.root):
            self.store.clear_records(self.profile.slug, src)
            self.result = None
            self.speed_sug = None
            self._refresh_counts()
            self.draw_chart()
            self._refresh_table()

    def _refresh_counts(self):
        p = self.profile
        c = self.store.record_counts(p.slug)
        self.counts.config(text=f"Calibration movements: {c['cal']}\nEveryday movements: {c['live']} "
                                f"({p.live_since_fit} since last auto-update)")

    def _refresh_table(self):
        p = self.profile
        self.table.delete(*self.table.get_children())
        if p.is_trackpad:
            st, s = touchpad.state(), self.speed_sug
            self.table.insert("", "end", text="Cursor speed (1–20)", values=(
                "–" if p.touchpad_base is None else p.touchpad_base, st.speed if st else "–",
                s.suggested if s else "–"))
            self.table.insert("", "end", text="Primary reach", values=(
                "–", f"{s.gain:.3f}" if s else "–", f"{touchpad.REFERENCE_GAIN:.2f}"))
            return
        base, cur = p.base_d, p.current_d
        sug = self.result.params if self.result else None
        self.table.delete(*self.table.get_children())
        rows = (("Output DPI", "s", lambda v: f"{v * 1000:.0f}"),
                ("Y/X ratio (vertical)", "yx", lambda v: f"{v:.4f}"),
                ("L/R ratio (left)", "lr", lambda v: f"{v:.4f}"),
                ("U/D ratio (up)", "ud", lambda v: f"{v:.4f}"),
                ("Rotation", "rotation", lambda v: f"{v:.1f}°"))
        for label, k, fmt in rows:
            self.table.insert("", "end", text=label, values=(fmt(getattr(base, k)), fmt(getattr(cur, k)),
                                                             fmt(getattr(sug, k)) if sug else "–"))

    # ---------------------------------------------------------------- chart
    def draw_chart(self):
        c = self.chart
        c.delete("all")
        w, h = c.winfo_width(), c.winfo_height()
        if w < 50 or h < 50:
            return
        top = 44
        cx, cy = w / 2, top + (h - top) / 2
        R = min(w - 140, h - top - 84) / 2
        lo, hi = 0.6, 1.2

        def rad(g):
            return R * (min(max(g, lo), hi + 0.05) - lo) / (hi - lo)

        for g in (0.7, 0.8, 0.9, 1.0, 1.1, 1.2):
            r = rad(g)
            c.create_oval(cx - r, cy - r, cx + r, cy + r, outline="#bbb" if g == 1.0 else "#e4e4e4",
                          width=2 if g == 1.0 else 1)
            lx, ly = cx + r * math.cos(math.radians(22.5)), cy - r * math.sin(math.radians(22.5))
            c.create_text(lx + 2, ly, text=f"{g:.1f}", anchor="sw", fill="#999", font=("Segoe UI", 7))
        arrows = ("→", "↗", "↑", "↖", "←", "↙", "↓", "↘")
        stats = {round(s.angle) % 360: s for s in self.result.before} if self.result else {}
        for k in range(8):
            a = math.radians(k * 45)
            c.create_line(cx, cy, cx + R * math.cos(a), cy - R * math.sin(a), fill="#eee")
            s = stats.get(k * 45)
            label = arrows[k] + (f"\n{s.gain:.2f}× · n={s.n}" if s and s.n else "")
            c.create_text(cx + (R + 24) * math.cos(a), cy - (R + 24) * math.sin(a), text=label,
                          justify="center", font=("Segoe UI", 8), fill="#666")
        if self.result is None:
            c.create_text(cx, 14, text="Calibrate or press Analyze to see your directional bias", fill="#888")
            return
        trackpad = self.profile.is_trackpad
        series = [(self.result.before, BEFORE, 2)] + ([] if trackpad else [(self.result.after, AFTER, 3)])
        for stats_list, color, width in series:
            pts = []
            for s in stats_list:
                if s.n >= 3:
                    a, r = math.radians(s.angle), rad(s.gain)
                    pts += [cx + r * math.cos(a), cy - r * math.sin(a)]
            if len(pts) >= 6:
                c.create_polygon(*pts, outline=color, fill="", width=width)
            for i in range(0, len(pts), 2):
                c.create_oval(pts[i] - 3, pts[i + 1] - 3, pts[i] + 3, pts[i + 1] + 3, fill=color, outline=color)
        c.create_text(8, 6, anchor="nw", fill=BEFORE, font=("Segoe UI", 9, "bold"),
                      text=f"{'Measured' if trackpad else 'Before'}: spread {self.result.spread('before'):.3f}")
        c.create_text(8, 24, anchor="nw", fill="#b38600", font=("Segoe UI", 9, "bold"),
                      text="Measured only: Windows can't correct touchpad direction" if trackpad
                      else f"After (predicted): spread {self.result.spread('after'):.3f}")
        c.create_text(w - 8, 6, anchor="ne", fill="#888", font=("Segoe UI", 8), justify="right",
                      text=f"{self.result.n} movements\nanchor: {self.result.anchor}")

    # ---------------------------------------------------------------- calibration
    def calibrate(self):
        if self.cal_proc is not None:
            return
        self._save_form()
        p = self.profile
        self.cal_slug = p.slug
        self.cal_out = self.store.sessions_dir(p.slug) / f"session-{time.strftime('%Y%m%d-%H%M%S')}.json.gz"
        self.learner.paused = True
        try:
            self.cal_proc = subprocess.Popen(_calibrate_cmd(p.slug, self.cal_out))
        except OSError as e:
            self.learner.paused = False
            messagebox.showerror("Calibration", str(e), parent=self.root)
            return
        self.cal_btn.state(["disabled"])
        self.status.set("Calibration running… (Esc to cancel)")
        self.root.after(500, self._poll_calibration)

    def _poll_calibration(self):
        if self.cal_proc.poll() is None:
            self.root.after(500, self._poll_calibration)
            return
        self.cal_proc = None
        self.learner.paused = False
        self.cal_btn.state(["!disabled"])
        if not self.cal_out.is_file():
            self.status.set("Calibration produced no data.")
            return
        if self.viewed != self.cal_slug:
            self.viewed = self.cal_slug
            self._load_profile_into_form()
        p = self.profile
        n = pipeline.import_session(self.store, p, self.cal_out, self.model)
        what = "flicks" if p.is_game else "movements"
        self._refresh_counts()
        self.analyze()
        if self.result is None:
            self.status.set(f"Calibration recorded {n} usable {what}; need more data.")
            return
        if p.is_trackpad:
            s = self.speed_sug
            if s and s.suggested != s.current and messagebox.askyesno(
                    "Calibration complete",
                    f"Recorded {n} movements.\nDirectional spread {self.result.spread('before'):.3f} "
                    f"(Windows can't correct touchpad direction).\nYour moves reach {s.gain:.2f}× of the "
                    f"target on the first stroke.\n\nChange touchpad cursor speed {s.current} → "
                    f"{s.suggested}?", parent=self.root):
                self._run_touchpad(p, s.suggested, "calibration", s.n)
            return
        ra = pipeline.rawaccel(self.store)
        if ra and ra.can_apply and messagebox.askyesno(
                "Calibration complete",
                f"Recorded {n} {what}.\nDirectional spread {self.result.spread('before'):.3f} → "
                f"{self.result.spread('after'):.3f} (predicted).\n\nApply to Raw Accel profile "
                f"'{p.rawaccel_profile}'?", parent=self.root):
            self._run_apply(self.profile, self.result.params, "calibration", self.result.n)

    # ---------------------------------------------------------------- tray / lifecycle
    def _log(self, msg: str):
        self.root.after(0, lambda: self.status.set(msg.splitlines()[-1]))

    def _mark_dirty(self):
        self._dirty = True

    def _tick(self):
        if self._dirty:
            self._dirty = False
            self._refresh_counts()
            self._refresh_table()
        self.root.after(1000, self._tick)

    def _start_tray(self):
        try:
            import pystray
        except ImportError:
            return
        self.tray = pystray.Icon("TrueVector", icon_image(64), "TrueVector", pystray.Menu(self._tray_items))
        self.tray.run_detached()

    def _tray_items(self):
        """Menu rebuilt on every update_menu(): manual profile/mode switch per device."""
        import pystray
        Item, Menu = pystray.MenuItem, pystray.Menu

        def on_tk(fn, *args):
            return lambda: self.root.after(0, lambda: fn(*args))

        profiles = self.store.list_profiles()
        mice = [p for p in profiles if not p.is_trackpad]
        pads = [p for p in profiles if p.is_trackpad]
        yield Item("Show TrueVector", on_tk(self.show), default=True)
        yield Menu.SEPARATOR
        yield Item("Mouse profile", Menu(*(
            Item(p.label, on_tk(self.activate, p.slug), radio=True,
                 checked=lambda item, s=p.slug: self.store.active_slug == s) for p in mice)))
        if pads:
            yield Item("Trackpad profile", Menu(
                Item("Off", on_tk(self.deactivate_touchpad), radio=True,
                     checked=lambda item: self.store.active_touchpad_slug is None),
                *(Item(p.label, on_tk(self.activate, p.slug), radio=True,
                       checked=lambda item, s=p.slug: self.store.active_touchpad_slug == s) for p in pads)))
        yield Item("Learn from everyday clicks", on_tk(self._toggle_learning),
                   checked=lambda item: self.profile.learning)
        yield Menu.SEPARATOR
        yield Item("Quit", on_tk(self.quit))

    def _update_tray(self):
        if self.tray:
            self.tray.update_menu()

    def _toggle_learning(self):
        self.learning.set(not self.learning.get())
        self._save_toggles()

    def show(self):
        self.root.deiconify()
        self.root.lift()
        self.root.focus_force()

    def hide(self):
        if self.tray is None:
            self.quit()
            return
        self.root.withdraw()
        self.tray.notify("TrueVector keeps learning in the background. Right-click the tray icon to quit.")

    def quit(self):
        self.learner.stop()
        if self.tray:
            self.tray.stop()
        self.root.destroy()


def _single_instance() -> bool:
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateMutexW.restype = ctypes.c_void_p
    _single_instance.handle = kernel32.CreateMutexW(None, False, "Local\\TrueVectorSingleInstance")
    return ctypes.get_last_error() != 183  # ERROR_ALREADY_EXISTS


def run() -> int:
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except (AttributeError, OSError):
        pass
    if not _single_instance():
        root = tk.Tk()
        root.withdraw()
        messagebox.showinfo("TrueVector", "TrueVector is already running (see the tray).")
        return 0
    root = tk.Tk()
    try:
        ttk.Style(root).theme_use("vista")
    except tk.TclError:
        pass
    App(root)
    root.mainloop()
    return 0
