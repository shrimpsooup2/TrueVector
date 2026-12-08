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

from . import __version__, flicknet, pipeline, trainer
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

        root.title(f"TrueVector {__version__}")
        self._icon = tk.PhotoImage(data=self._png(icon_image(64)))
        root.iconphoto(True, self._icon)
        self._build()
        root.update_idletasks()
        root.minsize(root.winfo_reqwidth(), root.winfo_reqheight())
        self._load_profile_into_form()

        self.learner = Learner(self.store, self.model, on_update=self._mark_dirty, log=self._log)
        self.learner.start()
        self.tray = None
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
        self.profile_box = ttk.Combobox(top, textvariable=self.profile_var, state="readonly", width=28)
        self.profile_box.pack(side="left", padx=6)
        self.profile_box.bind("<<ComboboxSelected>>", lambda e: self.switch_profile())
        for text, cmd in (("New", self.new_profile), ("Duplicate", self.duplicate_profile),
                          ("Rename", self.rename_profile), ("Delete", self.delete_profile)):
            ttk.Button(top, text=text, command=cmd).pack(side="left", padx=2)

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
        ra = ttk.LabelFrame(left, text="Raw Accel", padding=8)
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

        # Calibration
        cal = ttk.LabelFrame(left, text="Calibration", padding=8)
        cal.pack(fill="x", pady=(8, 0))
        self.vars = {
            "dpi": tk.StringVar(), "cm360": tk.StringVar(), "fov": tk.StringVar(),
            "rounds": tk.StringVar(), "round_seconds": tk.StringVar(), "anchor": tk.StringVar(),
        }
        fields = (("Mouse DPI", "dpi"), ("In-game cm/360", "cm360"), ("In-game horizontal FOV (°)", "fov"),
                  ("Rounds", "rounds"), ("Seconds per round", "round_seconds"))
        for i, (label, key) in enumerate(fields):
            ttk.Label(cal, text=label).grid(row=i, column=0, sticky="w", pady=1)
            ttk.Entry(cal, textvariable=self.vars[key], width=10).grid(row=i, column=1, sticky="w", padx=6)
        ttk.Button(cal, text="From game sens…", command=self.game_sens_dialog).grid(row=1, column=2, sticky="w")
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
        res = ttk.LabelFrame(right, text="Primary-flick reach per direction (1.0 = lands on target)", padding=8)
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
        return self.store.load(self.store.active_slug)

    def _refresh_profile_list(self):
        profiles = self.store.list_profiles()
        self._profiles = profiles
        self.profile_box["values"] = [p.name for p in profiles]
        active = self.store.active_slug
        self.profile_var.set(next(p.name for p in profiles if p.slug == active))

    def _load_profile_into_form(self):
        self._loading = True
        try:
            self._refresh_profile_list()
            p = self.profile
            for k in self.vars:
                self.vars[k].set(str(getattr(p, k)))
            self.learning.set(p.learning)
            self.auto_apply.set(p.auto_apply)
            self._refresh_rawaccel()
            self.result = None
            self._refresh_counts()
            self._refresh_table()
            self.draw_chart()
        finally:
            self._loading = False

    def _schedule_save(self):
        if self._loading:
            return
        if self._save_job:
            self.root.after_cancel(self._save_job)
        self._save_job = self.root.after(600, self._save_form)

    def _save_form(self):
        self._save_job = None
        try:
            vals = {"dpi": int(self.vars["dpi"].get()), "cm360": float(self.vars["cm360"].get()),
                    "fov": float(self.vars["fov"].get()), "rounds": int(self.vars["rounds"].get()),
                    "round_seconds": int(self.vars["round_seconds"].get()), "anchor": self.vars["anchor"].get()}
        except ValueError:
            self.status.set("Invalid number in calibration settings.")
            return
        if not (100 <= vals["dpi"] <= 64000 and 3 <= vals["cm360"] <= 300 and 30 <= vals["fov"] <= 150
                and 1 <= vals["rounds"] <= 20 and 10 <= vals["round_seconds"] <= 600):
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

    def switch_profile(self):
        name = self.profile_var.get()
        p = next(p for p in self._profiles if p.name == name)
        self.store.set_active(p.slug)
        ra = pipeline.rawaccel(self.store)
        if ra and ra.can_apply and p.baseline is not None:
            self._run_apply(p, p.current_d, "activate")
        self._load_profile_into_form()
        self._update_tray()

    def _profile_op(self, title: str, op) -> None:
        try:
            p = op()
        except ValueError as e:
            messagebox.showerror(title, str(e), parent=self.root)
            return
        if p is not None:
            self.store.set_active(p.slug)
        self._load_profile_into_form()

    def new_profile(self):
        name = simpledialog.askstring("New profile", "Profile name:", parent=self.root)
        if name is not None:
            self._profile_op("New profile", lambda: self.store.create(name))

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
        self._load_profile_into_form()

    # ---------------------------------------------------------------- Raw Accel
    def _refresh_rawaccel(self):
        ra = pipeline.rawaccel(self.store)
        p = self.profile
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

    def apply_suggested(self):
        if self.result is None:
            self.analyze()
        if self.result is not None:
            self._run_apply(self.profile, self.result.params, "manual", self.result.n)

    def restore(self):
        p = self.profile
        self._run_apply(p, p.base_d, "restore")

    # ---------------------------------------------------------------- data
    def analyze(self):
        try:
            self.result = pipeline.analyze(self.store, self.profile)
        except ValueError as e:
            self.status.set(str(e))
            self.result = None
        else:
            msg = f"Analyzed {self.result.n} movements; anchor: {self.result.anchor}."
            if self.result.warnings:
                msg += " " + " ".join(self.result.warnings)
            self.status.set(msg)
        self._refresh_table()
        self.draw_chart()

    def reset_data(self, src):
        what = "everyday" if src == "live" else "all"
        if messagebox.askyesno("Reset data", f"Delete {what} movement data for this profile?", parent=self.root):
            self.store.clear_records(self.profile.slug, src)
            self.result = None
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
        for stats_list, color, width in ((self.result.before, BEFORE, 2), (self.result.after, AFTER, 3)):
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
                      text=f"Before: spread {self.result.spread('before'):.3f}")
        c.create_text(8, 24, anchor="nw", fill="#b38600", font=("Segoe UI", 9, "bold"),
                      text=f"After (predicted): spread {self.result.spread('after'):.3f}")
        c.create_text(w - 8, 6, anchor="ne", fill="#888", font=("Segoe UI", 8), justify="right",
                      text=f"{self.result.n} movements\nanchor: {self.result.anchor}")

    # ---------------------------------------------------------------- calibration
    def calibrate(self):
        if self.cal_proc is not None:
            return
        self._save_form()
        p = self.profile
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
        p = self.profile
        n = pipeline.import_session(self.store, p, self.cal_out, self.model)
        self._refresh_counts()
        self.analyze()
        if self.result is None:
            self.status.set(f"Calibration recorded {n} usable flicks; need more data.")
            return
        ra = pipeline.rawaccel(self.store)
        if ra and ra.can_apply and messagebox.askyesno(
                "Calibration complete",
                f"Recorded {n} flicks.\nDirectional spread {self.result.spread('before'):.3f} → "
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
        menu = pystray.Menu(
            pystray.MenuItem("Show TrueVector", lambda: self.root.after(0, self.show), default=True),
            pystray.MenuItem("Learn from everyday clicks", lambda: self.root.after(0, self._toggle_learning),
                             checked=lambda item: self.profile.learning),
            pystray.MenuItem("Quit", lambda: self.root.after(0, self.quit)))
        self.tray = pystray.Icon("TrueVector", icon_image(64), "TrueVector", menu)
        self.tray.run_detached()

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
