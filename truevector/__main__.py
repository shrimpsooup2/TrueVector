"""TrueVector entry point: ``TrueVector.exe [gui|calibrate|info|train-model]``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def _attach_parent_console() -> None:
    """The packaged exe is a windowed app: give CLI subcommands the launching terminal's console."""
    if sys.stdout is not None or sys.platform != "win32":
        return
    import ctypes
    if ctypes.windll.kernel32.AttachConsole(-1):  # ATTACH_PARENT_PROCESS
        sys.stdout = open("CONOUT$", "w", buffering=1, encoding="utf-8", errors="replace")
        sys.stderr = sys.stdout


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] != "gui":
        _attach_parent_console()
    ap = argparse.ArgumentParser(prog="TrueVector")
    sub = ap.add_subparsers(dest="cmd")
    sub.add_parser("gui", help="main window (default)")
    sub.add_parser("info", help="print accelerator, Raw Accel and profile info")
    cal = sub.add_parser("calibrate", help="run the calibration trainer for a profile")
    cal.add_argument("--profile", required=True, help="profile slug")
    cal.add_argument("--out", required=True, type=Path, help="session output (.json.gz)")
    tm = sub.add_parser("train-model", help="(dev) retrain FlickNet on synthetic data")
    tm.add_argument("--samples", type=int, default=120_000)
    tm.add_argument("--epochs", type=int, default=40)
    args = ap.parse_args(argv)

    if args.cmd in (None, "gui"):
        from .app import run
        return run()

    if args.cmd == "calibrate":
        from . import pipeline, trainer
        from .store import Store
        store = Store()
        p = store.load(args.profile)
        d = pipeline.TransformCache(store).get(p)
        dpc = trainer.degrees_per_count(p.cm360, p.dpi, p.base_d.s)
        n = trainer.run(p.dpi, d, dpc, p.fov, p.rounds, p.round_seconds, args.out)
        print(f"{n} hits recorded -> {args.out}")
        return 0

    if args.cmd == "info":
        from . import flicknet, pipeline
        from .store import Store
        net = flicknet.load(log=lambda s: None)
        print(f"FlickNet device: {net.label if net else 'unavailable (heuristic segmentation)'}")
        store = Store()
        ra = pipeline.rawaccel(store)
        print(f"Raw Accel: {ra.dir if ra else 'not configured'}")
        for p in store.list_profiles():
            c = store.record_counts(p.slug)
            mark = "*" if p.slug == store.active_slug else " "
            print(f"{mark} {p.name} [{p.slug}] -> Raw Accel '{p.rawaccel_profile}'  "
                  f"calibration {c['cal']} / live {c['live']} movements  current {p.current_d}")
        return 0

    if args.cmd == "train-model":
        from . import train
        train.train(n_train=args.samples, epochs=args.epochs)
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
