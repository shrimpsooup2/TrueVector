"""Build dist/TrueVector.exe (single file, windowed): ``python packaging/build_exe.py``."""

import shutil
import sys
from pathlib import Path

import PyInstaller.__main__

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from truevector.icon import write_ico  # noqa: E402

work = ROOT / "build"
work.mkdir(exist_ok=True)
ico = work / "TrueVector.ico"
write_ico(ico)

PyInstaller.__main__.run([
    str(ROOT / "packaging" / "entry.py"),
    "--name", "TrueVector",
    "--onefile",
    "--windowed",
    "--noconfirm",
    "--clean",
    "--icon", str(ico),
    "--paths", str(ROOT),
    "--distpath", str(ROOT / "dist"),
    "--workpath", str(work),
    "--specpath", str(work),
    "--add-data", f"{ROOT / 'truevector' / 'models' / 'flicknet.onnx'};truevector/models",
    "--collect-binaries", "onnxruntime",
    "--hidden-import", "pystray._win32",
    # dev-only (model export / tests)
    "--exclude-module", "onnx",
    "--exclude-module", "sympy",
    "--exclude-module", "pytest",
])
shutil.rmtree(work, ignore_errors=True)
print(f"built {ROOT / 'dist' / 'TrueVector.exe'}")
