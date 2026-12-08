"""FlickNet inference on the best available accelerator: NPU > GPU > CPU.

Device discovery uses ONNX Runtime's EP device API (``get_ep_devices``), which reports NPUs exposed
by installed execution providers (QNN on Snapdragon, OpenVINO on Intel Core Ultra, VitisAI on Ryzen AI,
DirectML adapters). Legacy provider names are tried when an NPU EP doesn't register EP devices.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from .trajectory import N_FEAT

MODEL_PATH = Path(__file__).resolve().parent / "models" / "flicknet.onnx"
_RANK = {"NPU": 0, "GPU": 1, "CPU": 2}

# provider name -> options selecting its NPU target
_LEGACY_NPU = [
    ("QNNExecutionProvider", {"backend_path": "QnnHtp.dll"}),
    ("OpenVINOExecutionProvider", {"device_type": "NPU"}),
    ("VitisAIExecutionProvider", {}),
]


class FlickNet:
    def __init__(self, path: Path = MODEL_PATH, prefer: str = "auto"):
        import onnxruntime as ort

        self._ort = ort
        self._bytes = Path(path).read_bytes()
        self.session = None
        self.kind = "CPU"
        self.device = "CPU"
        errors = []
        for kind, label, make in self._candidates(prefer):
            try:
                sess = make()
                sess.run(None, {"x": np.zeros((1, N_FEAT), np.float32)})
            except Exception as e:  # EP present but unusable on this machine: try the next one
                errors.append(f"{label}: {e}")
                continue
            self.session, self.kind, self.device = sess, kind, label
            break
        if self.session is None:
            raise RuntimeError("No ONNX Runtime device usable:\n" + "\n".join(errors))
        self.input = self.session.get_inputs()[0].name

    @property
    def label(self) -> str:
        return f"{self.kind} · {self.device}"

    def _options(self):
        so = self._ort.SessionOptions()
        so.log_severity_level = 3
        return so

    def _candidates(self, prefer: str):
        ort = self._ort
        out = []
        available = ort.get_available_providers()
        for name, opts in _LEGACY_NPU:
            if name in available:
                out.append(("NPU", f"{name}",
                            lambda n=name, o=opts: ort.InferenceSession(self._bytes, self._options(), providers=[(n, o)])))
        if hasattr(ort, "get_ep_devices"):
            for dev in ort.get_ep_devices():
                kind = str(dev.device.type).rsplit(".", 1)[-1]
                if kind not in _RANK:
                    continue
                desc = dev.device.metadata.get("Description", dev.device.vendor) if dev.device.metadata else dev.device.vendor

                def make(d=dev):
                    so = self._options()
                    so.add_provider_for_devices([d], {})
                    return ort.InferenceSession(self._bytes, so)

                out.append((kind, f"{desc} ({dev.ep_name})", make))
        else:
            if "DmlExecutionProvider" in available:
                out.append(("GPU", "DirectML", lambda: ort.InferenceSession(
                    self._bytes, self._options(), providers=["DmlExecutionProvider"])))
        out.append(("CPU", "CPUExecutionProvider", lambda: ort.InferenceSession(
            self._bytes, self._options(), providers=["CPUExecutionProvider"])))
        out.sort(key=lambda c: _RANK[c[0]])
        if prefer != "auto":
            out.sort(key=lambda c: c[0] != prefer.upper())
        return out

    def predict(self, X: np.ndarray) -> np.ndarray:
        """(N, N_FEAT) -> (N, 2): primary endpoint (gain along reference, perpendicular error)."""
        if len(X) == 0:
            return np.zeros((0, 2), np.float32)
        return self.session.run(None, {self.input: np.ascontiguousarray(X, dtype=np.float32)})[0]


def load(log=print) -> FlickNet | None:
    try:
        net = FlickNet()
        log(f"FlickNet running on {net.label}")
        return net
    except Exception as e:
        print(f"FlickNet unavailable: {e}", file=sys.stderr)
        return None
