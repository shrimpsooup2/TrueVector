# TrueVector

Per-user directional sensitivity calibration for Windows, in the spirit of Corsair PureVector, applied
through [Raw Accel](https://github.com/a1xd/rawaccel) so it works with any mouse.

Most people over- or undershoot flicks more in some directions than others (e.g. vertical flicks fall
short, leftward flicks overshoot). TrueVector measures where your *primary* (ballistic) flick lands in
each direction, fits a small directional correction, and writes it into a Raw Accel profile:

| Raw Accel setting | What TrueVector fits |
| --- | --- |
| Degrees of rotation | global rotation of your hand's frame |
| Y/X ratio | vertical vs horizontal gain |
| L/R ratio | left vs right gain |
| U/D ratio | up vs down gain |
| Output DPI | rescaled so the anchor direction keeps its feel |

## Requirements

- Windows 10/11 x64
- Raw Accel installed and its driver active (`writer.exe` next to `settings.json`)

## Usage

1. Run `TrueVector.exe`. It lives in the tray; closing the window hides it.
2. **Raw Accel**: press *Detect* (or *Browse…* to the Raw Accel folder) and pick the *Target profile*.
   The current settings of that profile are captured as the baseline.
3. **Calibration**: enter your mouse DPI and your in-game sensitivity as **cm/360** (measured with the
   current Raw Accel settings) and **horizontal FOV**. *From game sens…* converts a game's sensitivity
   value (CS2, Valorant, Overwatch 2, Apex, CoD) to cm/360 and fills in the FOV where the game fixes it.
   The trainer then moves exactly like that game, so its flicks are the same size as your in-game ones.
4. *Start calibration* opens a fullscreen trainer: flick to each target and click it. Esc ends early
   (finished trials are still saved).
5. The chart shows the reach of your primary flick per direction (1.0 = lands on target), before and
   after the predicted correction. *Apply suggested* writes it to Raw Accel (a backup of
   `settings.json` is made first); *Restore baseline* undoes it.

### Profiles

Each profile (per game, per mouse, …) has its own DPI, sensitivity, target Raw Accel profile, data and
history. The *New*, *Duplicate*, *Rename* and *Delete* buttons next to the profile selector manage them.
Names are unique (case-insensitive).

### Everyday learning

With *Learn from everyday clicks* on, TrueVector reads raw mouse input in the background and keeps
clean aimed movements that end in a left click (from rest, 0.12–1.6 s, mostly straight). Only movement
vectors are stored: no window titles, screen positions or keystrokes. Learning pauses during
calibration.

With *Auto-apply small corrections* on, after at least 100 new movements (and at most every 20
minutes, only while the mouse is idle) the profile is refit and Raw Accel is nudged toward the fit in
small steps (≤3 % per ratio, ≤1° rotation per step).

### Command line

```
TrueVector.exe info                         # accelerator, Raw Accel folder, profiles
TrueVector.exe calibrate --profile <slug> --out session.json.gz
```

Data lives in `%APPDATA%\TrueVector` (override with `TRUEVECTOR_HOME`).

## The model

FlickNet is a small MLP (ONNX) that reads a movement's full packet trajectory, normalized to direction,
amplitude and polling rate, and predicts where the primary submovement ended (gain along the target and
perpendicular error). It is trained on synthetic minimum-jerk submovement trajectories with corrective
submovements, tremor and real-mouse sampling:

| Validation MAE | gain | perpendicular |
| --- | --- | --- |
| FlickNet | 0.0210 | 0.0046 |
| Velocity-minimum heuristic | 0.2021 | 0.0171 |

If the model can't be loaded, the heuristic is used.

### NPU

Inference prefers an NPU, then a GPU, then the CPU, using ONNX Runtime's execution providers. The
packaged build ships `onnxruntime-directml`, which exposes DX12 GPUs and any NPU that registers with
ONNX Runtime's device discovery. Vendor NPU providers are used when installed in a source checkout:

- Snapdragon X (Hexagon NPU): `pip install onnxruntime-qnn`
- Intel Core Ultra (AI Boost NPU): `pip install onnxruntime-openvino`
- AMD Ryzen AI: Vitis AI execution provider (Ryzen AI software)

The device in use is shown in the status bar and by `TrueVector.exe info`.

## Limitations

- The correction is a global rotation plus four half-axis gains, as Raw Accel's directional settings
  allow. Finer per-angle shapes can't be expressed.
- Acceleration curves are left untouched and ignored by the fit. *By component* accel mode,
  anisotropic domain/range weights and angle snapping make the fit approximate (the app warns).
- The Raw Accel `writer.exe` integration supports the 1.6 and 1.7+ settings formats but was tested
  against a stand-in, not a live driver.

## Development

```
python -m venv .venv
.venv\Scripts\pip install -e .[dev]
.venv\Scripts\python -m pytest
.venv\Scripts\python -m truevector train-model      # regenerate truevector/models/flicknet.onnx
.venv\Scripts\python packaging\build_exe.py          # -> dist\TrueVector.exe
```
