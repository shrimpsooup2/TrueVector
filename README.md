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
- Raw Accel installed and its driver active (`writer.exe` next to `settings.json`) for mouse profiles
- Trackpad profiles: a Precision Touchpad; setting its speed needs Windows 11 24H2 or later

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

Each profile (per game, per mouse, …) has its own settings, target Raw Accel profile, data and
history. The *New*, *Duplicate*, *Rename* and *Delete* buttons next to the profile selector manage them.
Names are unique (case-insensitive). A new profile is one of three types:

| Type | Calibrates | Applies through |
| --- | --- | --- |
| Game · mouse | flicks in a 3D trainer at your in-game sensitivity | Raw Accel directional settings |
| Work · mouse | desktop pointing at your Windows pointer settings | Raw Accel directional settings |
| Work · trackpad | desktop pointing with the touchpad | Windows touchpad cursor speed only |

### Work mode (everyday desktop use)

Work profiles calibrate with the normal Windows cursor instead of a game camera: *Start calibration*
shows button-sized targets of different sizes and distances, and you point and click them with the
mouse or the trackpad. Movements are measured in cursor pixels, so Windows pointer speed, *Enhance pointer
precision* and the touchpad's speed curve are all part of what is measured. Movements stopped by a
screen edge or disturbed by another pointing device are discarded.

Work · mouse profiles are fitted and applied to Raw Accel exactly like game profiles.

Trackpad profiles measure your directional bias the same way and show it, but Raw Accel can't see
Precision Touchpad input and Windows has one touchpad speed for every direction. So only the overall
speed is corrected: TrueVector suggests a touchpad cursor speed (1–20) that brings your first stroke to
just short of the target, at most one step (or ×1.25) per change, measured again at each new speed.
*Apply suggested speed* sets it; *Restore Windows speed* puts back the speed you had before.

### Switching modes

Switching is manual. Pick a profile in the window's profile selector, or right-click the tray icon:
*Mouse profile* switches the active mouse profile (game or work) and applies its Raw Accel settings,
*Trackpad profile* switches the active trackpad profile or turns trackpad learning *Off* (the touchpad
speed is left as it is). One mouse and one trackpad profile are active at a time, and everyday learning
feeds each device's movements to its own active profile.

### Everyday learning

With *Learn from everyday clicks* on, TrueVector reads raw mouse and touchpad input in the background
and keeps clean aimed movements that end in a left click (from rest, 0.12–1.6 s, mostly straight; up
to 2.5 s with finger lifts on a trackpad). Only movement vectors are stored: no window titles, screen
positions or keystrokes. Learning pauses during calibration.

With *Auto-apply small corrections* on, after at least 100 new movements (and at most every 20
minutes, only while the pointer is idle) the profile is refit and Raw Accel is nudged toward the fit in
small steps (≤3 % per ratio, ≤1° rotation per step); trackpad profiles move the touchpad speed one
suggestion step.

### Command line

```
TrueVector.exe info                         # accelerator, Raw Accel folder, touchpad, profiles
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
- Trackpads get no directional correction (see Work mode). The touchpad speed curve is undocumented,
  so speed suggestions converge over a few measure-and-step rounds rather than in one jump.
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
