# Thermal Camera Driver

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A thin wrapper around [flirpy](https://github.com/LJMUAstroecology/flirpy)'s `ThreadedBoson` class for recording and previewing thermal video from FLIR Boson cameras, with telemetry (frame counter, timestamp) extraction. Main purpose is to record 60fps data from one or more cameras with minimal frame drop. 

## Installation

```bash
pip install -r requirements.txt
```

FLIR Boson camera(s) must be connected via USB and recognized by the OS (drivers installed separately if needed).

## Usage

### Discovering cameras

```bash
python discover_cameras.py
```

Lists active serial (COM) ports and video devices, flags any that match the FLIR Boson's USB vendor/product ID, and — on Linux — prints ready-to-use `--camera DEVICE:PORT` pairings along with each camera's USB root hub and port.

If you're recording from **multiple cameras**, check that pairing output and confirm the cameras are on different root hubs (a different `hub: usbN` value each). A single USB3 root hub cannot reliably sustain more than one Boson streaming at 60fps — cameras sharing a hub will drop frames. If two cameras share a hub, move one to a port on a different physical USB controller and re-run `discover_cameras.py` to confirm.

### Live view

```bash
python wrapper_boson.py
```

Opens a window showing the live thermal feed in grayscale. Close the window (or Ctrl+C) to quit.

### Recording

Single camera, auto-detected:

```bash
python record_thermal_video.py --output recording.npz --duration 30
```

Multiple cameras, explicit device index and serial port (`DEVICE` optionally followed by `:PORT` and/or modifiers, repeatable — use `discover_cameras.py` to find the device/port values):

```bash
python record_thermal_video.py --camera 1:COM4 --camera 2:COM6 \
    --output dual_recording.npz --duration 60 --compress
```

Each camera can independently use a pixel-format modifier of `raw` (16-bit pre-AGC, default) or `8bit` (8-bit AGC):

```bash
python record_thermal_video.py --camera 1:COM4:8bit --camera 2:COM6:raw \
    --output mixed_recording.npz --duration 60
```

Whether a camera's telemetry overlay is on (640x514 frames) or off (640x512, a firmware-level setting) is auto-detected on connect by default — no flag needed. To force a specific assumption instead (and get a hard error if the camera doesn't match it, rather than silent auto-adaptation), add a `telemetry` or `no-telemetry` modifier:

```bash
python record_thermal_video.py --camera 1:COM4:no-telemetry \
    --output no_telemetry_recording.npz --duration 60
```

Modifiers can be combined (e.g. `1:COM4:8bit:no-telemetry`) and appear in either order.

Key flags:
- `--duration`: seconds to record, or `-1` to stop manually (default: 10)
- `--downsample`: temporal downsample factor (default: 1)
- `--compress`: compress the output with zstandard
- `--disable-auto-ffc` / `--force-ffc-at-init` / `--leave-ffc-disabled`: flat-field correction control

During recording, a small window pops up — press any key in it to stop early, or Ctrl+C.

For a fixed `--duration`, each camera's frame buffer is preallocated upfront from an estimate based on duration/downsample (logged as "Preallocated frame buffer..."), rather than growing a list that gets converted to one big array at save time — that conversion needs the list *and* a fresh copy in memory at once, which for long/high-fps recordings can fail to allocate even though the data itself fit in RAM during capture. If actual frames exceed the estimate, the buffer grows automatically (logged as a warning); with manual-stop recording (`--duration -1`) there's no upfront estimate, so memory use is only bounded by available RAM.

### Previewing a recording

```bash
python preview_dataset.py path/to/recording.npz.zst
```

Browse frames with the slider or Left/Right arrow keys; see `python preview_dataset.py --help` for options (e.g. `--subtract-first-frame`).

## Data format

Recordings are saved as NumPy `.npz` archives (optionally zstandard-compressed to `.npz.zst`):

- Single camera: `raw_thr_frames`, `raw_thr_tstamps`, `thr_cam_timestamp_offset`, `dropped_frame_count`
- Multiple cameras: the same keys suffixed with `_0`, `_1`, ... per camera, in `--camera` order

In `raw` mode (default), each frame is 640x514 (16-bit), with the first 2 rows holding telemetry data (frame counter, camera timestamp) and the remaining 512 rows holding the thermal image. `dropped_frame_count` is the number of camera frames missed during logging, detected via gaps in the telemetry frame counter.

In `8bit` mode, each frame is 640x514x3 (8-bit, converted to BGR by OpenCV from the camera's NV12 output), still with 2 telemetry rows and 512 image rows. The telemetry row's encoding differs from `raw` mode (words are split across pixels) and isn't decoded by this driver — the rows are saved as-is. Frame-counter-based drop detection isn't available in this mode, so `dropped_frame_count` is `-1` ("not tracked") for 8-bit cameras.

Without telemetry (whether auto-detected or forced with the `no-telemetry` modifier), frames have no header rows at all — 640x512 (16-bit) in `raw` mode, 640x512x3 (8-bit) in `8bit` mode — and `preview_dataset.py` infers this from the frame height, so no separate flag is stored. Without a camera-side frame counter or timestamp, `dropped_frame_count` is `-1` ("not tracked") and `thr_cam_timestamp_offset` is `0.0`; per-frame timestamps (`raw_thr_tstamps`) are always software `time.time()` values regardless of telemetry, so recording quality without telemetry is otherwise unaffected.

## License

MIT — see [LICENSE](LICENSE). This applies to the code in this repository only.

This project depends on [flirpy](https://github.com/LJMUAstroecology/flirpy) (installed via `requirements.txt`, not bundled), which is separately MIT-licensed by Josh Veitch-Michaelis — see [flirpy's LICENSE.md](https://github.com/LJMUAstroecology/flirpy/blob/main/LICENSE.md) for its terms.
