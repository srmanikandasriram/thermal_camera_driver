"""
Thermal Camera Recording Script

Records thermal video data from one or more FLIR Boson cameras, with optional
compression and configurable duration.

Usage:
    # Single camera, auto-detected
    python record_thermal_video.py --output recording.npz --duration 30

    # Multiple cameras, explicit device/port
    python record_thermal_video.py --camera 1:COM4 --camera 2:COM6 \\
        --output dual_recording.npz --duration 60 --compress

    # Mixed pixel formats: camera 1 in 8-bit AGC, camera 2 in raw 16-bit (default)
    python record_thermal_video.py --camera 1:COM4:8bit --camera 2:COM6:raw \\
        --output mixed_recording.npz --duration 60

    # Whether each camera has a telemetry header is auto-detected by default;
    # force it explicitly with "telemetry" / "no-telemetry" if needed
    python record_thermal_video.py --camera 1:COM4:no-telemetry \\
        --output no_telemetry_recording.npz --duration 60
"""

import sys
import argparse
import math
import time
from typing import List, Optional, Tuple, Union
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

from wrapper_boson import BosonWithTelemetry

# Boson's nominal max frame rate; used as an upper-bound estimate for
# preallocating each camera's frame buffer (see estimate_max_frames).
NOMINAL_MAX_FPS = 60


def estimate_max_frames(duration: int, downsample: int) -> Optional[int]:
    """
    Estimate an upper bound on the number of frames a fixed-duration
    recording will store, for BosonWithTelemetry.start_logging's max_frames.

    Padded generously (10% + 5 seconds) above the nominal frame rate to
    absorb clock drift and the recording loop's own polling granularity,
    while still comfortably avoiding the ~2x peak-memory spike that
    converting an unbounded, growing list of frames into a single array
    would cause for long/high-fps recordings (see start_logging).

    Args:
        duration: Requested recording duration in seconds, or <= 0 for
            manual stop
        downsample: Temporal downsample factor

    Returns:
        Estimated max frame count, or None if duration is manual (<=0),
        since there's no bound to estimate in that case
    """
    if duration <= 0:
        return None
    native_frames = (duration + 5) * NOMINAL_MAX_FPS * 1.1
    return math.ceil(native_frames / downsample)


def parse_camera_spec(spec: str) -> Tuple[int, Optional[str], str, Union[bool, str]]:
    """
    Parse a "--camera" value of the form "DEVICE[:PORT][:FORMAT][:TELEMETRY]",
    where FORMAT and TELEMETRY modifiers may appear in either order.

    Args:
        spec: Raw command line value, e.g. "0", "1:COM4", "1:COM4:8bit", or
            "1:COM4:no-telemetry"

    Returns:
        Tuple of (device index, port or None, pixel format: "raw" or "8bit",
        has_telemetry: "auto" by default, or True/False if the "telemetry" /
        "no-telemetry" modifier was given explicitly)
    """
    parts = spec.split(":")
    pixel_format = "raw"
    has_telemetry: Union[bool, str] = "auto"
    modifiers = {"raw", "8bit", "telemetry", "no-telemetry"}
    while parts and parts[-1].lower() in modifiers:
        token = parts.pop().lower()
        if token in ("raw", "8bit"):
            pixel_format = token
        else:
            has_telemetry = token == "telemetry"

    if len(parts) == 1:
        device_str, port = parts[0], None
    elif len(parts) == 2:
        device_str, port = parts
    else:
        raise ValueError(f"Invalid --camera spec: {spec!r}")

    return int(device_str), port, pixel_format, has_telemetry


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Record thermal video from one or more FLIR Boson cameras.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Record 30 seconds from an auto-detected single camera
    python record_thermal_video.py --output thermal_data.npz --duration 30

    # Record with compression
    python record_thermal_video.py --output compressed_data.npz --duration 60 --compress

    # Record from two cameras (device 1 on COM4, device 2 on COM6)
    python record_thermal_video.py --camera 1:COM4 --camera 2:COM6 \\
        --output dual_recording.npz --duration 120

    # Camera 1 in 8-bit AGC mode, camera 2 in raw 16-bit mode
    python record_thermal_video.py --camera 1:COM4:8bit --camera 2:COM6:raw \\
        --output mixed_recording.npz --duration 60

    # Whether each camera has a telemetry header is auto-detected by default;
    # force it explicitly with "telemetry" / "no-telemetry" if needed
    python record_thermal_video.py --camera 1:COM4:no-telemetry \\
        --output no_telemetry_recording.npz --duration 60
        """
    )
    parser.add_argument('--camera', action='append', dest='cameras', default=None,
                       help='Camera as DEVICE, optionally followed by :PORT and/or '
                            'modifiers (repeatable), e.g. "1:COM4:8bit:no-telemetry". '
                            'FORMAT modifier is "raw" (16-bit pre-AGC, default) or '
                            '"8bit" (8-bit AGC; telemetry rows are saved but not '
                            'decoded, see README). TELEMETRY modifier is "telemetry" '
                            'or "no-telemetry" to force whether the camera has a '
                            'telemetry header, instead of auto-detecting it (the '
                            'default) by checking whether frames come back as '
                            '640x514 or 640x512 (see README). Without telemetry, '
                            'drop detection is disabled and only software timestamps '
                            'are used. If omitted, a single auto-detected camera is '
                            'used in raw mode.')
    parser.add_argument('--output', type=str, required=True,
                       help='Output file path (will create directories if needed)')
    parser.add_argument('--duration', type=int, default=10,
                       help='Duration of recording in seconds, -1 for manual stop (default: 10)')
    parser.add_argument('--downsample', type=int, default=1,
                       help='Temporal downsample factor for frames (default: 1, no downsampling)')
    parser.add_argument('--compress', action='store_true',
                       help='Compress output using zstandard compression')
    parser.add_argument('--disable-auto-ffc', action='store_true',
                       help='Disable automatic FFC for the recording session')
    parser.add_argument('--force-ffc-at-init', action='store_true',
                       help='Force FFC at initialization')
    parser.add_argument('--leave-ffc-disabled', action='store_true',
                       help='Leave FFC disabled after recording')
    return parser.parse_args()


def initialize_cameras(camera_specs: List[str], disable_auto_ffc: bool,
                      force_ffc_at_init: bool) -> List[BosonWithTelemetry]:
    """
    Initialize and configure one or more thermal cameras.

    Args:
        camera_specs: Raw "--camera" values, or empty for a single auto-detected camera
        disable_auto_ffc: Whether to disable automatic FFC during recording
        force_ffc_at_init: Whether to force FFC at initialization

    Returns:
        List of configured camera objects

    Raises:
        RuntimeError: If any camera fails to initialize
    """
    specs = [parse_camera_spec(s) for s in camera_specs] if camera_specs else [(None, None, "raw", "auto")]
    cameras: List[BosonWithTelemetry] = []

    try:
        for i, (device, port, pixel_format, has_telemetry) in enumerate(specs):
            print(f"Connecting to thermal camera {i} (device={device}, port={port}, "
                  f"pixel_format={pixel_format}, has_telemetry={has_telemetry})...")
            camera = BosonWithTelemetry(device=device, port=port, pixel_format=pixel_format,
                                       has_telemetry=has_telemetry)
            cameras.append(camera)
            print(f"Camera {i} connected successfully.")

        if force_ffc_at_init:
            for camera in cameras:
                camera.camera.do_ffc()
            time.sleep(1)  # Allow FFC to complete
            print("Forced FFC performed at initialization.")

        if disable_auto_ffc:
            for camera in cameras:
                camera.camera.set_ffc_manual()

        return cameras

    except Exception as e:
        print(f"Failed to connect to thermal camera(s): {e}")
        print("Please check:")
        print("- Camera(s) are properly connected via USB")
        print("- Camera drivers are installed")
        print("- No other applications are using the camera(s)")
        for camera in cameras:
            camera.stop()
            camera.close()
        raise RuntimeError("Camera initialization failed") from e


def record_thermal_data(cameras: List[BosonWithTelemetry], duration: int, downsample: int) -> bool:
    """
    Record synchronized thermal data from all cameras.

    Args:
        cameras: Initialized camera objects
        duration: Recording duration in seconds (-1 for manual stop)
        downsample: Temporal downsample factor for frames

    Returns:
        True if recording completed successfully, False if cancelled by user
    """
    print(f"\nPreparing to record from {len(cameras)} camera(s)...")
    if duration > 0:
        print(f"Duration: {duration} seconds")
    else:
        print("Duration: Until manually stopped")

    print("Press Enter to start recording, or 'q' to cancel...")
    user_input = input().strip().lower()
    if user_input == 'q':
        print("Recording cancelled by user.")
        return False

    for camera in cameras:
        camera.set_downsample_factor(downsample)

    # Small placeholder figure used purely to detect a keypress to stop early.
    # Created *before* start_logging() so its window-setup cost (a few hundred
    # ms of GIL-heavy work) doesn't compete with the capture thread right at
    # the start of the logging window and show up as spurious dropped frames.
    fig = plt.figure(figsize=(1, 1))
    plt.axis('off')
    plt.title('Recording... press any key to stop')
    plt.show(block=False)
    plt.pause(0.001)

    target_duration = duration if duration > 0 else float('inf')
    print("Recording started. Press any key in the popup window to stop early...")

    start_time = time.time()
    max_frames = estimate_max_frames(duration, downsample)
    for camera in cameras:
        camera.start_logging(max_frames=max_frames)

    try:
        with tqdm(total=duration if duration > 0 else None, desc="Recording", unit="s") as pbar:
            while time.time() - start_time < target_duration:
                elapsed = time.time() - start_time
                if duration > 0:
                    pbar.update(elapsed - pbar.n)
                else:
                    pbar.update(elapsed - pbar.n if pbar.n < elapsed else 0)

                if plt.waitforbuttonpress(timeout=0.1):
                    print("\nRecording stopped early by user.")
                    break

        return True

    except KeyboardInterrupt:
        print("\nRecording interrupted by user.")
        return True  # Still save partial data

    finally:
        for camera in cameras:
            camera.stop_logging()
        plt.close(fig)


def save_data(cameras: List[BosonWithTelemetry], output_file: str, compress: bool) -> None:
    """
    Save recorded thermal data to file.

    Args:
        cameras: Camera objects containing recorded data
        output_file: Output file path
        compress: Whether to compress the data
    """
    print("Processing and saving data...")

    def dropped_str(count: int) -> str:
        return "not tracked (8bit mode and/or no telemetry)" if count < 0 else f"{count} dropped"

    # camera.logged_frames_array/logged_tstamps_array are already ndarrays
    # (a zero-copy view when the buffer was preallocated) rather than
    # Python lists, so there's no np.array(...) conversion here that would
    # momentarily need a second full-size copy in memory (see
    # BosonWithTelemetry.start_logging).
    arrays = {}
    if len(cameras) == 1:
        camera = cameras[0]
        arrays['raw_thr_frames'] = camera.logged_frames_array
        arrays['raw_thr_tstamps'] = camera.logged_tstamps_array
        arrays['thr_cam_timestamp_offset'] = camera.timestamp_offset
        arrays['dropped_frame_count'] = camera.dropped_frame_count
        print(f"Captured {camera.frame_count} frames "
              f"({dropped_str(camera.dropped_frame_count)})")
    else:
        for i, camera in enumerate(cameras):
            arrays[f'raw_thr_frames_{i}'] = camera.logged_frames_array
            arrays[f'raw_thr_tstamps_{i}'] = camera.logged_tstamps_array
            arrays[f'thr_cam_timestamp_offset_{i}'] = camera.timestamp_offset
            arrays[f'dropped_frame_count_{i}'] = camera.dropped_frame_count
            print(f"Camera {i} captured {camera.frame_count} frames "
                  f"({dropped_str(camera.dropped_frame_count)})")

    np.savez(output_file, **arrays)
    print(f"Data saved to: {output_file}")

    if compress:
        import subprocess
        compressed_file = output_file + ".zst"
        print("Compressing with zstd...")
        try:
            subprocess.run(["zstd", "-f", output_file, "-o", compressed_file], check=True)
            print(f"Compressed file saved to: {compressed_file}")
            output_file = compressed_file
            Path(output_file[:-4]).unlink(missing_ok=True)
        except subprocess.CalledProcessError as e:
            print(f"Warning: Compression failed: {e}")
        except FileNotFoundError:
            print("Warning: zstd command not found. Install zstd to enable compression.")

    file_size = Path(output_file).stat().st_size / (1024 * 1024)  # MB
    print(f"File size: {file_size:.1f} MB")


def cleanup_cameras(cameras: List[BosonWithTelemetry], leave_ffc_disabled: bool = False) -> None:
    """
    Properly cleanup camera resources.

    Args:
        cameras: Camera objects to cleanup
        leave_ffc_disabled: Whether to leave FFC disabled after recording
    """
    for i, camera in enumerate(cameras):
        try:
            if not leave_ffc_disabled:
                camera.camera.set_ffc_auto()
                print(f"Camera {i} FFC reset to automatic mode.")
            camera.stop()
            camera.close()
            print(f"Camera {i} resources cleaned up.")
        except Exception as e:
            print(f"Warning: Error during camera {i} cleanup: {e}")


def main() -> None:
    """Main function to orchestrate the recording process."""
    args = parse_args()

    if args.downsample < 1:
        print("Error: Downsample factor must be >= 1")
        sys.exit(1)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_file = str(output_path)

    cameras: List[BosonWithTelemetry] = []
    try:
        cameras = initialize_cameras(args.cameras, args.disable_auto_ffc, args.force_ffc_at_init)

        if record_thermal_data(cameras, args.duration, args.downsample):
            save_data(cameras, output_file, args.compress)
            print("Recording completed successfully!")
        else:
            print("Recording was cancelled.")

    except Exception as e:
        print(f"Unexpected error: {e}")
        sys.exit(1)

    finally:
        cleanup_cameras(cameras, args.leave_ffc_disabled)
        plt.close('all')


if __name__ == "__main__":
    main()
