"""
FLIR Boson Thermal Camera Wrapper with Telemetry Support

This module provides a wrapper class for FLIR Boson thermal cameras that extends
the base ThreadedBoson class with telemetry logging capabilities.
"""

import cv2
import time
import logging
import numpy as np
from typing import Optional, Tuple, Union

from flirpy.camera.threadedboson import ThreadedBoson

logger = logging.getLogger(__name__)


# Number of V4L2 capture buffers. Frames arriving while all buffers are full are
# lost, so this is how long the capture thread can stall without dropping
# (~165 ms at 60fps). OpenCV's V4L2 backend accepts at most 10.
CAPTURE_BUFFER_SIZE = 10


class BosonWithTelemetry(ThreadedBoson):
    """
    Enhanced FLIR Boson camera wrapper with telemetry logging support.
    
    This class extends ThreadedBoson to provide additional functionality for:
    - Logging thermal frames and timestamps
    - Extracting telemetry data from camera frames
    - Synchronized timestamp management
    
    Attributes:
        logged_images (list): List of captured thermal frames (only populated
            when start_logging() was called without max_frames; otherwise use
            the logged_frames_array/logged_tstamps_array/frame_count properties,
            which work either way)
        logged_tstamps (list): List of corresponding timestamps (see above)
        enable_logging (bool): Flag to control data logging
        timestamp_offset (float): Offset between system and camera timestamps
        pixel_format (str): 'raw' (16-bit pre-AGC, Y16) or '8bit' (8-bit AGC, NV12)
        has_telemetry (bool): Whether the camera is configured to prepend the
            2-row telemetry header to each frame. This is a camera-firmware
            setting (set externally, e.g. via FLIR's config tool) that this
            class cannot change. By default it's auto-detected on connect
            (see has_telemetry constructor arg); once connected this always
            reflects the camera's actual, resolved state, never "auto".
    """
    def __init__(self, device: Optional[int] = None, port: Optional[str] = None,
                 baudrate: int = 921600, loglevel: int = logging.WARNING,
                 pixel_format: str = "raw", has_telemetry: Union[bool, str] = "auto"):
        """
        Initialize the Boson camera with telemetry support.

        Args:
            device: Camera device index (default: None for auto-detection)
            port: Serial port for communication (default: None)
            baudrate: Serial communication baud rate (default: 921600)
            loglevel: Logging level (default: logging.WARNING)
            pixel_format: 'raw' for 16-bit pre-AGC data (default), or '8bit' for
                8-bit AGC data. Frame-counter telemetry is only decoded in 'raw'
                mode with telemetry present (see parse_telemetry); '8bit'
                frames carry the 2 telemetry rows (when present) but they're
                saved undecoded.
            has_telemetry: Whether the camera is actually configured to embed
                the 2-row telemetry header. One of True, False, or "auto"
                (default). "auto" requests the 514-row (with-telemetry) frame
                height and, right after connecting, checks what the camera
                actually delivers: 514 rows confirms telemetry is present,
                512 rows means it's off, and has_telemetry is set accordingly
                — see _resolve_frame_shape(). Pass True/False explicitly to
                assert a specific mode instead; a camera that doesn't match it
                then raises immediately rather than being silently adapted to.
                Without telemetry there's no camera-side frame counter or
                camera timestamp, so drop detection is disabled
                (dropped_frame_count stays -1) and recording falls back to a
                software frame counter and timestamp_offset=0.0 (per-frame
                timestamps are always software `time.time()` values
                regardless of this setting).
        """
        if pixel_format not in ("raw", "8bit"):
            raise ValueError(f"pixel_format must be 'raw' or '8bit', got {pixel_format!r}")
        self.pixel_format = pixel_format

        if isinstance(has_telemetry, bool):
            self._telemetry_auto = False
            self.has_telemetry = has_telemetry
        elif has_telemetry == "auto":
            self._telemetry_auto = True
            self.has_telemetry = True  # optimistic guess; _resolve_frame_shape() confirms it
        else:
            raise ValueError(f"has_telemetry must be True, False, or 'auto', got {has_telemetry!r}")

        self._expected_rows = 514 if self.has_telemetry else 512
        # Only raw (Y16) mode with a real telemetry header has a decodable
        # camera-side frame counter/timestamp (8-bit NV12 telemetry uses a
        # different bit layout that this driver doesn't decode, see above).
        self._decode_telemetry = pixel_format == "raw" and self.has_telemetry

        super().__init__(device=device, port=port, baudrate=baudrate, loglevel=loglevel)

        self.configure()
        self.start()

        # Initialize logging attributes
        self.logged_images = []
        self.logged_tstamps = []
        self.enable_logging = False
        self.downsample_factor = 1 # No downsampling by default

        # Preallocated-buffer state (see start_logging's max_frames arg)
        self._preallocated = False
        self._frames_buf: Optional[np.ndarray] = None
        self._tstamps_buf: Optional[np.ndarray] = None
        self._frame_write_idx = 0

        # Dropped-frame tracking (only available when self._decode_telemetry, see post_cap_hook)
        self.last_frame_counter: Optional[int] = None
        self.dropped_frame_count = 0
        self.frame_counter = 0

    def set_downsample_factor(self, factor: int) -> None:
        """
        Set the downsample factor for captured frames.
        
        Args:
            factor: Downsample factor (must be >= 1)
        """
        if factor < 1:
            raise ValueError("Downsample factor must be >= 1")
        self.downsample_factor = factor

    def __del__(self):
        """Cleanup resources when object is destroyed."""
        self.stop()
        self.camera.close()
    
    def stop_logging(self) -> None:
        """Stop logging thermal frames and timestamps."""
        self.enable_logging = False

    def start_logging(self, max_frames: Optional[int] = None) -> None:
        """
        Start logging thermal frames and timestamps.

        Args:
            max_frames: If given, preallocate a fixed-size buffer for this
                many frames instead of growing a Python list of per-frame
                arrays. Converting a list of many large arrays into a single
                ndarray at save time (`np.array(list_of_arrays)`) needs to
                hold the list *and* a freshly allocated copy of the same
                size in memory at once — for long/high-fps recordings that
                can momentarily double peak memory and fail to allocate even
                though the data itself fit in RAM during capture. Pass an
                upper-bound frame count (e.g. from expected duration * fps)
                to avoid that; actual frame count may be lower; if it's
                exceeded, the buffer grows (doubling) as a safety net, at
                the cost of a similar one-off copy.
        """
        self.last_frame_counter = None
        # -1 is a sentinel for "not tracked" (plain int, so it round-trips
        # through np.savez/np.load without needing allow_pickle=True).
        self.dropped_frame_count = 0 if self._decode_telemetry else -1
        self.frame_counter = 0
        self._frame_write_idx = 0

        if max_frames is not None:
            channels = 3 if self.pixel_format == "8bit" else 1
            dtype = np.uint8 if self.pixel_format == "8bit" else np.uint16
            self._frames_buf = np.empty((max_frames, self._expected_rows, 640, channels), dtype=dtype)
            self._tstamps_buf = np.empty(max_frames, dtype=np.float64)
            self._preallocated = True
            logger.info(
                f"Preallocated frame buffer for {max_frames} frames "
                f"({self._frames_buf.nbytes / (1024 ** 2):.0f} MiB)"
            )
        else:
            self.logged_images = []
            self.logged_tstamps = []
            self._preallocated = False

        self.enable_logging = True
        self.add_post_callback(self.post_cap_hook)

    def post_cap_hook(self, image: np.ndarray) -> None:
        """
        Callback function executed after each frame capture.

        Args:
            image: Captured thermal image array
        """
        if not self.enable_logging:
            return

        if self._decode_telemetry:
            frame_counter, _ = self.parse_telemetry(image[:2, :, 0])
            self._check_dropped_frames(frame_counter)
        else:
            # No decodable camera-side frame counter, either because the
            # telemetry header isn't decoded for this pixel_format (8-bit) or
            # because the camera has no telemetry header at all; fall back to
            # a simple per-callback counter.
            frame_counter = self.frame_counter
            self.frame_counter += 1

        if self.downsample_factor > 1 and frame_counter % self.downsample_factor != 0:
            return  # Skip this frame based on downsample factor

        timestamp = time.time()
        if self._preallocated:
            if self._frame_write_idx >= self._frames_buf.shape[0]:
                self._grow_buffers()
            self._frames_buf[self._frame_write_idx] = image
            self._tstamps_buf[self._frame_write_idx] = timestamp
            self._frame_write_idx += 1
        else:
            self.logged_images.append(image)
            self.logged_tstamps.append(timestamp)

    def _grow_buffers(self) -> None:
        """
        Double the preallocated frame/timestamp buffers when start_logging's
        max_frames estimate turns out too small. This still needs a one-off
        copy of the filled portion (same cost start_logging's docstring
        warns about for the list-based fallback), but only if the estimate
        was wrong, rather than unconditionally on every recording.
        """
        old_capacity = self._frames_buf.shape[0]
        new_capacity = max(old_capacity * 2, old_capacity + 1)
        logger.warning(
            f"Preallocated frame buffer of {old_capacity} frames exceeded; "
            f"growing to {new_capacity}. Consider a larger --duration margin."
        )

        new_frames_buf = np.empty((new_capacity,) + self._frames_buf.shape[1:], dtype=self._frames_buf.dtype)
        new_frames_buf[:self._frame_write_idx] = self._frames_buf[:self._frame_write_idx]
        self._frames_buf = new_frames_buf

        new_tstamps_buf = np.empty(new_capacity, dtype=np.float64)
        new_tstamps_buf[:self._frame_write_idx] = self._tstamps_buf[:self._frame_write_idx]
        self._tstamps_buf = new_tstamps_buf

    @property
    def frame_count(self) -> int:
        """Number of frames captured by the current/last logging session."""
        return self._frame_write_idx if self._preallocated else len(self.logged_images)

    @property
    def logged_frames_array(self) -> np.ndarray:
        """Captured frames as a single ndarray, avoiding an extra full copy when preallocated."""
        if self._preallocated:
            return self._frames_buf[:self._frame_write_idx]
        return np.asarray(self.logged_images)

    @property
    def logged_tstamps_array(self) -> np.ndarray:
        """Captured timestamps as a single ndarray, avoiding an extra full copy when preallocated."""
        if self._preallocated:
            return self._tstamps_buf[:self._frame_write_idx]
        return np.asarray(self.logged_tstamps)

    def _check_dropped_frames(self, frame_counter: int) -> None:
        """
        Compare the camera's frame counter to the previous one and track any gap.

        The camera's frame counter increments once per native camera frame
        regardless of temporal downsampling, so a gap here means the driver
        missed frames rather than that they were intentionally skipped.

        Args:
            frame_counter: Frame counter parsed from the current frame's telemetry
        """
        if self.last_frame_counter is not None:
            gap = frame_counter - self.last_frame_counter - 1
            if gap > 0:
                self.dropped_frame_count += gap
                logger.warning(
                    f"Dropped {gap} frame(s): counter jumped from "
                    f"{self.last_frame_counter} to {frame_counter}"
                )
        self.last_frame_counter = frame_counter

    def compute_timestamp_offset(self) -> None:
        """
        Compute the offset between system time and camera timestamp.
        This ensures synchronized timestamps across different time sources.
        """
        # Discard queued frames first: a stale one would inflate the offset.
        for _ in range(CAPTURE_BUFFER_SIZE):
            self.camera.cap.grab()
        (_, latest_image), system_time = self.camera.cap.read(), time.time()
        _, cam_timestamp = self.parse_telemetry(latest_image[:2, :])
        self.timestamp_offset = system_time - cam_timestamp

    def configure(self) -> None:
        """
        Configure camera settings for optimal thermal imaging.

        Sets up:
        - Frame dimensions (640x514 with telemetry, 640x512 without, per
          self.has_telemetry)
        - Y16 (16-bit raw) or NV12 (8-bit AGC) format, per self.pixel_format
        - Buffer size and RGB conversion settings
        """
        fourcc = 'Y16 ' if self.pixel_format == "raw" else 'NV12'

        # Width/height must be set *before* FOURCC, and FOURCC before
        # CONVERT_RGB, or DirectShow negotiates the wrong format on Windows.
        self.camera.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.camera.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._expected_rows)
        self.camera.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
        self.camera.cap.set(cv2.CAP_PROP_CONVERT_RGB, 0)
        if not self.camera.cap.set(cv2.CAP_PROP_BUFFERSIZE, CAPTURE_BUFFER_SIZE):
            logger.warning(
                f"Camera backend did not accept a capture buffer size of "
                f"{CAPTURE_BUFFER_SIZE}; brief stalls may drop frames"
            )
        self.camera.cap.grab()

        self._resolve_frame_shape()

        if self._decode_telemetry:
            self.compute_timestamp_offset()
        else:
            # Either compute_timestamp_offset() has nothing to decode (no
            # telemetry header at all), or it relies on parse_telemetry()
            # reading Y16 words that NV12's 8-bit conversion doesn't preserve
            # (see class docstring) — either way there's no camera timestamp
            # to synchronize to, so fall back to system time only.
            self.timestamp_offset = 0.0

    def _resolve_frame_shape(self) -> None:
        """
        Confirm, or in "auto" mode detect, whether the camera is actually
        delivering the frame height `configure()` just requested.

        `cv2.VideoCapture.set()` doesn't reliably fail when DirectShow can't
        negotiate the requested resolution/format on Windows — it silently
        keeps whatever the camera was already streaming. In "auto" mode
        that's exactly the signal used to detect a missing telemetry header:
        we always request the 514-row (with-telemetry) height, and if the
        camera only delivers 512 rows, there's no telemetry, so
        has_telemetry/_expected_rows/_decode_telemetry are updated to match.
        In explicit mode (has_telemetry passed as True/False), any mismatch
        instead means the caller's assertion about the camera was wrong, so
        it's raised as an error rather than silently adapted to — otherwise
        it would only show up later as garbage frame counters/timestamps
        decoded from real image data, or image rows misaligned by the
        telemetry offset.
        """
        image = self._grab()
        expected_channels = 3 if self.pixel_format == "8bit" else 1
        rows, cols = image.shape[0], image.shape[1]

        if self._telemetry_auto:
            if cols != 640 or rows not in (512, 514) or image.shape[2] != expected_channels:
                raise RuntimeError(
                    f"Camera frame shape {image.shape} is neither a "
                    f"with-telemetry (514, 640, {expected_channels}) nor a "
                    f"no-telemetry (512, 640, {expected_channels}) frame for "
                    f"pixel_format={self.pixel_format!r}."
                )
            self.has_telemetry = rows == 514
            self._expected_rows = rows
            self._decode_telemetry = self.pixel_format == "raw" and self.has_telemetry
            logger.info(f"Auto-detected has_telemetry={self.has_telemetry} ({rows} rows)")
            return

        expected_shape = (self._expected_rows, 640, expected_channels)
        if image.shape != expected_shape:
            raise RuntimeError(
                f"Camera frame shape {image.shape} does not match the "
                f"requested {expected_shape} (pixel_format={self.pixel_format!r}, "
                f"has_telemetry={self.has_telemetry}). The camera's telemetry "
                "overlay setting likely doesn't match has_telemetry — check "
                "the camera's configuration, or pass has_telemetry=\"auto\" "
                "to detect it instead."
            )
    
    def get_next_image(self, hflip: bool = False) -> Tuple[np.ndarray, float, Optional[int], Optional[np.ndarray]]:
        """
        Get the next thermal image with telemetry data.

        Args:
            hflip: Whether to horizontally flip the image (default: False)

        Returns:
            Tuple containing:
            - image: Thermal image array (512x640)
            - timestamp: Synchronized timestamp, or software time.time() if
              there's no camera timestamp to synchronize to
            - frame_number: Camera frame counter, or None if not available
            - telemetry: Raw telemetry data array, or None if the camera has
              no telemetry header
        """
        latest_image = self.latest()

        if self.has_telemetry:
            telemetry = latest_image[:2, :, 0]
            image = latest_image[2:, :, 0]
        else:
            telemetry = None
            image = latest_image[:, :, 0]

        if self._decode_telemetry:
            frame_number, cam_timestamp = self.parse_telemetry(telemetry)
            timestamp = cam_timestamp + self.timestamp_offset
        else:
            frame_number = None
            timestamp = time.time()

        if hflip:
            image = cv2.flip(image, 1)
        return image, timestamp, frame_number, telemetry

    def parse_telemetry(self, telemetry: np.ndarray) -> Tuple[int, float]:
        """
        Parse telemetry data from the camera frame header.
        
        The telemetry data is embedded in the first two rows of each frame
        and contains frame counters and timestamps.
        
        Args:
            telemetry: Telemetry data array (2x640)
            
        Returns:
            Tuple containing:
            - frame_counter: Sequential frame number from camera
            - timestamp: Camera timestamp in seconds
        """
        frame_counter = int(telemetry[0, 42]) * 2**16 + int(telemetry[0, 43])
        timestamp_in_ms = int(telemetry[0, 140]) * 2**16 + int(telemetry[0, 141])
        timestamp = timestamp_in_ms / 1000.0
        return frame_counter, timestamp
    
    def _grab(self):
        image = self.camera.grab()
        if image.ndim == 2:  # raw (Y16) mode: (514, 640) -> (514, 640, 1)
            image = np.expand_dims(image, -1)
        return image  # 8bit (NV12) mode is already (514, 640, 3)

    

if __name__ == "__main__":
    """
    Demo script for live thermal camera visualization.

    Displays thermal camera feed with turbo colormap in real-time.
    Close the window (or Ctrl+C) to quit the application.
    """
    import matplotlib.pyplot as plt

    print("Starting thermal camera live view...")
    print("Close the window to quit")

    closed = {"flag": False}

    def on_close(event):
        closed["flag"] = True

    boson = None
    try:
        boson = BosonWithTelemetry()

        image, timestamp, frame_number, _ = boson.get_next_image(hflip=True)
        fig, ax = plt.subplots()
        fig.canvas.mpl_connect("close_event", on_close)
        im = ax.imshow(image, cmap="gray")
        title = ax.set_title(f"Timestamp: {timestamp:.3f}, Frame: {frame_number}")
        plt.show(block=False)

        while not closed["flag"]:
            image, timestamp, frame_number, _ = boson.get_next_image(hflip=True)
            im.set_data(image)
            im.set_clim(image.min(), image.max())
            title.set_text(f"Timestamp: {timestamp:.3f}, Frame: {frame_number}")
            fig.canvas.draw_idle()
            plt.pause(0.001)

    except Exception as e:
        print(f"\nError: {e}")
        print("Make sure the thermal camera is connected and accessible.")

    finally:
        if boson is not None:
            boson.stop()
        plt.close('all')
        print("Camera stopped and windows closed.")