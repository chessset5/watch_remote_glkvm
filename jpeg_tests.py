from __future__ import annotations

import os
import time
from pathlib import Path

import cv2
import numpy as np
from dotenv import load_dotenv

load_dotenv()


def env_int(key: str, default: int) -> int:
    return int(os.getenv(key, str(default)).strip())


def open_capture(index: int, width: int, height: int) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open capture device {index}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def grab_frame(cap: cv2.VideoCapture, warmup_reads: int = 3) -> np.ndarray:
    frame: np.ndarray | None = None
    for _ in range(warmup_reads):
        ok, candidate = cap.read()
        if ok and candidate is not None:
            frame = candidate
        time.sleep(0.05)
    if frame is None:
        raise RuntimeError("Failed to capture a frame from the device.")
    return frame


def encode_jpeg(frame: np.ndarray, quality: int) -> bytes:
    params: list[int] = [cv2.IMWRITE_JPEG_QUALITY, quality]
    if hasattr(cv2, "IMWRITE_JPEG_OPTIMIZE"):
        params.extend([cv2.IMWRITE_JPEG_OPTIMIZE, 1])
    if hasattr(cv2, "IMWRITE_JPEG_PROGRESSIVE"):
        params.extend([cv2.IMWRITE_JPEG_PROGRESSIVE, 1])

    ok, buf = cv2.imencode(".jpg", frame, params)
    if not ok:
        raise RuntimeError(f"Failed to encode JPEG at quality={quality}")
    return buf.tobytes()


def main() -> None:
    device_index = env_int("CAPTURE_DEVICE_INDEX", 0)
    width = env_int("FRAME_WIDTH", 1920)
    height = env_int("FRAME_HEIGHT", 1080)

    debug_dir = Path(os.getenv("DEBUG_CAPTURE_DIR", "./debug-capture"))
    out_dir = debug_dir / "jpegs_ouputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    cap = open_capture(device_index, width, height)
    try:
        frame = grab_frame(cap)
    finally:
        cap.release()

    h, w = frame.shape[:2]
    if (w, h) != (width, height):
        frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)

    raw_png = out_dir / "source.png"
    cv2.imwrite(str(raw_png), frame)
    print(f"Captured {width}x{height} -> {raw_png}")

    for quality in range(1, 101, 1):
        jpeg_bytes = encode_jpeg(frame, quality)
        out_path = out_dir / f"{quality:03d}.jpg"
        out_path.write_bytes(jpeg_bytes)
        size_bytes = len(jpeg_bytes)
        print(
            f"{out_path.name}: {size_bytes:>9,} bytes ({size_bytes / 1024:>7.1f} KiB)"
        )
    size_bytes = len(raw_png.read_bytes())
    print(f"{raw_png.name}: {size_bytes:>9,} bytes ({size_bytes / 1024:>7.1f} KiB)")


if __name__ == "__main__":
    main()
