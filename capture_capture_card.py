import os
import time
from datetime import datetime
from pathlib import Path

import cv2
from dotenv import load_dotenv

load_dotenv()


def open_capture(index: int, width: int, height: int) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video capture device {index}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def main() -> None:
    device_index = int(os.getenv("CAPTURE_DEVICE_INDEX", "0"))
    out_dir = Path(os.getenv("OUT_DIR", "./captures"))
    interval_sec = float(os.getenv("REPEAT_INTERVAL_SEC", "1.0"))
    width = int(os.getenv("FRAME_WIDTH", "1920"))
    height = int(os.getenv("FRAME_HEIGHT", "1080"))

    out_dir.mkdir(parents=True, exist_ok=True)
    cap = open_capture(device_index, width, height)

    next_tick = time.monotonic()
    print(
        f"Capturing from device {device_index} every {interval_sec}s (Ctrl+C to stop)..."
    )
    try:
        while True:
            now = time.monotonic()
            if now < next_tick:
                time.sleep(next_tick - now)
            next_tick += interval_sec

            ok, frame = cap.read()
            if not ok or frame is None:
                print("Frame grab failed; reopening device...")
                cap.release()
                time.sleep(1.0)
                cap = open_capture(device_index, width, height)
                continue

            ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
            out_path = out_dir / f"frame_{ts}.png"
            cv2.imwrite(str(out_path), frame)
            print(f"Saved {out_path}")
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        cap.release()


if __name__ == "__main__":
    main()
