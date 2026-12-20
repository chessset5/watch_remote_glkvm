import os
import time
from datetime import datetime
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import cv2
from dotenv import load_dotenv

load_dotenv()


def env_float(key: str, default: float) -> float:
    return float(os.getenv(key, str(default)).strip())


def send_pushover(user_key: str, app_token: str, title: str, message: str) -> None:
    if not user_key or not app_token:
        print("Pushover credentials not set; skipping notification.")
        return
    body = urlencode(
        {"user": user_key, "token": app_token, "title": title, "message": message}
    ).encode("utf-8")
    req = Request("https://api.pushover.net/1/messages.json", data=body, method="POST")
    with urlopen(req, timeout=15) as resp:
        resp.read()


def main() -> None:
    index = int(os.getenv("CAPTURE_DEVICE_INDEX", "0"))
    width = int(os.getenv("FRAME_WIDTH", "1920"))
    height = int(os.getenv("FRAME_HEIGHT", "1080"))
    out_dir = Path(os.getenv("OUT_DIR", "./captures"))
    out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open capture device {index}")

    try:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        ok, frame = False, None
        for _ in range(5):
            ok, frame = cap.read()
            if ok and frame is not None:
                break
            time.sleep(0.1)

        if not ok or frame is None:
            raise RuntimeError("Failed to grab frame from capture device")

        ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        out_path = out_dir / f"frame_{ts}.png"
        cv2.imwrite(str(out_path), frame)
        print(f"Saved {out_path}")
    finally:
        cap.release()


def wait_main_send():

    interval_sec = env_float("SLEEP_INTERVAL_SEC", 1.0)

    user_key = os.getenv("PUSHOVER_USER_KEY", "").strip()
    app_token = os.getenv("PUSHOVER_APP_TOKEN", "").strip()
    time.sleep(interval_sec)
    main()
    send_pushover(
        user_key, app_token, "Screenshot taken", "You can get rid of the screen"
    )


if __name__ == "__main__":
    #
    wait_main_send()
