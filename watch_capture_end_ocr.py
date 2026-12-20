from __future__ import annotations

import asyncio
import io
import os
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import cv2
import numpy as np
from dotenv import load_dotenv

load_dotenv()

TITLE_ROI_NORM = (0.25, 0.32, 0.65, 0.46)
BUTTON_ROI_NORM = (0.33, 0.52, 0.67, 0.70)


@dataclass
class ReadResult:
    raw_text: str
    clahe_text: str

    @property
    def combined_lower(self) -> str:
        return f"{self.raw_text} {self.clahe_text}".lower()


def env_int(key: str, default: int) -> int:
    return int(os.getenv(key, str(default)).strip())


def env_float(key: str, default: float) -> float:
    return float(os.getenv(key, str(default)).strip())


def open_capture(index: int, width: int, height: int) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open capture device {index}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def crop_norm(frame: np.ndarray, rect: tuple[float, float, float, float]) -> np.ndarray:
    h, w = frame.shape[:2]
    x0 = max(0, min(w - 1, int(w * rect[0])))
    y0 = max(0, min(h - 1, int(h * rect[1])))
    x1 = max(x0 + 1, min(w, int(w * rect[2])))
    y1 = max(y0 + 1, min(h, int(h * rect[3])))
    return frame[y0:y1, x0:x1]


def prep_for_ocr(
    roi_bgr: np.ndarray, *, use_clahe: bool, scale: float = 2.5
) -> np.ndarray:
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    if use_clahe:
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        gray = clahe.apply(gray)
    if scale != 1.0:
        gray = cv2.resize(
            gray,
            (max(1, int(gray.shape[1] * scale)), max(1, int(gray.shape[0] * scale))),
            interpolation=cv2.INTER_CUBIC,
        )
    return gray


def _ocr_winrt_sync(png_bytes: bytes) -> str:
    try:
        from winrt.windows.graphics.imaging import BitmapDecoder  # type: ignore[import-not-found]
        from winrt.windows.media.ocr import OcrEngine  # type: ignore[import-not-found]
        from winrt.windows.storage.streams import InMemoryRandomAccessStream  # type: ignore[import-not-found]
    except Exception:
        return ""

    async def _run() -> str:
        stream = InMemoryRandomAccessStream()
        writer = __import__(
            "winrt.windows.storage.streams", fromlist=["DataWriter"]
        ).DataWriter(stream)
        writer.write_bytes(list(png_bytes))
        await writer.store_async()
        await writer.flush_async()
        stream.seek(0)

        decoder = await BitmapDecoder.create_async(stream)
        bitmap = await decoder.get_software_bitmap_async()
        engine = OcrEngine.try_create_from_user_profile_languages()
        if engine is None:
            return ""
        result = await engine.recognize_async(bitmap)
        return (result.text or "").strip()

    return asyncio.run(_run())


def ocr_gray(gray: np.ndarray, backend: str, tesseract_cmd: str) -> str:
    ok, buf = cv2.imencode(".png", gray)
    if not ok:
        return ""
    png_bytes = buf.tobytes()

    if backend == "winrt":
        return _ocr_winrt_sync(png_bytes)

    if backend == "tesseract":
        cmd = tesseract_cmd or "tesseract"
        proc = subprocess.run(
            [cmd, "stdin", "stdout", "--psm", "6"],
            input=png_bytes,
            capture_output=True,
            timeout=10,
            check=False,
        )
        return proc.stdout.decode("utf-8", errors="ignore").strip()

    return ""


def read_roi(roi_bgr: np.ndarray, backend: str, tesseract_cmd: str) -> ReadResult:
    raw_img = prep_for_ocr(roi_bgr, use_clahe=False, scale=2.5)
    clahe_img = prep_for_ocr(roi_bgr, use_clahe=True, scale=2.5)
    return ReadResult(
        raw_text=ocr_gray(raw_img, backend, tesseract_cmd),
        clahe_text=ocr_gray(clahe_img, backend, tesseract_cmd),
    )


def has_word(text_lower: str, word: str) -> bool:
    tokens = "".join(
        ch if ch.isalnum() or ch.isspace() else " " for ch in text_lower
    ).split()
    return word in tokens


def send_pushover(
    user_key: str,
    app_token: str,
    title: str,
    message: str,
    priority: int = 1,
) -> None:
    if not user_key or not app_token:
        print("Pushover credentials missing; skipping alert.")
        return
    payload = urlencode(
        {
            "user": user_key,
            "token": app_token,
            "title": title,
            "message": message,
            "priority": str(priority),
        }
    ).encode("utf-8")
    req = Request(
        "https://api.pushover.net/1/messages.json", data=payload, method="POST"
    )
    with urlopen(req, timeout=15) as resp:
        resp.read()


def write_debug(
    debug_dir: Path,
    frame: np.ndarray,
    title_roi: np.ndarray,
    button_roi: np.ndarray,
    state: str,
    last_state: str,
    saw_copying: bool,
    hits: int,
    confirm_hits: int,
    title_read: ReadResult,
    button_read: ReadResult,
) -> None:
    h, w = frame.shape[:2]
    overlay = frame.copy()

    t0 = (int(w * TITLE_ROI_NORM[0]), int(h * TITLE_ROI_NORM[1]))
    t1 = (int(w * TITLE_ROI_NORM[2]), int(h * TITLE_ROI_NORM[3]))
    b0 = (int(w * BUTTON_ROI_NORM[0]), int(h * BUTTON_ROI_NORM[1]))
    b1 = (int(w * BUTTON_ROI_NORM[2]), int(h * BUTTON_ROI_NORM[3]))

    cv2.rectangle(overlay, t0, t1, (0, 180, 255), 2)
    cv2.rectangle(overlay, b0, b1, (0, 255, 0), 2)

    lines = [
        f"state={state} last_state={last_state} saw_copying={saw_copying} hits={hits}/{confirm_hits}",
        f"title_raw={title_read.raw_text!r} title_clahe={title_read.clahe_text!r}",
        f"btn_raw={button_read.raw_text!r} btn_clahe={button_read.clahe_text!r}",
    ]
    for idx, line in enumerate(lines):
        cv2.putText(
            overlay,
            line,
            (24, 34 + idx * 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.72,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )

    cv2.imwrite(str(debug_dir / "last_overlay.png"), overlay)
    cv2.imwrite(str(debug_dir / "last_title_roi.png"), title_roi)
    cv2.imwrite(str(debug_dir / "last_button_roi.png"), button_roi)
    (debug_dir / "last_meta.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    device_index = env_int("CAPTURE_DEVICE_INDEX", 0)
    width = env_int("FRAME_WIDTH", 1920)
    height = env_int("FRAME_HEIGHT", 1080)
    interval_sec = env_float("INTERVAL_SEC", 10.0)
    confirm_hits = env_int("CONFIRM_HITS", 2)

    ocr_backend = os.getenv("OCR_BACKEND", "winrt").strip().lower()
    tesseract_cmd = os.getenv("TESSERACT_CMD", "").strip()

    debug_dir = Path(os.getenv("DEBUG_CAPTURE_DIR", "./debug-capture"))
    out_dir = Path(os.getenv("OUT_DIR", "./captures"))
    debug_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    user_key = os.getenv("PUSHOVER_USER_KEY", "").strip()
    app_token = os.getenv("PUSHOVER_APP_TOKEN", "").strip()

    cap = open_capture(device_index, width, height)

    state = "init"
    last_state = "none"
    saw_copying = False
    ok_hits = 0
    missing_hits = 0
    next_tick = time.monotonic()

    print(
        f"Watching device {device_index} every {interval_sec}s (backend={ocr_backend})..."
    )

    try:
        while True:
            now = time.monotonic()
            if now < next_tick:
                time.sleep(next_tick - now)
            next_tick += interval_sec

            ok, frame = cap.read()
            if not ok or frame is None:
                cap.release()
                time.sleep(1.0)
                cap = open_capture(device_index, width, height)
                missing_hits += 1
                state = "capture_error"
                print(
                    f"[{state}] last_state={last_state} missing_hits={missing_hits}/{confirm_hits}"
                )
                if saw_copying and missing_hits >= confirm_hits:
                    send_pushover(
                        user_key,
                        app_token,
                        "PS5 Copy Warning",
                        "Copying disappeared (capture read failed).",
                        priority=1,
                    )
                    last_state = state
                    break
                last_state = state
                continue

            title_roi = crop_norm(frame, TITLE_ROI_NORM)
            button_roi = crop_norm(frame, BUTTON_ROI_NORM)

            title_read = read_roi(title_roi, ocr_backend, tesseract_cmd)
            button_read = read_roi(button_roi, ocr_backend, tesseract_cmd)

            title_low = title_read.combined_lower
            btn_low = button_read.combined_lower

            is_copying = "copying" in title_low or has_word(btn_low, "cancel")
            has_ok = has_word(btn_low, "ok") and not has_word(btn_low, "cancel")
            has_complete = "complete" in title_low

            if has_ok:
                missing_hits = 0
                ok_hits += 1
                state = "complete_pending" if has_complete else "failure_pending"
            elif is_copying:
                saw_copying = True
                ok_hits = 0
                missing_hits = 0
                state = "copying"
            else:
                ok_hits = 0
                missing_hits += 1
                state = "copy_missing_pending" if saw_copying else "waiting"

            write_debug(
                debug_dir=debug_dir,
                frame=frame,
                title_roi=title_roi,
                button_roi=button_roi,
                state=state,
                last_state=last_state,
                saw_copying=saw_copying,
                hits=ok_hits if has_ok else missing_hits,
                confirm_hits=confirm_hits,
                title_read=title_read,
                button_read=button_read,
            )

            print(
                f"[{state}] last_state={last_state} saw_copying={saw_copying} "
                f"ok_hits={ok_hits} missing_hits={missing_hits} "
                f"title={title_read.clahe_text!r} btn={button_read.clahe_text!r}"
            )

            if ok_hits >= confirm_hits:
                is_success = has_complete
                final_state = "complete" if is_success else "failure"
                snap_path = out_dir / f"end_{final_state}.png"
                cv2.imwrite(str(snap_path), frame)
                msg = (
                    f"PS5 copy ended: {'SUCCESS (Complete)' if is_success else 'FAILURE (no Complete)'}. "
                    f"title={title_read.clahe_text!r} btn={button_read.clahe_text!r}"
                )
                print(msg)
                send_pushover(
                    user_key,
                    app_token,
                    "PS5 Copy Complete" if is_success else "PS5 Copy Failed",
                    msg,
                    priority=1,
                )
                last_state = final_state
                break

            if saw_copying and missing_hits >= confirm_hits:
                snap_path = out_dir / "missing_copy.png"
                cv2.imwrite(str(snap_path), frame)
                msg = (
                    f"WARNING: Copying disappeared after active copy "
                    f"(last_state={last_state}, title={title_read.clahe_text!r}, btn={button_read.clahe_text!r})."
                )
                print(msg)
                send_pushover(user_key, app_token, "PS5 Copy Warning", msg, priority=1)
                last_state = "copy_missing"
                break

            last_state = state
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        cap.release()


if __name__ == "__main__":
    main()
