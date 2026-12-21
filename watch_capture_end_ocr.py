from __future__ import annotations

import asyncio
import datetime as dt
import os
import re
import subprocess
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import cv2
import numpy as np
from dotenv import load_dotenv

load_dotenv()

# Normalized (x0, y0, x1, y1) ROIs for a 1920x1080 PS5 capture frame.
TITLE_ROI_NORM = (0.25, 0.31, 0.56, 0.41)
PROGRESS_ROI_NORM = (0.25, 0.41, 0.75, 0.51)
ERROR_ROI_NORM = (0.25, 0.38, 0.75, 0.54)
BUTTON_ROI_NORM = (0.33, 0.52, 0.67, 0.70)

OK_VARIATION_RE = re.compile(r"^(?:[o0]k|okay|o\.k\.?)$", re.IGNORECASE)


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
        from winrt.system import Array, UInt8  # type: ignore[import-not-found]
        from winrt.windows.graphics.imaging import BitmapDecoder  # type: ignore[import-not-found]
        from winrt.windows.media.ocr import OcrEngine  # type: ignore[import-not-found]
        from winrt.windows.storage.streams import DataWriter, InMemoryRandomAccessStream  # type: ignore[import-not-found]
    except Exception:
        return ""

    async def _run() -> str:
        stream = InMemoryRandomAccessStream()
        writer = DataWriter(stream)
        arr = Array(UInt8, len(png_bytes))
        for i, b in enumerate(png_bytes):
            arr[i] = b
        writer.write_bytes(arr)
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


def tokenize_alnum(text_lower: str) -> list[str]:
    return "".join(
        ch if ch.isalnum() or ch.isspace() else " " for ch in text_lower
    ).split()


def has_word(text_lower: str, word: str) -> bool:
    return word in tokenize_alnum(text_lower)


def has_ok_button(button_read: ReadResult) -> bool:
    """Match standalone OK/0K/okay/o.k. tokens while guarding against Cancel."""
    for text in (button_read.raw_text, button_read.clahe_text):
        cleaned = text.strip().lower()
        tokens = tokenize_alnum(cleaned)
        if "cancel" in tokens:
            return False
        if any(OK_VARIATION_RE.fullmatch(tok) is not None for tok in tokens):
            return True
        if OK_VARIATION_RE.fullmatch(cleaned.replace(" ", "")) is not None:
            return True
    return False


def extract_progress_index(progress_read: ReadResult) -> str:
    for text in (progress_read.clahe_text, progress_read.raw_text):
        match = re.search(r"\b(\d+\s*/\s*\d+)\b", text)
        if match:
            return match.group(1).replace(" ", "")
    return ""


def encode_jpeg_1080p(frame: np.ndarray, quality: int = 60) -> bytes | None:
    target = frame
    h, w = frame.shape[:2]
    if (w, h) != (1920, 1080):
        target = cv2.resize(frame, (1920, 1080), interpolation=cv2.INTER_AREA)

    params: list[int] = [cv2.IMWRITE_JPEG_QUALITY, quality]
    if hasattr(cv2, "IMWRITE_JPEG_OPTIMIZE"):
        params.extend([cv2.IMWRITE_JPEG_OPTIMIZE, 1])
    if hasattr(cv2, "IMWRITE_JPEG_PROGRESSIVE"):
        params.extend([cv2.IMWRITE_JPEG_PROGRESSIVE, 1])

    ok, buf = cv2.imencode(".jpg", target, params)
    if not ok:
        return None
    return buf.tobytes()


def _build_multipart_body(
    fields: dict[str, str],
    file_field: str,
    filename: str,
    content_type: str,
    file_bytes: bytes,
) -> tuple[bytes, str]:
    boundary = f"----PushoverBoundary{uuid.uuid4().hex}"
    chunks: list[bytes] = []

    for name, value in fields.items():
        chunks.append(
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="{name}"\r\n\r\n'
            f"{value}\r\n".encode("utf-8")
        )

    chunks.append(
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="{file_field}"; filename="{filename}"\r\n'
        f"Content-Type: {content_type}\r\n\r\n".encode("utf-8")
    )
    chunks.append(file_bytes)
    chunks.append(f"\r\n--{boundary}--\r\n".encode("utf-8"))

    return b"".join(chunks), f"multipart/form-data; boundary={boundary}"


def send_pushover(
    user_key: str,
    app_token: str,
    title: str,
    message: str,
    priority: int = 1,
    image_bytes: bytes | None = None,
    filename: str = "capture.jpg",
) -> None:
    if not user_key or not app_token:
        print("Pushover credentials missing; skipping alert.")
        return

    fields = {
        "user": user_key,
        "token": app_token,
        "title": title,
        "message": message,
        "priority": str(priority),
    }

    if image_bytes:
        try:
            body, content_type = _build_multipart_body(
                fields=fields,
                file_field="attachment",
                filename=filename,
                content_type="image/jpeg",
                file_bytes=image_bytes,
            )
            req = Request(
                "https://api.pushover.net/1/messages.json",
                data=body,
                headers={"Content-Type": content_type},
                method="POST",
            )
            with urlopen(req, timeout=20) as resp:
                resp.read()
            return
        except Exception as exc:
            print(f"Pushover image upload failed ({exc}); falling back to text.")

    payload = urlencode(fields).encode("utf-8")
    req = Request(
        "https://api.pushover.net/1/messages.json", data=payload, method="POST"
    )
    with urlopen(req, timeout=15) as resp:
        resp.read()


def append_ocr_history(debug_dir: Path, entry: str) -> None:
    history_path = debug_dir / "ocr-history.txt"
    ts = dt.datetime.now().astimezone().isoformat(timespec="seconds")
    with history_path.open("a", encoding="utf-8") as fh:
        fh.write(f"[{ts}] {entry}\n")


def write_debug(
    debug_dir: Path,
    frame: np.ndarray,
    title_roi: np.ndarray,
    progress_roi: np.ndarray,
    error_roi: np.ndarray,
    button_roi: np.ndarray,
    state: str,
    last_state: str,
    ok_hits: int,
    confirm_hits: int,
    progress_index: str,
    title_read: ReadResult,
    progress_read: ReadResult,
    error_read: ReadResult,
    button_read: ReadResult,
) -> None:
    h, w = frame.shape[:2]
    overlay = frame.copy()

    def rect_pts(
        rect: tuple[float, float, float, float],
    ) -> tuple[tuple[int, int], tuple[int, int]]:
        return (int(w * rect[0]), int(h * rect[1])), (
            int(w * rect[2]),
            int(h * rect[3]),
        )

    t0, t1 = rect_pts(TITLE_ROI_NORM)
    p0, p1 = rect_pts(PROGRESS_ROI_NORM)
    e0, e1 = rect_pts(ERROR_ROI_NORM)
    b0, b1 = rect_pts(BUTTON_ROI_NORM)

    cv2.rectangle(overlay, t0, t1, (0, 180, 255), 2)
    cv2.rectangle(overlay, p0, p1, (255, 200, 0), 2)
    cv2.rectangle(overlay, e0, e1, (0, 90, 255), 2)
    cv2.rectangle(overlay, b0, b1, (0, 255, 0), 2)

    lines = [
        (
            f"state={state} last_state={last_state} ok_hits={ok_hits}/{confirm_hits} "
            f"idx={progress_index or '-'}"
        ),
        f"title_raw={title_read.raw_text!r} title_clahe={title_read.clahe_text!r}",
        f"prog_raw={progress_read.raw_text!r} prog_clahe={progress_read.clahe_text!r}",
        f"err_raw={error_read.raw_text!r} err_clahe={error_read.clahe_text!r}",
        f"btn_raw={button_read.raw_text!r} btn_clahe={button_read.clahe_text!r}",
    ]
    for idx, line in enumerate(lines):
        cv2.putText(
            overlay,
            line,
            (24, 30 + idx * 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )

    cv2.imwrite(str(debug_dir / "last_overlay.png"), overlay)
    cv2.imwrite(str(debug_dir / "last_title_roi.png"), title_roi)
    cv2.imwrite(str(debug_dir / "last_progress_roi.png"), progress_roi)
    cv2.imwrite(str(debug_dir / "last_error_roi.png"), error_roi)
    cv2.imwrite(str(debug_dir / "last_button_roi.png"), button_roi)
    (debug_dir / "last_meta.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    append_ocr_history(
        debug_dir,
        (
            f"state={state} last_state={last_state} ok_hits={ok_hits} "
            f"idx={progress_index or '-'} | "
            f"title=({title_read.raw_text!r}, {title_read.clahe_text!r}) | "
            f"progress=({progress_read.raw_text!r}, {progress_read.clahe_text!r}) | "
            f"error=({error_read.raw_text!r}, {error_read.clahe_text!r}) | "
            f"button=({button_read.raw_text!r}, {button_read.clahe_text!r})"
        ),
    )


def main() -> None:
    device_index = env_int("CAPTURE_DEVICE_INDEX", 0)
    width = env_int("FRAME_WIDTH", 1920)
    height = env_int("FRAME_HEIGHT", 1080)
    interval_sec = env_float("INTERVAL_SEC", 10.0)
    confirm_hits = env_int("CONFIRM_HITS", 2)
    jpeg_quality = env_int("PUSHOVER_JPEG_QUALITY", 60)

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
    ok_hits = 0
    last_progress_index = ""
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
                state = "capture_error"
                append_ocr_history(
                    debug_dir,
                    f"state={state} last_state={last_state} ok_hits={ok_hits} "
                    f"idx={last_progress_index or '-'} | capture_read_failed",
                )
                print(
                    f"[{state}] last_state={last_state} ok_hits={ok_hits}/{confirm_hits}"
                )
                last_state = state
                continue

            title_roi = crop_norm(frame, TITLE_ROI_NORM)
            progress_roi = crop_norm(frame, PROGRESS_ROI_NORM)
            error_roi = crop_norm(frame, ERROR_ROI_NORM)
            button_roi = crop_norm(frame, BUTTON_ROI_NORM)

            title_read = read_roi(title_roi, ocr_backend, tesseract_cmd)
            progress_read = read_roi(progress_roi, ocr_backend, tesseract_cmd)
            error_read = read_roi(error_roi, ocr_backend, tesseract_cmd)
            button_read = read_roi(button_roi, ocr_backend, tesseract_cmd)

            progress_index = extract_progress_index(progress_read)
            if progress_index:
                last_progress_index = progress_index

            has_ok = has_ok_button(button_read)
            ok_hits = 1 if has_ok else 0
            state = "ok_detected" if has_ok else "watching"

            write_debug(
                debug_dir=debug_dir,
                frame=frame,
                title_roi=title_roi,
                progress_roi=progress_roi,
                error_roi=error_roi,
                button_roi=button_roi,
                state=state,
                last_state=last_state,
                ok_hits=ok_hits,
                confirm_hits=1,
                progress_index=last_progress_index,
                title_read=title_read,
                progress_read=progress_read,
                error_read=error_read,
                button_read=button_read,
            )

            print(
                f"[{state}] last_state={last_state} ok_hits={ok_hits}/1 "
                f"idx={last_progress_index or '-'} title={title_read.clahe_text!r} "
                f"btn={button_read.clahe_text!r}"
            )

            if has_ok:
                title_low = title_read.combined_lower
                error_low = error_read.combined_lower
                has_complete = has_word(title_low, "complete")
                has_error = (
                    "something went wrong" in error_low
                    or "can't copy" in error_low
                    or "cant copy" in error_low
                    or "ce-" in error_low
                )
                is_completed = has_complete and not has_error

                snap_name = "end_complete.png" if is_completed else "end_stopped.png"
                snap_path = out_dir / snap_name
                cv2.imwrite(str(snap_path), frame)

                jpeg_bytes = encode_jpeg_1080p(frame, quality=jpeg_quality)
                pushover_img_path = debug_dir / "pushover_image.jpg"
                if jpeg_bytes is not None:
                    pushover_img_path.write_bytes(jpeg_bytes)
                    print(
                        f"Saved {pushover_img_path} ({len(jpeg_bytes):,} bytes / "
                        f"{len(jpeg_bytes) / 1024:.1f} KiB)\n"
                    )

                alert_title = (
                    "PS5 Copy Completed" if is_completed else "PS5 Copy has Stopped"
                )
                alert_priority = 0 if is_completed else 1

                detail = error_read.clahe_text or title_read.clahe_text
                msg = "\n".join(
                    [
                        f"Status: {'completed' if is_completed else 'stopped/error'}",
                        f"Index: {last_progress_index or '-'}",
                        f"Button: {button_read.clahe_text or button_read.raw_text!r}",
                        f"Detail: {detail!r}",
                    ]
                )
                print(msg)
                send_pushover(
                    user_key,
                    app_token,
                    title=alert_title,
                    message=msg,
                    priority=alert_priority,
                    image_bytes=jpeg_bytes,
                    filename=snap_name.replace(".png", ".jpg"),
                )
                last_state = "complete" if is_completed else "stopped"
                break

            last_state = state
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        cap.release()


if __name__ == "__main__":
    main()
