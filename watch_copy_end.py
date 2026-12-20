import os
import time
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import cv2
import numpy as np
from dotenv import load_dotenv

load_dotenv()


def open_capture(index: int, width: int, height: int) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open capture device {index}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def normalize_gray(img: np.ndarray) -> np.ndarray:
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(gray)


def find_popup_box(frame: np.ndarray) -> tuple[int, int, int, int] | None:
    h, w = frame.shape[:2]
    gray = normalize_gray(frame)
    edges = cv2.Canny(gray, 40, 120)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best = None
    best_score = 0.0

    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        area = bw * bh
        if area < (w * h) * 0.08 or area > (w * h) * 0.65:
            continue
        cx, cy = x + bw / 2, y + bh / 2
        if not (w * 0.35 <= cx <= w * 0.65 and h * 0.30 <= cy <= h * 0.70):
            continue
        aspect = bw / max(bh, 1)
        if not (1.3 <= aspect <= 3.5):
            continue
        score = area * (1.0 - abs(cx - w / 2) / w)
        if score > best_score:
            best_score = score
            best = (x, y, bw, bh)

    return best


def save_debug_segment(
    debug_dir: Path,
    frame: np.ndarray,
    box: tuple[int, int, int, int],
    popup: np.ndarray,
    ok_roi: np.ndarray,
    complete_roi: np.ndarray,
    ok_score: float,
    complete_score: float,
    hits: int,
    confirm_hits: int,
) -> None:
    debug_dir.mkdir(parents=True, exist_ok=True)
    x, y, bw, bh = box

    overlay = frame.copy()
    cv2.rectangle(overlay, (x, y), (x + bw, y + bh), (0, 255, 0), 2)
    label = f"ok={ok_score:.3f} complete={complete_score:.3f} hits={hits}/{confirm_hits}"
    text_y = max(28, y - 10)
    cv2.putText(
        overlay,
        label,
        (x, text_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )

    cv2.imwrite(str(debug_dir / "last_box_overlay.png"), overlay)
    cv2.imwrite(str(debug_dir / "last_popup.png"), popup)
    cv2.imwrite(str(debug_dir / "last_ok_roi.png"), ok_roi)
    cv2.imwrite(str(debug_dir / "last_complete_roi.png"), complete_roi)
    (debug_dir / "last_meta.txt").write_text(
        f"box={box}\nok_score={ok_score:.4f}\ncomplete_score={complete_score:.4f}\nhits={hits}/{confirm_hits}\n",
        encoding="utf-8",
    )


def crop_and_save_targets(target_dir: Path, out_dir: Path) -> list[dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    templates: list[dict] = []

    for path in sorted(target_dir.glob("*")):
        if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
            continue
        img = cv2.imread(str(path))
        if img is None:
            continue

        box = find_popup_box(img)
        if box is None:
            h, w = img.shape[:2]
            box = (int(w * 0.25), int(h * 0.28), int(w * 0.50), int(h * 0.44))

        x, y, bw, bh = box
        popup = img[y : y + bh, x : x + bw]
        stem = path.stem

        popup_path = out_dir / f"{stem}_popup.png"
        ok_roi = popup[int(bh * 0.52) : int(bh * 0.92), int(bw * 0.25) : int(bw * 0.75)]
        complete_roi = popup[
            int(bh * 0.05) : int(bh * 0.38), int(bw * 0.03) : int(bw * 0.45)
        ]

        ok_path = out_dir / f"{stem}_ok.png"
        complete_path = out_dir / f"{stem}_complete.png"

        cv2.imwrite(str(popup_path), popup)
        cv2.imwrite(str(ok_path), ok_roi)
        cv2.imwrite(str(complete_path), complete_roi)

        templates.append(
            {
                "name": stem,
                "is_complete": "complete" in stem.lower(),
                "box": box,
                "ok_tmpl": normalize_gray(ok_roi),
                "complete_tmpl": normalize_gray(complete_roi),
            }
        )

    return templates


def match_best(roi_gray: np.ndarray, tmpl_gray: np.ndarray) -> float:
    if roi_gray.size == 0 or tmpl_gray.size == 0:
        return 0.0
    rh, rw = roi_gray.shape[:2]
    best = 0.0
    for scale in (0.85, 1.0, 1.15):
        tw = max(8, int(tmpl_gray.shape[1] * scale))
        th = max(8, int(tmpl_gray.shape[0] * scale))
        if tw > rw or th > rh:
            continue
        resized = cv2.resize(tmpl_gray, (tw, th), interpolation=cv2.INTER_AREA)
        res = cv2.matchTemplate(roi_gray, resized, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, _ = cv2.minMaxLoc(res)
        if max_val > best:
            best = float(max_val)
    return best


def send_pushover(user_key: str, app_token: str, title: str, message: str) -> None:
    if not user_key or not app_token:
        print("Pushover keys missing; skipping alert.")
        return
    payload = urlencode(
        {
            "user": user_key,
            "token": app_token,
            "title": title,
            "message": message,
        }
    ).encode("utf-8")
    req = Request(
        "https://api.pushover.net/1/messages.json", data=payload, method="POST"
    )
    with urlopen(req, timeout=15) as resp:
        resp.read()


def main() -> None:
    device_index = int(os.getenv("CAPTURE_DEVICE_INDEX", "0"))
    width = int(os.getenv("FRAME_WIDTH", "1920"))
    height = int(os.getenv("FRAME_HEIGHT", "1080"))
    interval_sec = float(os.getenv("INTERVAL_SEC", "10.0"))
    confirm_hits = int(os.getenv("CONFIRM_HITS", "2"))

    target_dir = Path(os.getenv("TARGET_DIR", "./target"))
    cropped_dir = Path(os.getenv("TARGET_CROPPED_DIR", "./target-copped"))
    debug_dir = Path(os.getenv("DEBUG_CAPTURE_DIR", "./debug-capture"))
    out_dir = Path(os.getenv("OUT_DIR", "./captures"))
    out_dir.mkdir(parents=True, exist_ok=True)

    user_key = os.getenv("PUSHOVER_USER_KEY", "").strip()
    app_token = os.getenv("PUSHOVER_APP_TOKEN", "").strip()

    templates = crop_and_save_targets(target_dir, cropped_dir)
    if not templates:
        raise RuntimeError(f"No target images found in {target_dir}")

    cap = open_capture(device_index, width, height)
    hits = 0
    next_tick = time.monotonic()
    print(f"Watching device {device_index} every {interval_sec}s (Ctrl+C to stop)...")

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
                hits = 0
                continue

            box = find_popup_box(frame)
            if box is None:
                hits = 0
                print("No popup box detected.")
                continue

            x, y, bw, bh = box
            popup = frame[y : y + bh, x : x + bw]
            ok_roi = normalize_gray(
                popup[int(bh * 0.50) : int(bh * 0.95), int(bw * 0.20) : int(bw * 0.80)]
            )
            complete_roi = normalize_gray(
                popup[int(bh * 0.04) : int(bh * 0.40), int(bw * 0.02) : int(bw * 0.48)]
            )

            ok_score = max(match_best(ok_roi, t["ok_tmpl"]) for t in templates)
            complete_templates = [t for t in templates if t["is_complete"]]
            complete_score = max(
                (
                    match_best(complete_roi, t["complete_tmpl"])
                    for t in complete_templates
                ),
                default=0.0,
            )

            if ok_score < 0.55:
                hits = 0
            else:
                hits += 1

            save_debug_segment(
                debug_dir,
                frame,
                box,
                popup,
                ok_roi,
                complete_roi,
                ok_score,
                complete_score,
                hits,
                confirm_hits,
            )

            print(
                f"Sampled box={box} ok={ok_score:.3f} complete={complete_score:.3f} hits={hits}/{confirm_hits}"
            )
            if hits < confirm_hits:
                continue

            is_success = complete_score >= 0.55

            snap_path = out_dir / f"end_{'complete' if is_success else 'error'}.png"
            cv2.imwrite(str(snap_path), frame)

            status = "COMPLETE" if is_success else "ERROR"
            msg = f"PS5 copy ended: {status} (ok={ok_score:.3f}, complete={complete_score:.3f})"
            print(msg)
            send_pushover(user_key, app_token, f"PS5 Copy: {status}", msg)
            break
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        cap.release()


if __name__ == "__main__":
    main()