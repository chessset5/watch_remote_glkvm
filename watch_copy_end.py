from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import cv2
import numpy as np
from dotenv import load_dotenv

load_dotenv()

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

# Normalized (x0, y0, x1, y1) regions on a 1080p PS5 frame.
# Wide enough to tolerate slight Y-shift of the OK button and dark/light dimming.
POPUP_BOX_NORM = (0.24, 0.27, 0.76, 0.73)
OK_SEARCH_NORM = (0.33, 0.50, 0.67, 0.70)
COMPLETE_ROI_NORM = (0.27, 0.34, 0.45, 0.45)


@dataclass
class TargetTemplates:
    ok_templates: list[tuple[str, np.ndarray]]
    complete_templates: list[tuple[str, np.ndarray]]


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


def crop_norm(img: np.ndarray, rect: tuple[float, float, float, float]) -> np.ndarray:
    h, w = img.shape[:2]
    x0 = max(0, min(w - 1, int(w * rect[0])))
    y0 = max(0, min(h - 1, int(h * rect[1])))
    x1 = max(x0 + 1, min(w, int(w * rect[2])))
    y1 = max(y0 + 1, min(h, int(h * rect[3])))
    return img[y0:y1, x0:x1]


def normalize_gray(img: np.ndarray) -> np.ndarray:
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    return clahe.apply(gray)


def edge_map(img: np.ndarray) -> np.ndarray:
    norm = normalize_gray(img)
    blurred = cv2.GaussianBlur(norm, (3, 3), 0)
    return cv2.Canny(blurred, 50, 150)


def build_target_crops(target_dir: Path, cropped_dir: Path) -> TargetTemplates:
    cropped_dir.mkdir(parents=True, exist_ok=True)

    # Optional user-supplied tight overrides in TARGET_CROPPED_DIR:
    #   ref_ok*.png / ref_complete*.png
    manual_ok = sorted(
        p
        for p in cropped_dir.iterdir()
        if p.is_file()
        and p.suffix.lower() in IMAGE_EXTS
        and p.stem.startswith("ref_ok")
    )
    manual_complete = sorted(
        p
        for p in cropped_dir.iterdir()
        if p.is_file()
        and p.suffix.lower() in IMAGE_EXTS
        and p.stem.startswith("ref_complete")
    )

    ok_templates: list[tuple[str, np.ndarray]] = []
    complete_templates: list[tuple[str, np.ndarray]] = []

    if target_dir.exists():
        for path in sorted(target_dir.iterdir()):
            if not path.is_file() or path.suffix.lower() not in IMAGE_EXTS:
                continue
            img = cv2.imread(str(path))
            if img is None:
                continue

            stem = path.stem
            popup = crop_norm(img, POPUP_BOX_NORM)
            ok_crop = crop_norm(img, OK_SEARCH_NORM)
            complete_crop = crop_norm(img, COMPLETE_ROI_NORM)

            cv2.imwrite(str(cropped_dir / f"{stem}_popup.png"), popup)
            cv2.imwrite(str(cropped_dir / f"{stem}_ok_band.png"), ok_crop)
            cv2.imwrite(str(cropped_dir / f"{stem}_complete_roi.png"), complete_crop)

            if not manual_ok:
                # Tighter pill slice from the center of the OK band
                oh, ow = ok_crop.shape[:2]
                pill = ok_crop[
                    int(oh * 0.15) : int(oh * 0.85), int(ow * 0.08) : int(ow * 0.92)
                ]
                cv2.imwrite(str(cropped_dir / f"{stem}_ok_pill.png"), pill)
                ok_templates.append((stem, edge_map(pill)))

            if not manual_complete and "complete" in stem.lower():
                complete_templates.append((stem, edge_map(complete_crop)))

    for p in manual_ok:
        img = cv2.imread(str(p))
        if img is not None:
            ok_templates.append((p.stem, edge_map(img)))

    for p in manual_complete:
        img = cv2.imread(str(p))
        if img is not None:
            complete_templates.append((p.stem, edge_map(img)))

    return TargetTemplates(
        ok_templates=ok_templates, complete_templates=complete_templates
    )


def match_edges(
    search_bgr: np.ndarray, templates: list[tuple[str, np.ndarray]]
) -> tuple[float, str]:
    if search_bgr.size == 0 or not templates:
        return 0.0, ""
    search_edges = edge_map(search_bgr)
    sh, sw = search_edges.shape[:2]

    best_score = 0.0
    best_name = ""

    for name, tmpl in templates:
        for scale in (0.9, 1.0, 1.1):
            tw = int(tmpl.shape[1] * scale)
            th = int(tmpl.shape[0] * scale)
            if tw < 12 or th < 12 or tw > sw or th > sh:
                continue
            resized = cv2.resize(tmpl, (tw, th), interpolation=cv2.INTER_AREA)
            if cv2.countNonZero(resized) == 0:
                continue
            res = cv2.matchTemplate(search_edges, resized, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, _ = cv2.minMaxLoc(res)
            score = float(max_val)
            if score > best_score:
                best_score = score
                best_name = name

    return best_score, best_name


def write_debug_frame(
    debug_dir: Path,
    frame: np.ndarray,
    ok_search: np.ndarray,
    complete_roi: np.ndarray,
    ok_score: float,
    ok_match: str,
    complete_score: float,
    complete_match: str,
    hits: int,
    confirm_hits: int,
    status: str,
) -> None:
    h, w = frame.shape[:2]
    overlay = frame.copy()

    def rect_pts(
        r: tuple[float, float, float, float],
    ) -> tuple[tuple[int, int], tuple[int, int]]:
        return (int(w * r[0]), int(h * r[1])), (int(w * r[2]), int(h * r[3]))

    p1, p2 = rect_pts(POPUP_BOX_NORM)
    o1, o2 = rect_pts(OK_SEARCH_NORM)
    c1, c2 = rect_pts(COMPLETE_ROI_NORM)

    cv2.rectangle(overlay, p1, p2, (255, 200, 0), 2)
    cv2.rectangle(overlay, o1, o2, (0, 255, 0), 2)
    cv2.rectangle(overlay, c1, c2, (0, 180, 255), 2)

    lines = [
        f"status={status} hits={hits}/{confirm_hits}",
        f"ok={ok_score:.3f} ({ok_match or '-'})  complete={complete_score:.3f} ({complete_match or '-'})",
    ]
    for i, line in enumerate(lines):
        y = 36 + i * 30
        cv2.putText(
            overlay,
            line,
            (24, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )

    cv2.imwrite(str(debug_dir / "last_overlay.png"), overlay)
    cv2.imwrite(str(debug_dir / "last_ok_search.png"), ok_search)
    cv2.imwrite(str(debug_dir / "last_complete_roi.png"), complete_roi)
    (debug_dir / "last_meta.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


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
    device_index = env_int("CAPTURE_DEVICE_INDEX", 0)
    width = env_int("FRAME_WIDTH", 1920)
    height = env_int("FRAME_HEIGHT", 1080)
    interval_sec = env_float("INTERVAL_SEC", 10.0)
    confirm_hits = env_int("CONFIRM_HITS", 2)
    ok_threshold = env_float("OK_THRESHOLD", 0.35)
    complete_threshold = env_float("COMPLETE_THRESHOLD", 0.35)

    target_dir = Path(os.getenv("TARGET_DIR", "./target"))
    cropped_dir = Path(os.getenv("TARGET_CROPPED_DIR", "./target-copped"))
    debug_dir = Path(os.getenv("DEBUG_CAPTURE_DIR", "./debug-capture"))
    out_dir = Path(os.getenv("OUT_DIR", "./captures"))

    debug_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    user_key = os.getenv("PUSHOVER_USER_KEY", "").strip()
    app_token = os.getenv("PUSHOVER_APP_TOKEN", "").strip()

    templates = build_target_crops(target_dir, cropped_dir)
    if not templates.ok_templates:
        raise RuntimeError(f"No OK templates built from {target_dir} or {cropped_dir}")

    cap = open_capture(device_index, width, height)
    hits = 0
    next_tick = time.monotonic()

    print(f"Watching device {device_index} every {interval_sec}s. Debug -> {debug_dir}")

    try:
        while True:
            now = time.monotonic()
            if now < next_tick:
                time.sleep(next_tick - now)
            next_tick += interval_sec

            ok, frame = cap.read()
            if not ok or frame is None:
                print("Frame grab failed; reopening capture device.")
                cap.release()
                time.sleep(1.0)
                cap = open_capture(device_index, width, height)
                hits = 0
                continue

            ok_search = crop_norm(frame, OK_SEARCH_NORM)
            complete_roi = crop_norm(frame, COMPLETE_ROI_NORM)

            ok_score, ok_match = match_edges(ok_search, templates.ok_templates)
            complete_score, complete_match = match_edges(
                complete_roi, templates.complete_templates
            )

            if ok_score < ok_threshold:
                hits = 0
                status = "waiting_ok"
            else:
                hits += 1
                if hits < confirm_hits:
                    status = "confirming"
                else:
                    status = (
                        "complete" if complete_score >= complete_threshold else "error"
                    )

            write_debug_frame(
                debug_dir=debug_dir,
                frame=frame,
                ok_search=ok_search,
                complete_roi=complete_roi,
                ok_score=ok_score,
                ok_match=ok_match,
                complete_score=complete_score,
                complete_match=complete_match,
                hits=hits,
                confirm_hits=confirm_hits,
                status=status,
            )

            print(
                f"[{status}] ok={ok_score:.3f} ({ok_match or '-'}) "
                f"complete={complete_score:.3f} ({complete_match or '-'}) hits={hits}/{confirm_hits}"
            )

            if hits >= confirm_hits:
                is_success = complete_score >= complete_threshold
                final_status = "COMPLETE" if is_success else "ERROR"
                snap_path = out_dir / f"end_{final_status.lower()}.png"
                cv2.imwrite(str(snap_path), frame)
                msg = (
                    f"PS5 copy ended: {final_status} "
                    f"(ok={ok_score:.3f}, complete={complete_score:.3f})"
                )
                print(msg)
                send_pushover(user_key, app_token, f"PS5 Copy: {final_status}", msg)
                break
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        cap.release()


if __name__ == "__main__":
    main()
