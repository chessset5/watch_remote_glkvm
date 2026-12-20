import os
import time
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from playwright.sync_api import sync_playwright

load_dotenv()


def build_kvm_url() -> str:
    host = os.environ["KVM_HOST"].strip()
    scheme = os.getenv("KVM_SCHEME", "https").strip()
    port = os.getenv("KVM_PORT", "").strip()
    path = "/" + os.getenv("KVM_PATH", "/").lstrip("/")

    if port and not (
        (scheme == "https" and port == "443") or (scheme == "http" and port == "80")
    ):
        return f"{scheme}://{host}:{port}{path}"
    return f"{scheme}://{host}{path}"


def main() -> None:
    kvm_url = build_kvm_url()
    out_dir = Path(os.getenv("OUT_DIR", "./captures"))
    interval_sec = float(os.getenv("INTERVAL_SEC", "1.0"))
    headless = os.getenv("HEADLESS", "false").strip().lower() == "true"
    channel = os.getenv("BROWSER_CHANNEL", "msedge").strip() or None
    user_data_dir = Path(os.getenv("USER_DATA_DIR", "./.pw_profile"))
    width = int(os.getenv("VIEWPORT_WIDTH", "1920"))
    height = int(os.getenv("VIEWPORT_HEIGHT", "1080"))

    out_dir.mkdir(parents=True, exist_ok=True)
    user_data_dir.mkdir(parents=True, exist_ok=True)

    with sync_playwright() as p:
        context = p.chromium.launch_persistent_context(
            user_data_dir=str(user_data_dir),
            channel=channel,
            headless=headless,
            ignore_https_errors=True,
            viewport={"width": width, "height": height},
        )
        page = context.pages[0] if context.pages else context.new_page()
        page.set_default_timeout(0)

        print(f"Opening {kvm_url}...")
        page.goto(kvm_url, wait_until="domcontentloaded")
        print(
            "Log in and open the live PS5 stream. Capturing every 1s (Ctrl+C to stop)..."
        )

        page.wait_for_selector("video", timeout=0)

        next_tick = time.monotonic()
        try:
            while True:
                now = time.monotonic()
                if now < next_tick:
                    time.sleep(next_tick - now)
                next_tick += interval_sec

                ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
                out_path = out_dir / f"frame_{ts}.png"

                video = page.locator("video").first
                if video.count() > 0:
                    box = video.bounding_box()
                    if box and box["width"] > 50 and box["height"] > 50:
                        video.screenshot(path=str(out_path))
                        print(f"Saved {out_path}")
                        continue

                page.screenshot(path=str(out_path), full_page=False)
                print(f"Saved (page fallback) {out_path}")
        except KeyboardInterrupt:
            print("\nStopped.")
        finally:
            context.close()


if __name__ == "__main__":
    main()
