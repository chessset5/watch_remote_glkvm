# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "pynput",
# ]
# ///

import threading
import time

from pynput import keyboard

BURST_COUNT = 20
INTERVAL_SECONDS = 0.08
START_DELAY_SECONDS = 0.35

controller = keyboard.Controller()
burst_lock = threading.Lock()
is_sending = False


def send_down_burst() -> None:
    global is_sending
    with burst_lock:
        if is_sending:
            return
        is_sending = True

    try:
        time.sleep(START_DELAY_SECONDS)
        for i in range(BURST_COUNT):
            controller.press(keyboard.Key.down)
            controller.release(keyboard.Key.down)
            if i < BURST_COUNT - 1:
                time.sleep(INTERVAL_SECONDS)
        print(f"Sent {BURST_COUNT} down arrows.")
    finally:
        with burst_lock:
            is_sending = False


def on_press(key: keyboard.Key | keyboard.KeyCode | None) -> None:
    if is_sending:
        return
    if key == keyboard.Key.down:
        threading.Thread(target=send_down_burst, daemon=True).start()


def main() -> None:
    print("Press Down arrow to send 20 Down arrows (Ctrl+C to quit).")
    with keyboard.Listener(on_press=on_press) as listener:
        try:
            listener.join()
        except KeyboardInterrupt:
            print("\nExiting.")


if __name__ == "__main__":
    main()
