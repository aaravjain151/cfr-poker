"""Render video/reel.html frame by frame and encode the loop.

    python video/prepare_data.py            # refresh data.js from experiments/results
    python video/render.py                  # out/bluff_loop_1080p.mp4, _720p.mp4, poster_frame.png
    python video/render.py --stills 3.5 17.8 28.9   # QA stills only -> out/stills/
Each frame is deterministic: the page exposes window.render(t); nothing animates on its own.
"""
import argparse
import subprocess
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
PAGE = (HERE / "reel.html").as_uri()


def open_page(pw):
    browser = pw.chromium.launch(args=["--force-color-profile=srgb", "--disable-lcd-text"])
    page = browser.new_page(viewport={"width": 1920, "height": 1080}, device_scale_factor=1)
    page.goto(PAGE)
    page.wait_for_function("window.READY !== undefined")
    page.evaluate("window.READY")
    page.wait_for_timeout(300)
    return browser, page


def shot(page, t, path=None):
    page.evaluate(f"window.render({t:.6f})")
    return page.screenshot(type="png", path=path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--stills", type=float, nargs="*")
    ap.add_argument("--poster-t", type=float, default=17.9, help="time of the poster frame (s)")
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    with sync_playwright() as pw:
        browser, page = open_page(pw)
        dur = page.evaluate("window.DURATION")
        if a.stills is not None:
            (OUT / "stills").mkdir(exist_ok=True)
            for t in a.stills:
                shot(page, t, str(OUT / "stills" / f"t{t:05.2f}.png"))
            browser.close()
            return
        shot(page, a.poster_t, str(OUT / "poster_frame.png"))
        n = round(dur * a.fps)
        mp4 = OUT / "bluff_loop_1080p.mp4"
        enc = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "image2pipe", "-framerate", str(a.fps), "-c:v", "png", "-i", "-",
             "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
             "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
             "-movflags", "+faststart", str(mp4)],
            stdin=subprocess.PIPE)
        t0 = time.time()
        for i in range(n):
            enc.stdin.write(shot(page, i / a.fps))
            if i % 150 == 0:
                print(f"frame {i}/{n}  {time.time() - t0:.0f}s", flush=True)
        enc.stdin.close()
        enc.wait()
        browser.close()
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(mp4), "-vf", "scale=1280:720:flags=lanczos",
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "21", "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart", str(OUT / "bluff_loop_720p.mp4")], check=True)
    print(f"done in {time.time() - t0:.0f}s -> {mp4}")


if __name__ == "__main__":
    main()
