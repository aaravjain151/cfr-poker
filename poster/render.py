"""Render poster/poster.html to a print-ready PDF (12 letter-landscape pages)
and an assembled 4x3 preview image.

Usage: python poster/render.py
Outputs: poster/out/poster_tiles.pdf, poster/out/tile_XX.png, poster/out/poster_preview.png
"""

from __future__ import annotations

import asyncio
from pathlib import Path

from PIL import Image
from playwright.async_api import async_playwright

ROOT = Path(__file__).resolve().parents[1]
POSTER = ROOT / "poster"
OUT = POSTER / "out"
DPI = 96  # CSS px per inch


async def render() -> None:
    OUT.mkdir(exist_ok=True)
    url = (POSTER / "poster.html").as_uri()
    async with async_playwright() as p:
        browser = await p.chromium.launch()
        page = await browser.new_page(viewport={"width": 11 * DPI, "height": int(8.5 * DPI)}, device_scale_factor=2)
        await page.goto(url, wait_until="networkidle")
        await page.evaluate("document.fonts.ready")
        await page.pdf(path=str(OUT / "poster_tiles.pdf"), width="11in", height="8.5in",
                       print_background=True, margin={"top": "0", "right": "0", "bottom": "0", "left": "0"})
        tiles = await page.query_selector_all("section.tile")
        for i, t in enumerate(tiles, 1):
            await t.screenshot(path=str(OUT / f"tile_{i:02d}.png"))
        await browser.close()


def assemble(cols: int = 4, rows: int = 3, gap: int = 18) -> None:
    tiles = [Image.open(OUT / f"tile_{i:02d}.png") for i in range(1, cols * rows + 1)]
    w, h = tiles[0].size
    scale = 0.5
    tw, th = int(w * scale), int(h * scale)
    sheet = Image.new("RGB", (cols * tw + (cols + 1) * gap, rows * th + (rows + 1) * gap), "#3a3f44")
    for i, t in enumerate(tiles):
        r, c = divmod(i, cols)
        sheet.paste(t.resize((tw, th), Image.LANCZOS), (gap + c * (tw + gap), gap + r * (th + gap)))
    sheet.save(OUT / "poster_preview.png", optimize=True)


if __name__ == "__main__":
    asyncio.run(render())
    assemble()
    print("wrote", OUT / "poster_tiles.pdf", "and", OUT / "poster_preview.png")
