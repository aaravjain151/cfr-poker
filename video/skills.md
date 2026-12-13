# skills.md — video/

## Purpose
A 40 s motion piece (1920×1080, 30 fps, H.264 + AAC soundtrack) first made to loop silently next to the
printed poster (Dec 3); since Dec 13 it plays once on the demo site with a "Play with sound" button. A passer-by should get, in seconds:
the computer teaches itself poker with CFR, bluffs at the game-theoretic rate, and
CFR+ / Discounted CFR win the race to an unbeatable strategy.

## Files
```
prepare_data.py   experiments/results/* -> data.json + data.js (window.DATA). No typed numbers.
reel.html         page skeleton + CSS tokens + @font-face (absolute file:// paths)
reel.js           builds the DOM and exposes window.render(t); the frame is a pure function of t
render.py         Playwright -> PNG frames piped to ffmpeg; also 720p + poster frame + QA stills
out/              bluff_loop_1080p.mp4, bluff_loop_720p.mp4, poster_frame.png (t = 17.9 s)
```

## Commands
```bash
python video/prepare_data.py                 # prints ratio, bluff %, finals: check them
python video/render.py                       # ~2 min on 2 cores (1200 frames)
python video/render.py --stills 3.6 17.9 28.9 33.8   # QA stills -> out/stills/
python video/render.py --poster-t 3.6        # different poster frame
python video/soundtrack.py --mux            # synthesize the soundtrack, mux into every reel mp4 (re-run after render.py)
```
Fonts: Geist + Instrument Serif from poster/fonts; card ranks use Crimson Text from
/usr/share/fonts/truetype/google-fonts/ofl/crimsontext (falls back to DejaVu Serif, the
poster's card face).

## Timeline (seconds)
| t | scene |
|---|---|
| 0–4.6 | Title: J Q K deal in from off-frame and fan; "Teaching a computer to *bluff*" |
| 4.6–8.6 | Hidden information: Q slides away, K flips face down; "You can't see their cards." |
| 8.6–19.6 | Kuhn: big cards fly into the row cards; bars replay kuhn_trace_cfr.json in log-time (1 → 20,000 its); red targets; hand-drawn loop on the J bar, "K bets 3.00×" |
| 19.6–30.6 | Leduc race: 6 curves draw together on log-log axes; direct labels; red bracket "115×" |
| 30.6–36.6 | Three numbers, one at a time: 115×, 20%, 0.00004 |
| 36.6–40 | End card, then everything fades to the empty ground = frame 0 (seamless loop) |

## Design rules
- Ground #0a0a0a, panels #1c1c1c, hairlines #2a2a2a; text #fff / #d2d2d2 / #a4a4a4.
- ONE accent, card red #ef5a60: the bluff, CFR+, equilibrium targets, annotations.
  Other solvers by grey value + dash (same mapping as experiments/style.py and the poster).
- Display: Geist Light, tracking −0.03em. The word "bluff" is always Instrument Serif
  italic, red, set ~1.1× larger than the surrounding Geist so x-heights match.
- Labels are Geist (tracked uppercase eyebrows), never mono. Numbers use tabular figures.
- Motion: one entrance ease cubic-bezier(.16,1,.3,1); moves between held states use
  cubic-bezier(.65,0,.35,1). No bounce, spin, confetti, gradients. One subtle red glow
  (J bar at the bluff lock-in). Hand-drawn marks only twice (J loop, 115× bracket).
- Every number on screen comes from DATA. Sampled solvers (5 seeds) are drawn as the
  per-node median, interpolated in log-log space; label values = median of seed finals.

## Editing rules
- Never use CSS transitions/animations or timers: everything is set inside render(t),
  otherwise frames stop being deterministic.
- Keep render(0) ≈ render(39.97) (both empty ground) or the loop seam shows.
- Only files under video/ belong to this piece; it reads experiments/results read-only.

## Lessons
- 2026-11-27: Fading a stack of overlapping opaque cards one by one shows the overlaps
  as grey ghosts. Fade the parent layer (cardLayer) instead, or move a card off-frame
  instead of fading it.
- 2026-11-27: Card corner indices become noise below ~0.35 scale; fade them with a CSS
  variable tied to the card's scale (--idx) instead of keeping a second mini card design.
- 2026-11-27: Value labels that ride the end of a growing bar collide with fixed target
  ticks; park values at the right end of the track and put target text on the label line.
- 2026-11-27: Progressive line drawing = rebuild the path up to x(t) each frame (plus an
  interpolated head point). Dash patterns stay anchored to the path start, so dashed and
  dotted series do not crawl, unlike stroke-dashoffset reveals.
- 2026-11-27: Playwright screenshot → ffmpeg image2pipe renders 1200 1080p frames in
  ~100 s on 2 cores; no need to write PNG frames to disk.
- 2026-12-13: Fast ticks built from a pitched sine (3.2 kHz) fuse into a continuous whistle on the
  spectrogram once they're closer than ~60 ms; use band-passed noise for clicks and keep ≥75 ms apart.
- 2026-12-13: render.py writes silent mp4s; always re-run `soundtrack.py --mux` after re-rendering.
  Browsers only autoplay muted video, so sound needs a user click (the demo's "Play with sound" button).
