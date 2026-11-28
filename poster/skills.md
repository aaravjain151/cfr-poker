# skills.md — poster/ (and demo/)

## Purpose
The Dec 3 poster session: 12 letter-landscape tiles printed and taped up as a
4×3 grid, a 3–4 minute walkthrough, then questions. Plus the live demo page
(demo/) linked by the QR code on tile 1.

## Pipeline (every number is computed, never typed)
```
experiments/results/*  ──>  poster/figures.py  (figs/*.svg, returns plotted numbers)
                       ──>  poster/build.py    (fills template.html -> poster.html,
                                                talk.md, qa.json, numbers.json)
poster/render.py       ──>  out/poster_tiles.pdf (print), out/tile_XX.png, out/poster_preview.png
poster/notes.py        ──>  out/speaker_notes.pdf (talk track, numbers to know, Q&A)
demo/build.py          ──>  demo/index.html (data inlined) -> published as an artifact
```
Commands:
```bash
python poster/build.py --demo-url <live-demo-url> --tests 131
python poster/render.py && python poster/notes.py && python demo/build.py
```

## Design system (Aarav's Style Library)
Patterns: neutral-monochrome-palette, kit-case-study, tracked-eyebrow-label,
stat-callout, radius-and-shadow-scale, dark-band-alternation (title tile only),
serif-italic-accent (the single word "bluff").
- Tokens: bg #fff · surface #fafafa · well #f5f5f5 · hairline #e5e5e5 · ink #171717 ·
  body #404040 · muted #6b6b6b (never #a3a3a3 for text) · ONE accent #c62f36 (card red).
- Type: Geist (300 display, 400 headlines/body, 500 labels), Geist Mono for indices and
  numbers in tables, Instrument Serif italic for one phrase only.
- Structure: hairlines and white space instead of boxed cards; no shadows; radius 8/12.
  No accent rails on cards, no cream backgrounds, no emoji.
- Charts: accent only for CFR+ and the bluff; other solvers by grey value AND dash
  (style.py), so they survive black-and-white printing. Direct labels, no legends where possible.

## Content rules
- Tile order: title · problem · scoreboard+idea · algorithms · baselines+validation ·
  3 results · 2 analysis · Hold'em · takeaways+plan (matches Amato's brief: problem,
  algorithms, baselines, results + analysis, plan to finish).
- Claims must survive Amato: say "bounded by O(1/√T)" (not "falls like"), report
  measured slopes, say "≤10⁻¹¹" for OpenSpiel agreement, never "never loses" (use the
  exploitability bound), state alternating updates, say "player 1 (first to act)".
- Head-to-head strategies for sampling solvers use the MEDIAN seed of the convergence
  runs, so every tile quotes the same number.

## Lessons
- 2026-11-28: matplotlib caches the font list; after installing fonts into ~/.fonts run
  `rm -rf ~/.cache/matplotlib` or figures silently fall back to DejaVu Sans.
- 2026-11-28: Geist has no ε or superscript minus. Use `font.family = ["Geist", "DejaVu Sans"]`
  (matplotlib ≥ 3.6 falls back per glyph); in figures write exponents with mathtext.
- 2026-11-28: SVG figures keep text as text (`svg.fonttype = none`), so the browser renders
  them crisply in the PDF; any font used in a figure must also be available to Chromium.
- 2026-11-28: Panel titles at print scale (×1.4) overflow side-by-side axes; keep them
  under ~25 characters and move slope/legend detail into a compact in-axes legend.
- 2026-11-28: The best-response "exploiter" must fill unreached infosets with the Nash
  strategy, not uniform; uniform fill inflated its exploitability 2× (audit finding).
- 2026-11-28: The live demo is private by default; it must be shared by link before the
  session or the QR code won't open for classmates.
