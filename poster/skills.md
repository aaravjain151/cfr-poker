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
python poster/build.py --demo-url <live-demo-url> --tests 179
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
- Never give one multiplier for two methods: CFR+ is 115× better than vanilla CFR, DCFR 247×.
- Push/fold and flop Hold'em are "simplified Texas Hold'em", never "real" or "solved"; push/fold
  is a restriction we impose, and its equities are Monte Carlo (±0.0005), so don't call it "exact".
- Every fitted slope states its window (T = 100–2,800); every ablation states its node budget.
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
- 2026-11-28: Print check: a figure scaled into a tile shrinks by figure-height / slot-height
  (~0.7 here). Size figures close to the slot (rates 14.2×4.1 in, ablations 12.2×5.1 in) and
  keep in-figure text ≥ 13 pt so it prints ≥ 9 pt.
- 2026-11-28: Unicode superscripts (10⁻¹¹) in Geist Mono and Instrument Serif fall back to tiny
  spaced glyphs. In HTML use <sup>; in figures use mathtext or words ("2 million").
- 2026-11-28: Compare against published points only where we actually solved: interpolating our
  line between 7.5 and 12.5 bb hid the error at 7, 8, 12 and 13 bb. Solve at every published stack.
- 2026-11-28: Local best response gives a LOWER bound on exploitability, never a bound from above.
