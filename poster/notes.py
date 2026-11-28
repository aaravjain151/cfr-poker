"""Speaker notes PDF: talk track, key-number cheat sheet, and Q&A prep.

Usage: python poster/notes.py   (after poster/build.py) -> poster/out/speaker_notes.pdf
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import markdown
from playwright.async_api import async_playwright

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "poster"

CSS = """
@page { size: letter; margin: 0.6in 0.7in; }
body { font: 10.5pt/1.5 Inter, sans-serif; color: #14202B; }
h1 { font: 800 22pt/1.1 'Inter Display'; letter-spacing: -.02em; margin: 0 0 4pt; }
h1 + p { color: #5C6670; margin-top: 0; }
h2 { font: 700 12.5pt Inter; color: #0F5B44; margin: 16pt 0 4pt; border-bottom: 1.5px solid #0F5B44; padding-bottom: 2pt; }
p { margin: 4pt 0 8pt; }
strong { color: #0F5B44; }
.kicker { font: 600 8.5pt Inter; letter-spacing: .14em; text-transform: uppercase; color: #A8842F; }
table { border-collapse: collapse; width: 100%; font-size: 10pt; margin: 6pt 0 10pt; }
td { padding: 4pt 6pt; border-bottom: 1px solid #DDD7CB; vertical-align: top; }
td:first-child { color: #5C6670; width: 52%; }
td:last-child { font-weight: 700; }
.qa { break-inside: avoid; margin: 0 0 9pt; padding: 7pt 10pt; background: #F6F3EC; border-radius: 8px; }
.qa .q { font-weight: 700; margin-bottom: 2pt; }
.qa .a { color: #2A3540; }
.pb { break-before: page; }
"""


def sci(v: float) -> str:
    if v >= 0.01:
        return f"{v:.3f}" if v < 1 else f"{v:.2f}"
    m, e = f"{v:.1e}".split("e")
    return f"{m}×10" + str(int(e)).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))


def cheat_sheet(n: dict) -> str:
    f, b, ex = n["finals_leduc"], n["bluff"], n["exploitability"]
    ev = {e["opponent"]: e for e in n["exploit_vs_safety"]}
    rows = [
        ("Random play exploitability (Leduc)", "2.37 chips/hand"),
        ("CFR+ after 5×10⁷ nodes (Leduc)", sci(f["cfr_plus"])),
        ("Discounted CFR (Leduc)", sci(f["dcfr"])),
        ("Vanilla CFR (Leduc)", sci(f["cfr"])),
        ("MCCFR external / outcome (median of 5 seeds)", f"{sci(f['mccfr_es'])} / {sci(f['mccfr_os'])}"),
        ("Q-learning plateau (Leduc)", f"{f['qlearning']:.2f}"),
        ("Rule-based player exploitability", f"{ex['Rule-based']:.2f}"),
        ("Kuhn game value (theory −1/18)", f"{b['value']:.5f}"),
        ("Kuhn bluff: J bets / K bets / ratio", f"{b['j']:.1%} / {b['k']:.1%} / {b['ratio']:.2f}×"),
        ("Nash vs rule-based / best response vs rule-based", f"+{ev['Rule-based']['nash_wins']:.2f} / +{ev['Rule-based']['best_response_wins']:.2f}"),
        ("…that best response's own exploitability", f"{ev['Rule-based']['best_response_exploitability']:.2f}"),
        ("Agreement with OpenSpiel (CFR, CFR+, DCFR)", "≤1.5×10⁻¹³"),
        ("Leduc: decision points / tree nodes", "288 / 9,457"),
    ]
    if "holdem" in n:
        h = n["holdem"]
        rows += [("Push/fold Hold'em 10bb: SB shoves / BB calls", f"{h['shove_pct']:.1f}% / {h['call_pct']:.1f}%"),
                 ("Push/fold exploitability after CFR+", f"{sci(h['exploitability'])} bb/hand")]
    return "<table>" + "".join(f"<tr><td>{a}</td><td>{b_}</td></tr>" for a, b_ in rows) + "</table>"


async def render(html: str, out: Path) -> None:
    async with async_playwright() as p:
        browser = await p.chromium.launch()
        page = await browser.new_page()
        await page.set_content(html, wait_until="networkidle")
        await page.pdf(path=str(out), format="Letter", print_background=True,
                       margin={"top": "0.6in", "bottom": "0.6in", "left": "0.7in", "right": "0.7in"})
        await browser.close()


def main() -> None:
    talk = markdown.markdown((P / "talk.md").read_text())
    qa = json.loads((P / "qa.json").read_text())
    nums = json.loads((P / "numbers.json").read_text())
    qa_html = "".join(f'<div class="qa"><div class="q">{x["q"]}</div><div class="a">{x["a"]}</div></div>' for x in qa)
    html = f"""<!doctype html><html><head><meta charset="utf-8"><style>{CSS}</style></head><body>
<div class="kicker">CS 5100 poster · speaker notes · Aarav Jain</div>
{talk}
<h2>Numbers to know cold</h2>{cheat_sheet(nums)}
<div class="pb"></div>
<div class="kicker">Q&amp;A prep</div><h1>Questions you'll probably get</h1>
<p>Short answers you can say out loud. Prof. Amato works on multi-agent RL and planning under partial observability, so expect the first, second and tenth.</p>
{qa_html}
</body></html>"""
    out = P / "out" / "speaker_notes.pdf"
    out.parent.mkdir(exist_ok=True)
    asyncio.run(render(html, out))
    print("wrote", out)


if __name__ == "__main__":
    main()
