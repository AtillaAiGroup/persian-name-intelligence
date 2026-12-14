#!/usr/bin/env python3
"""Regenerate docs/assets/{results,architecture}.svg from live measurements.

Every number is recomputed here: held-out accuracy of the character n-gram
Naive Bayes fallback over 10 stratified 75/25 splits (seeds 0-9, the same
protocol as examples/evaluate.py), and the composition of the bundled
308-name seed dataset. Dictionary hits are exact by construction and are
deliberately not plotted as "accuracy".

Stdlib only. Usage:  PYTHONPATH=src python3 scripts/plot_results.py
"""
from __future__ import annotations

import sys
from collections import Counter
from html import escape
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from persian_name_intelligence import NAMES, evaluate  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "docs" / "assets"

# Warm plum / rose / amber on cream; rounded geometry throughout.
CREAM, PLUM, ROSE, AMBER, MINT, SOFT = "#FFF8F0", "#4A2545", "#C94F6D", "#E8A13A", "#3E9B8F", "#F3E2D8"
ROUND = "'Verdana', 'Segoe UI', Geneva, sans-serif"
ORIGIN_COLOURS = {"persian": ROSE, "arabic": PLUM, "turkic": AMBER, "other": MINT}


def measure() -> dict:
    out = {}
    for index, task in ((1, "gender"), (2, "origin")):
        items = [(row[0], row[index]) for row in NAMES]
        out[task] = [evaluate(items, seed=seed).accuracy for seed in range(10)]
    out["composition"] = Counter((gender, origin) for _, gender, origin in NAMES)
    out["n"] = len(NAMES)
    return out


def results_svg(m: dict) -> str:
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="620" viewBox="0 0 1200 620" role="img">',
        f'<rect width="1200" height="620" fill="{CREAM}"/>',
        f'<circle cx="1120" cy="40" r="150" fill="{SOFT}"/><circle cx="60" cy="600" r="120" fill="{SOFT}"/>',
        f'<text x="56" y="66" font-family="{ROUND}" font-size="32" font-weight="700" fill="{PLUM}">'
        f'Persian Name Intelligence</text>',
        f'<text x="56" y="98" font-family="{ROUND}" font-size="15.5" fill="{PLUM}">'
        f'Held-out accuracy of the n-gram model on unseen names · 10 stratified 75/25 splits · '
        f'seeds 0–9 · n = {m["n"]}</text>',
    ]
    # dot plot per seed
    x0, x1 = 210, 1090
    for tick in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
        x = x0 + (tick - 0.5) / 0.5 * (x1 - x0)
        parts.append(f'<line x1="{x:.0f}" y1="140" x2="{x:.0f}" y2="330" stroke="{SOFT}" stroke-width="2"/>')
        parts.append(f'<text x="{x:.0f}" y="356" text-anchor="middle" font-family="{ROUND}" '
                     f'font-size="13" fill="{PLUM}">{tick:.1f}</text>')
    for row, (task, colour) in enumerate((("gender", ROSE), ("origin", AMBER))):
        y = 196 + row * 92
        values = m[task]
        mean = sum(values) / len(values)
        parts.append(f'<text x="56" y="{y + 6}" font-family="{ROUND}" font-size="19" font-weight="700" '
                     f'fill="{PLUM}">{task}</text>')
        parts.append(f'<line x1="{x0}" y1="{y}" x2="{x1}" y2="{y}" stroke="{SOFT}" stroke-width="10" '
                     f'stroke-linecap="round"/>')
        for seed, value in enumerate(values):
            x = x0 + (value - 0.5) / 0.5 * (x1 - x0)
            jitter = ((seed % 3) - 1) * 13
            parts.append(f'<circle cx="{x:.0f}" cy="{y + jitter}" r="10" fill="{colour}" '
                         f'fill-opacity="0.75" stroke="{CREAM}" stroke-width="2"/>')
        mx = x0 + (mean - 0.5) / 0.5 * (x1 - x0)
        parts.append(f'<line x1="{mx:.0f}" y1="{y - 34}" x2="{mx:.0f}" y2="{y + 34}" stroke="{PLUM}" stroke-width="3.5"/>')
        parts.append(f'<text x="{mx:.0f}" y="{y - 44}" text-anchor="middle" font-family="{ROUND}" '
                     f'font-size="16" font-weight="700" fill="{PLUM}">mean {mean:.3f}</text>')
    parts.append(f'<text x="56" y="392" font-family="{ROUND}" font-size="13.5" fill="{PLUM}">'
                 f'Each dot is one seed; the plum tick is the mean. Dictionary names are exact by '
                 f'construction — this is the honest unseen-name figure.</text>')
    # seed-set composition, stacked rounded bars
    parts.append(f'<text x="56" y="448" font-family="{ROUND}" font-size="18" font-weight="700" fill="{PLUM}">'
                 f'Seed dataset composition ({m["n"]} hand-curated names)</text>')
    bar_x, bar_w = 210, 880
    for row, gender in enumerate(("female", "male")):
        y = 470 + row * 52
        total = sum(m["composition"][(gender, o)] for o in ORIGIN_COLOURS)
        parts.append(f'<text x="56" y="{y + 24}" font-family="{ROUND}" font-size="16" fill="{PLUM}">'
                     f'{gender} · {total}</text>')
        cursor = bar_x
        for origin, colour in ORIGIN_COLOURS.items():
            count = m["composition"][(gender, origin)]
            width = bar_w * count / total
            parts.append(f'<rect x="{cursor:.0f}" y="{y}" width="{max(width - 3, 2):.0f}" height="34" '
                         f'rx="9" fill="{colour}"/>')
            if width > 52:
                parts.append(f'<text x="{cursor + width / 2:.0f}" y="{y + 22}" text-anchor="middle" '
                             f'font-family="{ROUND}" font-size="13.5" font-weight="700" fill="{CREAM}">'
                             f'{origin} {count}</text>')
            cursor += width
    parts.append(f'<text x="1144" y="596" text-anchor="end" font-family="{ROUND}" font-size="13" '
                 f'fill="{ROSE}">atillai.ir</text></svg>')
    return "\n".join(parts)


def architecture_svg() -> str:
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="500" viewBox="0 0 1200 500" role="img">',
        f'<rect width="1200" height="500" fill="{CREAM}"/>',
        f'<circle cx="1150" cy="470" r="140" fill="{SOFT}"/><circle cx="30" cy="30" r="110" fill="{SOFT}"/>',
        '<defs><marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
        f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{ROSE}"/></marker></defs>',
        f'<text x="56" y="64" font-family="{ROUND}" font-size="28" font-weight="700" fill="{PLUM}">'
        f'Dictionary first, statistics second</text>',
    ]

    def pill(x, y, w, h, fill, title, sub, fg=CREAM):
        return [
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{h / 2}" fill="{fill}"/>',
            f'<text x="{x + w / 2}" y="{y + h / 2 - 4}" text-anchor="middle" font-family="{ROUND}" '
            f'font-size="18" font-weight="700" fill="{fg}">{escape(title)}</text>',
            f'<text x="{x + w / 2}" y="{y + h / 2 + 20}" text-anchor="middle" font-family="{ROUND}" '
            f'font-size="12.5" fill="{fg}">{escape(sub)}</text>',
        ]

    parts += pill(56, 205, 190, 90, PLUM, "First name", "نیلوفر · داریوش · مهرانه")
    parts += pill(300, 205, 220, 90, ROSE, "normalize_name()", "Arabic/Persian letters · ZWNJ")
    # decision diamond
    cx, cy = 640, 250
    parts.append(f'<path d="M{cx} {cy - 92} L{cx + 118} {cy} L{cx} {cy + 92} L{cx - 118} {cy} Z" '
                 f'fill="{AMBER}"/>')
    parts.append(f'<text x="{cx}" y="{cy - 6}" text-anchor="middle" font-family="{ROUND}" font-size="17" '
                 f'font-weight="700" fill="{PLUM}">in seed</text>')
    parts.append(f'<text x="{cx}" y="{cy + 18}" text-anchor="middle" font-family="{ROUND}" font-size="17" '
                 f'font-weight="700" fill="{PLUM}">dictionary?</text>')
    parts += pill(830, 118, 314, 84, MINT, "Exact label", "source = dictionary · p = 1.00")
    parts += pill(830, 300, 314, 84, ROSE, "Char n-gram Naive Bayes", "boundary + suffix features · from scratch")
    parts.append(f'<rect x="830" y="416" width="314" height="56" rx="28" fill="{PLUM}"/>')
    parts.append(f'<text x="987" y="450" text-anchor="middle" font-family="{ROUND}" font-size="16" '
                 f'font-weight="700" fill="{CREAM}">Prediction + source + probabilities</text>')
    for x1, y1, x2, y2 in [(246, 250, 292, 250), (706, 196, 830, 160), (706, 304, 830, 342), (987, 384, 987, 408)]:
        parts.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{ROSE}" '
                     f'stroke-width="3" marker-end="url(#arr)"/>')
    # exact-label path also ends in a Prediction: route around the right edge
    parts.append(f'<path d="M1144 160 L1168 160 L1168 444 L1152 444" fill="none" stroke="{ROSE}" '
                 f'stroke-width="3" marker-end="url(#arr)"/>')
    parts.append(f'<text x="742" y="176" font-family="{ROUND}" font-size="15" font-weight="700" fill="{PLUM}">yes</text>')
    parts.append(f'<text x="742" y="330" font-family="{ROUND}" font-size="15" font-weight="700" fill="{PLUM}">no</text>')
    parts.append(f'<text x="56" y="420" font-family="{ROUND}" font-size="14" fill="{PLUM}">'
                 f'Low-confidence model guesses can be routed to review —</text>')
    parts.append(f'<text x="56" y="444" font-family="{ROUND}" font-size="14" fill="{PLUM}">'
                 f'the source field always says which path answered.</text></svg>')
    return "\n".join(parts)


def main() -> None:
    metrics = measure()
    ASSETS.mkdir(parents=True, exist_ok=True)
    (ASSETS / "results.svg").write_text(results_svg(metrics), encoding="utf-8")
    (ASSETS / "architecture.svg").write_text(architecture_svg(), encoding="utf-8")
    for task in ("gender", "origin"):
        values = metrics[task]
        print(task, [round(v, 3) for v in values], "mean", round(sum(values) / len(values), 3))
    print("composition:", dict(metrics["composition"]), "| n =", metrics["n"])
    print("wrote", ASSETS / "results.svg", "and", ASSETS / "architecture.svg")


if __name__ == "__main__":
    main()
