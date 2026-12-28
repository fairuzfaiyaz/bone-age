"""Draw the README's SVG figures from the result files in outputs/.

python docs/make_figures.py
"""
import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

THEMES = {
    "light": dict(ink="#191919", muted="#666666", grid="#e6e6e6", axis="#c4c4c4", page="#ffffff", card="#f6f8fa",
                  line="#d0d7de", boys="#257de0", girls="#f47230", main="#257de0", other="#b6d5f8", train="#00b894"),
    "dark": dict(ink="#efefef", muted="#9c9c9c", grid="#262c36", axis="#4a515c", page="#0d1117", card="#161b22",
                 line="#30363d", boys="#338ced", girls="#e76624", main="#338ced", other="#1b4a80", train="#00a888"),
}
FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"


def text(x, y, s, size=13, fill="", anchor="start", weight=400):
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" '
            f'font-weight="{weight}">{s}</text>')


def svg(width, height, label, body):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" '
            f'height="{height}" role="img" aria-label="{label}" font-family="{FONT}">\n' + "\n".join(body) + "\n</svg>\n")


# ---------------------------------------------------------------- the hand

def bone(x0, y0, x1, y1, start, end, middle):
    """A long bone: wide at both ends and narrow in the middle. The last three are half widths."""
    length, angle = math.hypot(x1 - x0, y1 - y0), math.degrees(math.atan2(y1 - y0, x1 - x0))
    a, b, n = start, end, length
    d = (f"M 0 0 C 0 {-a * 1.2:.1f} {n * .1:.1f} {-a * 1.05:.1f} {n * .2:.1f} {-a * .8:.1f} "
         f"C {n * .35:.1f} {-middle:.1f} {n * .6:.1f} {-middle:.1f} {n * .8:.1f} {-b * .8:.1f} "
         f"C {n * .92:.1f} {-b * 1.05:.1f} {n:.1f} {-b * 1.2:.1f} {n:.1f} 0 "
         f"C {n:.1f} {b * 1.2:.1f} {n * .92:.1f} {b * 1.05:.1f} {n * .8:.1f} {b * .8:.1f} "
         f"C {n * .6:.1f} {middle:.1f} {n * .35:.1f} {middle:.1f} {n * .2:.1f} {a * .8:.1f} "
         f"C {n * .1:.1f} {a * 1.05:.1f} 0 {a * 1.2:.1f} 0 0 Z")
    return f'<path transform="translate({x0:.1f} {y0:.1f}) rotate({angle:.1f})" d="{d}"/>'


def hand():
    """A child's left hand in a 400 x 520 box, with the gaps where the bones still grow."""
    bones, flesh = [], []
    # base x, base y, direction in degrees from straight up, lengths from palm to fingertip, half width
    rays = [(150, 372, -17, (92, 50, 30, 24), 8.5), (174, 362, -7, (104, 62, 40, 27), 9.5),
            (201, 358, 1, (110, 68, 45, 28), 10), (229, 362, 9, (108, 62, 38, 27), 10),
            (252, 384, 41, (74, 50, 36), 10)]
    for x, y, direction, lengths, w in rays:
        dx, dy = math.sin(math.radians(direction)), -math.cos(math.radians(direction))
        flesh_start, thumb = (x, y), len(lengths) == 3
        for n, length in enumerate(lengths):
            tip = n == len(lengths) - 1
            half = w * (1 - 0.13 * n)
            # Growth plate: near the knuckle in the palm bones, at the base in the others and in the thumb
            if n or thumb:
                bones.append(f'<ellipse cx="{x + dx * 3:.1f}" cy="{y + dy * 3:.1f}" rx="{half * 0.92:.1f}" ry="3.2" '
                             f'transform="rotate({direction} {x + dx * 3:.1f} {y + dy * 3:.1f})"/>')
                x, y, length = x + dx * 8.5, y + dy * 8.5, length - 8.5
            end = length - (10 if n == 0 and not thumb else 0)
            bones.append(bone(x, y, x + dx * end, y + dy * end, half, half * (0.7 if tip else 0.95), half * 0.5))
            x, y = x + dx * length, y + dy * length
            if n == 0 and not thumb:
                bones.append(f'<ellipse cx="{x - dx * 2:.1f}" cy="{y - dy * 2:.1f}" rx="{half * 0.95:.1f}" ry="6" '
                             f'transform="rotate({direction} {x - dx * 2:.1f} {y - dy * 2:.1f})"/>')
            x, y = x + dx * 5, y + dy * 5
        flesh.append(f'<path d="M {flesh_start[0]} {flesh_start[1]} L {x:.1f} {y:.1f}" stroke-width="{w * 4.1:.0f}"/>')
    for cx, cy, rx, ry, turn in [(160, 394, 12, 10, 20), (183, 384, 11, 14, 0), (209, 384, 11, 11, 10),
                                 (232, 388, 11, 9, -20), (168, 417, 11, 10, 0), (193, 412, 13, 11, 10),
                                 (222, 412, 10, 14, 35)]:
        bones.append(f'<ellipse cx="{cx}" cy="{cy}" rx="{rx}" ry="{ry}" transform="rotate({turn} {cx} {cy})"/>')
    bones += ['<ellipse cx="209" cy="438" rx="25" ry="6.5" transform="rotate(-5 209 438)"/>',
              '<ellipse cx="159" cy="441" rx="12" ry="5"/>',
              bone(208, 449, 200, 640, 27, 20, 14), bone(160, 450, 164, 640, 13, 13, 9)]
    flesh += ['<path d="M 160 385 L 172 300 L 225 300 L 240 385 Z" stroke-width="50"/>',
              '<path d="M 183 400 L 182 640" stroke-width="112"/>', '<path d="M 215 400 L 262 372" stroke-width="52"/>']
    return "".join(flesh), "".join(bones)


def xray(x, y, scale, name, clip, glow=True):
    """The hand drawn as an X-ray. clip is the visible part, in the hand's own units."""
    flesh, bones = hand()
    cx, cy, cw, ch = clip
    shine = f'<g fill="#bcd9ff" opacity="0.55" filter="url(#{name}-glow)">{bones}</g>' if glow else ""
    return (f'<defs><filter id="{name}-blur" x="-20%" y="-20%" width="140%" height="140%">'
            f'<feGaussianBlur stdDeviation="7"/></filter>'
            f'<filter id="{name}-glow" x="-20%" y="-20%" width="140%" height="140%">'
            f'<feGaussianBlur stdDeviation="5"/></filter>'
            f'<clipPath id="{name}-clip"><rect x="{cx}" y="{cy}" width="{cw}" height="{ch}"/></clipPath></defs>'
            f'<g transform="translate({x} {y}) scale({scale}) translate({-cx} {-cy})" clip-path="url(#{name}-clip)">'
            f'<g stroke="#7fa6d6" fill="#7fa6d6" stroke-linecap="round" stroke-linejoin="round" opacity="0.32" '
            f'filter="url(#{name}-blur)">{flesh}</g>{shine}<g fill="#e9f2ff">{bones}</g></g>')


def banner(best, images, hours):
    w, h = 1280, 400
    body = ['<defs><linearGradient id="bg" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#0a1020"/>'
            '<stop offset="1" stop-color="#13233f"/></linearGradient>'
            f'<clipPath id="card"><rect width="{w}" height="{h}" rx="18"/></clipPath></defs>',
            f'<g clip-path="url(#card)"><rect width="{w}" height="{h}" fill="url(#bg)"/>',
            xray(850, 0, 0.86, "hand", (0, 38, 440, 466)),
            text(1190, 72, "L", 34, "#e9f2ff", "middle", 700),
            text(72, 128, "Bone age from hand X-rays", 50, "#ffffff", weight=700),
            text(72, 172, "A neural network that estimates how mature a child’s bones are,", 21, "#b9c8e0"),
            text(72, 201, "trained at home on a 4 GB graphics card.", 21, "#b9c8e0")]
    for x, big, small in [(72, f"{best:.2f} months", "average error"), (372, f"{images:,}", "new X-rays to test it"),
                          (662, f"{hours:.0f} hours", "to train the final model")]:
        body += [text(x, 296, big, 38, "#ffffff", weight=700), text(x, 326, small, 17, "#8ea4c6")]
    return svg(w, h, f"Bone age from hand X-rays: {best:.2f} months average error on {images:,} new X-rays",
               body + ["</g>"])


def pipeline(t):
    w, h, mid = 1000, 300, 118
    body = []

    def arrow(x0, x1, y=mid):
        body.append(f'<path d="M {x0} {y} H {x1 - 7}" stroke="{t["muted"]}" stroke-width="1.5" fill="none"/>'
                    f'<path d="M {x1 - 8} {y - 5} L {x1} {y} L {x1 - 8} {y + 5} Z" fill="{t["muted"]}"/>')

    def caption(x, title, lines):
        body.append(text(x, 222, title, 15, t["ink"], "middle", 600))
        for k, line in enumerate(lines):
            body.append(text(x, 243 + 18 * k, line, 13, t["muted"], "middle"))

    # X-ray, then the same X-ray padded to a square
    body.append(f'<rect x="32" y="38" width="112" height="160" rx="6" fill="#0a1020"/>')
    body.append(xray(32, 38, 0.2545, "a", (0, 0, 440, 628), glow=False))
    caption(88, "Hand X-ray", ["any size or shape"])
    arrow(156, 196)
    body.append(f'<rect x="208" y="38" width="160" height="160" rx="6" fill="#000000"/>'
                f'<rect x="232" y="38" width="112" height="160" fill="#0a1020"/>')
    body.append(xray(232, 38, 0.2545, "b", (0, 0, 440, 628), glow=False))
    body.append(f'<rect x="208.5" y="38.5" width="159" height="159" rx="6" fill="none" stroke="{t["axis"]}"/>')
    caption(288, "Padded, then resized", ["the hand keeps its shape,", "512 × 512 pixels"])
    arrow(380, 420)

    # ResNet-50: maps get smaller and deeper
    x = 434
    for size, depth in [(150, 10), (116, 14), (86, 20), (60, 28), (38, 40)]:
        body.append(f'<rect x="{x}" y="{mid - size / 2}" width="{depth}" height="{size}" rx="3" fill="{t["main"]}"/>')
        x += depth + 7
    caption(507, "ResNet-50", ["finds shapes and edges,", "pretrained on ImageNet"])
    arrow(590, 640)
    body.append(f'<circle cx="660" cy="{mid}" r="17" fill="{t["card"]}" stroke="{t["axis"]}" stroke-width="1.5"/>'
                f'<path d="M 652 {mid} H 668 M 660 {mid - 8} V {mid + 8}" stroke="{t["ink"]}" stroke-width="2"/>')
    body.append(f'<rect x="612" y="24" width="96" height="32" rx="16" fill="{t["girls"]}"/>')
    body.append(text(660, 45, "Boy or girl", 14, "#191919", "middle", 600))
    body.append(f'<path d="M 660 56 V {mid - 25}" stroke="{t["muted"]}" stroke-width="1.5"/>'
                f'<path d="M 655 {mid - 26} L 660 {mid - 18} L 665 {mid - 26} Z" fill="{t["muted"]}"/>')
    caption(660, "Joined", ["image features", "and sex"])
    arrow(684, 734)
    for k, size in enumerate((92, 40)):
        body.append(f'<rect x="{748 + 26 * k}" y="{mid - size / 2}" width="14" height="{size}" rx="3" fill="{t["main"]}"/>')
    caption(768, "Two layers", ["turn them into", "one number"])
    arrow(800, 844)
    body.append(f'<rect x="856" y="{mid - 38}" width="120" height="76" rx="10" fill="{t["card"]}" stroke="{t["line"]}"/>')
    body.append(text(916, mid + 1, "Bone age", 18, t["ink"], "middle", 700))
    body.append(text(916, mid + 22, "in months", 14, t["muted"], "middle"))
    caption(916, "Prediction", ["compared with the", "radiology report"])
    return svg(w, h, "How the model works: the X-ray is padded to a square, resized, read by a ResNet-50, "
                     "joined with the child’s sex, and turned into a bone age in months", body)


# ---------------------------------------------------------------- charts

def model_errors(t, rows):
    """rows: (label, error, is the final model)"""
    left, right, top, step = 268, 850, 84, 40
    h = top + step * len(rows) + 14
    scale = (right - left) / max(v for _, v, _ in rows)
    body = [text(0, 24, "The final model is off by about 6 months, against 34 for guessing the average",
                 18, t["ink"], weight=600),
            text(0, 48, "Average error in months on RSNA’s 1,425 separate X-rays. Shorter is better.", 14, t["muted"])]
    for k, (label, v, final) in enumerate(rows):
        y, width = top + step * k, v * scale
        body.append(text(left - 14, y + 16, label, 14, t["ink"], "end", 700 if final else 400))
        body.append(f'<path d="M {left} {y} h {width - 4:.1f} q 4 0 4 4 v 14 q 0 4 -4 4 h {4 - width:.1f} Z" '
                    f'fill="{t["main"] if final else t["other"]}"/>')
        body.append(text(left + width + 9, y + 16, f"{v:.1f}" if v > 20 else f"{v:.2f}", 14, t["ink"],
                         weight=700 if final else 400))
    body.append(f'<path d="M {left} {top - 8} V {h - 14}" stroke="{t["axis"]}"/>')
    return svg(920, h, "Average error of each model in months: "
               + ", ".join(f"{a} {v:.2f}" for a, v, _ in rows), body)


def legend(t, x, y):
    return [f'<rect x="{x}" y="{y - 11}" width="12" height="12" rx="2" fill="{t["boys"]}"/>', text(x + 18, y, "Boys", 14, t["ink"]),
            f'<rect x="{x + 72}" y="{y - 11}" width="12" height="12" rx="2" fill="{t["girls"]}"/>',
            text(x + 90, y, "Girls", 14, t["ink"])]


def by_age(df):
    """Number of X-rays and average signed error for boys and girls in two-year groups."""
    df = df.assign(band=df.boneage // 24, sex=np.where(df.male == 1, "boys", "girls"), error=df.pred - df.boneage)
    table = df.groupby(["band", "sex"]).error.agg(images="size", mean_error="mean").unstack("sex")
    table.index = [f"{2 * b}–{2 * b + 2}" for b in table.index]
    table.columns = [f"{sex}_{what}" for what, sex in table.columns]
    return table


def errors_by_age(t, table):
    """Average signed error in each two-year group with at least 10 X-rays."""
    table = table[(table.boys_images >= 10) & (table.girls_images >= 10)]
    left, right, zero, unit = 64, 900, 262, 17
    band = (right - left) / len(table)
    body = [text(0, 24, "It guesses too old for the youngest boys and too young for girls aged 12 to 14",
                 18, t["ink"], weight=600),
            text(0, 48, "Average error in months on RSNA’s separate X-rays, final model. Above zero means the guess is too old.", 14, t["muted"]),
            *legend(t, 0, 78)]
    for v in (-8, -4, 4, 8):
        y = zero - v * unit
        body.append(f'<path d="M {left} {y} H {right}" stroke="{t["grid"]}"/>')
        body.append(text(left - 12, y + 4, f"{v:+d}".replace("-", "−"), 13, t["muted"], "end"))
    body.append(text(left - 12, zero + 4, "0", 13, t["muted"], "end"))
    for k, (age, r) in enumerate(table.iterrows()):
        cx = left + band * (k + 0.5)
        for sex, x in (("boys", cx - 25), ("girls", cx + 1)):
            v = round(r[f"{sex}_mean_error"], 1) + 0.0
            size = max(abs(v) * unit, 1.5)
            s, c = (-1, 4) if v >= 0 else (1, 4)
            c = min(c, size)
            body.append(f'<path d="M {x:.1f} {zero} v {s * (size - c):.1f} q 0 {s * c:.1f} {c:.1f} {s * c:.1f} '
                        f'h {24 - 2 * c:.1f} q {c:.1f} 0 {c:.1f} {-s * c:.1f} V {zero} Z" fill="{t[sex]}"/>')
        body.append(text(cx, 432, age, 13, t["muted"], "middle"))
    body.append(f'<path d="M {left} {zero} H {right}" stroke="{t["axis"]}"/>')
    body.append(text((left + right) / 2, 456, "True bone age, years", 13, t["muted"], "middle"))
    return svg(920, 468, "Average signed error by true bone age for boys and girls", body)


def learning_curve(t, stages):
    """stages: the 256 px and then the 512 px training history of the final model."""
    left, right, top, bottom = 48, 800, 96, 372
    both = pd.concat(stages, ignore_index=True)
    n, first = len(both), len(stages[0])
    high = math.ceil(max(both["all"].max(), both.train.max()) / 2) * 2
    X = lambda k: left + (right - left) * k / (n - 1)
    Y = lambda v: bottom - (bottom - top) * (v - 4) / (high - 4)
    body = [text(0, 24, "Error falls in both stages of training", 18, t["ink"], weight=600),
            text(0, 48, "Average error in months after each pass over the training X-rays.", 14, t["muted"])]
    for v in range(4, high + 1, 2):
        body.append(f'<path d="M {left} {Y(v):.1f} H {right}" stroke="{t["grid"]}"/>')
        body.append(text(left - 12, Y(v) + 4, str(v), 13, t["muted"], "end"))
    x = (X(first - 1) + X(first)) / 2
    body.append(f'<path d="M {x:.1f} {top - 14} V {bottom}" stroke="{t["muted"]}" stroke-dasharray="6 4" stroke-width="1.5"/>')
    body.append(text(x - 10, top - 4, "256 px images", 13, t["muted"], "end") + text(x + 10, top - 4, "512 px images", 13, t["muted"]))
    ends = {}
    for column, color, name in (("train", t["train"], "Training"), ("all", t["main"], "Validation")):
        for part in (range(first), range(first, n)):
            points = " ".join(f"{X(k):.1f},{Y(both[column][k]):.1f}" for k in part)
            body.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2" stroke-linejoin="round"/>')
        y = Y(both[column][n - 1])
        body.append(f'<circle cx="{X(n - 1):.1f}" cy="{y:.1f}" r="5" fill="{color}" stroke="{t["page"]}" stroke-width="2"/>')
        ends[name] = (y, both[column][n - 1])
    gap = 20 - abs(ends["Training"][0] - ends["Validation"][0])
    for name, (y, v) in ends.items():
        other = ends["Training" if name == "Validation" else "Validation"][0]
        y += (1 if y > other else -1) * max(gap, 0) / 2
        body.append(text(right + 12, y + 5, f"{name} {v:.1f}", 14, t["ink"], weight=600))
    for k in range(n):
        if (k + 1) % 5 == 0 or k == 0:
            body.append(text(X(k), bottom + 24, str(k + 1), 13, t["muted"], "middle"))
    body.append(text((left + right) / 2, bottom + 48, "Epoch", 13, t["muted"], "middle"))
    return svg(920, bottom + 60, "Training and validation error after each epoch", body)


def predicted_vs_true(t, df):
    left, top, side = 60, 88, 520
    S = lambda v: v / 240 * side
    mae = (df.pred - df.boneage).abs()
    body = [text(0, 24, "Most guesses land close to the true bone age", 18, t["ink"], weight=600),
            text(0, 48, f"{len(df):,} X-rays from RSNA’s separate set, final model. On the line, the guess is exact.", 14, t["muted"]),
            *legend(t, left + side - 126, 78)]
    for v in range(0, 241, 48):
        body.append(f'<path d="M {left} {top + side - S(v):.1f} H {left + side} M {left + S(v):.1f} {top} V {top + side}" '
                    f'stroke="{t["grid"]}"/>')
        body.append(text(left - 10, top + side - S(v) + 4, str(v // 12), 13, t["muted"], "end"))
        body.append(text(left + S(v), top + side + 20, str(v // 12), 13, t["muted"], "middle"))
    for male, color in ((1, t["boys"]), (0, t["girls"])):
        dots = "".join(f"M{left + S(a):.1f} {top + side - S(b):.1f}h0" for a, b in
                       df.loc[df.male == male, ["boneage", "pred"]].clip(0, 240).to_numpy())
        body.append(f'<path d="{dots}" stroke="{color}" stroke-width="6" stroke-linecap="round" opacity="0.45"/>')
    body.append(f'<path d="M {left} {top + side} L {left + side} {top}" stroke="{t["ink"]}" stroke-width="1.5"/>')
    body.append(text(left + side / 2, top + side + 46, "True bone age, years", 13, t["muted"], "middle"))
    body.append(f'<text transform="translate(16 {top + side / 2}) rotate(-90)" font-size="13" fill="{t["muted"]}" '
                f'text-anchor="middle">Predicted bone age, years</text>')
    x = left + side + 44
    for k, (big, small) in enumerate([(f"{100 * (mae <= 6).mean():.0f}%", "within 6 months"),
                                      (f"{100 * (mae <= 12).mean():.0f}%", "within 1 year"),
                                      (f"{100 * (mae <= 24).mean():.0f}%", "within 2 years")]):
        body.append(text(x, top + 60 + 112 * k, big, 40, t["ink"], weight=700))
        body.append(text(x, top + 86 + 112 * k, small, 15, t["muted"]))
    return svg(920, top + side + 60, "Predicted against true bone age", body)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--outputs", default="outputs")
    p.add_argument("--to", default=str(Path(__file__).parent / "figures"))
    a = p.parse_args()
    runs, to = Path(a.outputs), Path(a.to)
    to.mkdir(parents=True, exist_ok=True)
    history = {n: pd.read_csv(runs / n / "history.csv") for n in ("r256", "r512")}
    hours = (history["r256"].minutes.sum() + history["r512"].minutes.sum()) / 60
    test = pd.read_csv(runs / "r512" / "test_predictions.csv")
    scores = pd.read_csv(runs / "test_results.csv", index_col="model")["all"]
    rows = [("Always guess the average", scores["always the average"], False),
            ("256 px, sex hidden", scores["r256n"], False), ("512 px, sex hidden", scores["r512n"], False),
            ("256 px", scores["r256"], False), ("512 px (final model)", scores["r512"], True)]

    (to / "banner.svg").write_text(banner(scores["r512"], len(test), hours), encoding="utf-8")
    for name, t in THEMES.items():
        figures = {"pipeline": pipeline(t), "model-errors": model_errors(t, rows),
                   "errors-by-age": errors_by_age(t, by_age(test)),
                   "learning-curve": learning_curve(t, [history["r256"], history["r512"]]),
                   "predicted-vs-true": predicted_vs_true(t, test)}
        for figure, content in figures.items():
            (to / f"{figure}-{name}.svg").write_text(content, encoding="utf-8")
    print(f"Figures saved in {to}")


if __name__ == "__main__":
    main()
