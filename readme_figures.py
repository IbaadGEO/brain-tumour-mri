"""Draw the README's case films (three example patients) and the enhancing-tumour size chart."""
import base64
import csv
import io
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).parent
MEDIA = HERE / "docs/media"
FONT = HERE / "static/fonts/barlow-semi-condensed-latin-500-normal.woff2"
STYLE = ('<style>@font-face{font-family:B;src:url(data:font/woff2;base64,'
         + base64.b64encode(FONT.read_bytes()).decode() + ')}</style>')
FILM = dict(bg="#0b0f13", ink="#e8e4da", soft="#a9b2b9", line="#2b333b", expert="#56c7b8", model="#f2c94c")
THEMES = {
    "dark": FILM,
    "light": dict(bg="#f4f7f6", ink="#14201e", soft="#53615f", line="#d3dcda", expert="#0b7f70", model="#c08a00"),
}


def svg(width, height, c, body):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" font-family="B,sans-serif" font-size="22">'
            f'{STYLE}<rect width="{width}" height="{height}" rx="6" fill="{c["bg"]}"/>{body}</svg>')


def film(name, dice):
    """One FLAIR slice, tinted where only one of the outlines covers it, with the whole-tumour volumes beside it."""
    z = np.load(HERE / f"examples/{name}.npz")
    expert, model = z["ref"] > 0, z["model"] > 0
    k = int((expert ^ model).sum((0, 1)).argmax())  # the slice where the two outlines disagree most
    grey = np.repeat(z["flair"][:, :, k, None], 3, 2).astype(float)
    a, b = expert[:, :, k], model[:, :, k]
    for mask, colour in ((a & ~b, (86, 199, 184)), (b & ~a, (242, 201, 76))):
        grey[mask] = grey[mask] * 0.3 + np.array(colour) * 0.7
    im = Image.fromarray(np.rot90(grey).astype("uint8"))
    im = im.resize((round(im.width * 3), round(im.height * 3)), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "webp", quality=88)
    ml = lambda m: m.sum() / 1000  # 1 mm voxels
    both, only_e, only_m = ml(expert & model), ml(expert & ~model), ml(model & ~expert)
    assert abs(2 * both / (2 * both + only_e + only_m) - dice) < 0.002, name
    c, w = FILM, 560 / (both + only_e + only_m)
    x0 = 570
    left, mid, right = x0, x0 + only_e * w, x0 + (only_e + both) * w
    bar = lambda x, y, vol, col, op=1: f'<rect x="{x:.1f}" y="{y}" width="{vol * w:.1f}" height="44" fill="{col}" opacity="{op}"/>'
    body = (f'<image href="data:image/webp;base64,{base64.b64encode(buf.getvalue()).decode()}" x="30" y="25" width="{im.width}" height="{im.height}"/>'
            f'<g fill="{c["ink"]}"><text x="{x0}" y="70" font-size="34">Match score (Dice) {dice:.2f}</text>'
            f'<text x="{x0}" y="150">Expert outline, {both + only_e:.1f} ml</text><text x="{mid + 8:.0f}" y="274">Model outline, {both + only_m:.1f} ml</text></g>'
            + bar(left, 164, both + only_e, c["expert"]) + bar(mid, 288, both + only_m, c["model"])
            + f'<path d="M{mid:.1f} 208V288M{right:.1f} 208V288" stroke="{c["ink"]}" stroke-dasharray="4 4"/>'
            f'<g fill="{c["soft"]}"><text x="{x0}" y="384">Shared by both: {both:.1f} ml (untinted)</text>'
            f'<text x="{x0}" y="416">Expert only: {only_e:.1f} ml. Model only: {only_m:.1f} ml.</text></g>')
    return svg(1200, im.height + 50, c, body)


def size_chart(c):
    """Each test patient's enhancing-tumour Dice against how much enhancing tumour the experts marked."""
    with open(HERE / "runs/2026-12-18/test_dice.csv", encoding="utf-8") as f:
        rows = [(float(r["et"]), float(r["ref_et_vox"]) / 1000) for r in csv.DictReader(f) if r["et"] not in ("", "nan")]
    assert len(rows) == 71 and sum(d < 0.5 and v < 1 for d, v in rows) == 9 and sum(d < 0.5 for d, _ in rows) == 10
    x = lambda v: 200 + (np.log10(v) + 2) * 225
    y = lambda d: 430 - d * 340
    out = [f'<rect x="{x(.01)}" y="80" width="{x(1) - x(.01)}" height="350" fill="{c["line"]}" opacity=".45"/><g fill="{c["soft"]}">'
           f'<text x="40" y="46">Enhancing tumour: match score against how much the experts marked</text><text x="{x(1) - 12}" y="110" text-anchor="end">under 1 ml</text>']
    for d in (0, 0.5, 1):
        out.append(f'<path d="M110 {y(d)}H1150" stroke="{c["line"]}"/><text x="40" y="{y(d) + 7}">{d}</text>')
    for v, name in ((0.01, "0.01"), (0.1, "0.1"), (1, "1"), (10, "10"), (100, "100 ml")):
        out.append(f'<text x="{x(v):.0f}" y="466" text-anchor="middle">{name}</text>')
    out.append('<text x="130" y="466" text-anchor="middle">none</text></g>')
    seen = 0
    for d, v in rows:
        px = x(v) if v else 122 + 18 * (seen := seen + 1) - 18
        out.append(f'<circle cx="{px:.1f}" cy="{y(d):.1f}" r="7" fill="{c["model"]}" stroke="{c["bg"]}" stroke-width="2"/>')
    return svg(1200, 490, c, "".join(out))


if __name__ == "__main__":
    for name, dice in (("hard", 0.593), ("typical", 0.907), ("good", 0.970)):
        (MEDIA / f"film-{name}.svg").write_text(film(name, dice), encoding="utf-8")
    for theme, colours in THEMES.items():
        (MEDIA / f"size-{theme}.svg").write_text(size_chart(colours), encoding="utf-8")
