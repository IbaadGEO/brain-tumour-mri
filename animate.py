"""Animated WebPs for the README from one example test patient (CC BY-SA 4.0 scans).

usage: python animate.py [examples/typical.npz] [docs/media]
writes sweep.webp (axial slices with both outlines) and surface.webp (rotating 3D regions)
"""
import io
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from PIL import Image

from tumourmri.data import REGIONS, to_regions
from tumourmri.view import surface

ROOT = Path(__file__).parent
BG, TXT, MUTED = "#0b0f13", "#e8e4da", "#8b949a"
REF, MODEL = "#56c7b8", "#f2c94c"
REGION_COLOURS = ("#56c7b8", "#f2c94c", "#9b7cf2")  # whole tumour, core, enhancing: distinct under colour blindness


def grab(fig) -> Image.Image:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100, facecolor=BG)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def save_webp(frames, out: Path, ms: int):
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=ms, loop=0, quality=80, method=6)


def sweep(e, out: Path):
    ref, model = to_regions(e["ref"]), to_regions(e["model"])
    zs = np.nonzero(ref[0].any((0, 1)))[0]
    z_range = list(range(max(zs[0] - 4, 0), min(zs[-1] + 5, ref.shape[3]), 2))
    frames = []
    for z in z_range + z_range[::-1][1:-1]:  # up, then back down
        fig, axes = plt.subplots(1, 2, figsize=(9, 5), facecolor=BG)
        for ax, scan, r, title in ((axes[0], "flair", 0, "FLAIR · whole tumour"), (axes[1], "t1gd", 2, "T1gd · enhancing tumour")):
            ax.imshow(e[scan][:, :, z].T, cmap="gray", origin="lower", vmin=0, vmax=255)
            for mask, colour, style in ((ref[r], REF, "solid"), (model[r], MODEL, "dashed")):
                if mask[:, :, z].any():
                    ax.contour(mask[:, :, z].T, [0.5], colors=colour, linewidths=1.6, linestyles=style)
            ax.set_title(title, color=TXT, fontsize=12, loc="left")
            ax.set_axis_off()
        fig.text(0.02, 0.03, f"slice {z} of {ref.shape[3]} (1 mm)   ", color=MUTED, fontsize=10, family="monospace")
        fig.text(0.98, 0.03, "reference: teal, solid   model: yellow, dashed", color=MUTED, fontsize=10, ha="right")
        fig.subplots_adjust(left=0.01, right=0.99, top=0.92, bottom=0.08, wspace=0.03)
        frames.append(grab(fig))
        plt.close(fig)
    save_webp(frames, out, 90)


def mesh(ax, mask, colour, alpha, step=2):
    m = surface(mask, step)
    if m is not None:
        v, f = m
        ax.add_collection3d(Poly3DCollection(v[f], facecolor=colour, edgecolor="none", alpha=alpha))


def rotate(e, out: Path, n=48):  # n frames per full turn
    ref, model = to_regions(e["ref"]), to_regions(e["model"])
    brain = e["flair"] > 0
    shape = np.array(brain.shape)
    frames = []
    for i in range(n):
        fig = plt.figure(figsize=(9, 4.8), facecolor=BG)
        for k, (regions, title) in enumerate(((ref, "Reference"), (model, "Model"))):
            ax = fig.add_subplot(1, 2, k + 1, projection="3d", facecolor=BG)
            ax.computed_zorder = False  # draw outside-in, so inner regions always show through the outer ones
            mesh(ax, brain, MUTED, 0.05, step=4)
            for r in range(3):
                mesh(ax, regions[r], REGION_COLOURS[r], (0.18, 0.55, 0.95)[r])
            ax.set(xlim=(0, shape[0]), ylim=(0, shape[1]), zlim=(0, shape[2]))
            ax.set_box_aspect(shape, zoom=1.45)
            ax.view_init(elev=18, azim=-60 + 360 * i / n)
            ax.set_axis_off()
            ax.set_title(title, color=TXT, fontsize=12)
        for j, (name, c) in enumerate(zip(REGIONS, REGION_COLOURS)):
            fig.text(0.03 + j * 0.2, 0.04, f"■ {name}", color=c, fontsize=10)
        fig.subplots_adjust(left=0, right=1, top=0.93, bottom=0.08, wspace=0)
        frames.append(grab(fig))
        plt.close(fig)
    save_webp(frames, out, 80)


def main(example: Path = ROOT / "examples" / "typical.npz", out: Path = ROOT / "docs" / "media"):
    e = np.load(example)
    out.mkdir(parents=True, exist_ok=True)
    sweep(e, out / "sweep.webp")
    rotate(e, out / "surface.webp")


if __name__ == "__main__":
    main(*(Path(p) for p in sys.argv[1:3]))
