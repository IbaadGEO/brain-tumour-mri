"""Results table and charts from a scored run. Draws only summary numbers, plus the three example cases.

usage: python summarize.py runs/<name> [examples]
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from tumourmri.data import REGIONS
from tumourmri.report import bootstrap_ci

ROOT = Path(__file__).parent
KEYS = ("wt", "tc", "et")
REF, MODEL = "#56c7b8", "#f2c94c"


def table(df: pd.DataFrame) -> str:
    rows = ["| Region | Patients scored | Mean Dice [95% interval] | Median | Patients at 0.8 or above |",
            "|---|---|---|---|---|"]
    for k, name in zip(KEYS, REGIONS):
        v = df[k].dropna()
        lo, hi = bootstrap_ci(v)
        rows.append(f"| {name.capitalize()} | {len(v)} | {v.mean():.3f} [{lo:.3f}, {hi:.3f}] | {v.median():.3f} "
                    f"| {(v >= 0.8).sum()} of {len(v)} |")
    return "\n".join(rows)


def small_et_note(df: pd.DataFrame) -> str:
    """Enhancing-tumour Dice split at 1 ml (1,000 voxels) of reference enhancing tumour."""
    et = df.dropna(subset=["et"])
    big, low = et[et.ref_et_vox >= 1000], et[et.et < 0.5]
    lo, hi = bootstrap_ci(big.et)
    return (f"Enhancing tumour: {len(low)} patients scored below 0.5, and {(low.ref_et_vox < 1000).sum()} of them had "
            f"less than 1 ml of it in the reference ({(low.ref_et_vox == 0).sum()} had none). On the {len(big)} patients "
            f"with at least 1 ml, mean Dice is {big.et.mean():.3f} [{lo:.3f}, {hi:.3f}].")


def chart_dice(df, out):
    fig, ax = plt.subplots(figsize=(7, 3.6))
    rng = np.random.default_rng(0)
    for i, (k, name) in enumerate(zip(KEYS, REGIONS)):
        v = df[k].dropna().to_numpy()
        ax.scatter(i + rng.uniform(-0.18, 0.18, len(v)), v, s=12, alpha=0.7, color=f"C{i}", linewidths=0)
        lo, hi = bootstrap_ci(v)
        ax.errorbar(i + 0.32, v.mean(), [[v.mean() - lo], [hi - v.mean()]], fmt="o", color="#e8e4da", capsize=3, ms=4)
    ax.set_xticks(range(3), [r.capitalize() for r in REGIONS])
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("Dice on each test patient")
    ax.set_title("Test Dice by region: dots are patients, white is the mean with its 95% interval", fontsize=9, loc="left")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def chart_training(hist, out):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.2))
    a1.plot(hist.epoch, hist.loss, color="C0")
    a1.set(xlabel="epoch", ylabel="training loss (Dice + cross-entropy)")
    t = hist.dropna(subset=["tune_wt"])
    for i, (k, name) in enumerate(zip(KEYS, REGIONS)):
        a2.plot(t.epoch, t[f"tune_{k}"], marker="o", ms=3, color=f"C{i}", label=name)
    a2.set(xlabel="epoch", ylabel="mean Dice, tuning patients", ylim=(0, 1))
    a2.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def best_slice(lab: np.ndarray) -> int:
    return int((lab > 0).sum((0, 1)).argmax())


def axial(a: np.ndarray, z: int) -> np.ndarray:
    return a[:, :, z].T  # rows run posterior to anterior; drawn with origin="lower"


def chart_examples(examples: Path, out):
    meta = json.loads((examples / "examples.json").read_text())
    fig, axes = plt.subplots(3, 2, figsize=(7, 10.5))
    for row, kind in zip(axes, ("good", "typical", "hard")):
        e = np.load(examples / f"{kind}.npz")
        z = best_slice(e["ref"])
        for ax, chan, thr, region in ((row[0], "flair", 1, "whole tumour"), (row[1], "t1gd", 3, "enhancing tumour")):
            ax.imshow(axial(e[chan], z), cmap="gray", origin="lower")
            for lab, colour, style in ((e["ref"], REF, "solid"), (e["model"], MODEL, "dashed")):
                m = axial(lab >= thr, z)
                if m.any():
                    ax.contour(m, [0.5], colors=colour, linewidths=1.1, linestyles=style)
            ax.set_axis_off()
            d = meta[kind]["wt" if thr == 1 else "et"]
            ax.set_title(f"{kind}: {region}, {chan.upper().replace('T1GD', 'T1gd')}, Dice "
                         f"{'n/a' if d is None else f'{d:.2f}'}", fontsize=8, loc="left")
    fig.suptitle("Reference outline (teal, solid) and model outline (yellow, dashed), axial slice with the most tumour",
                 fontsize=8.5, x=0.02, ha="left")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main(run: Path, examples: Path = ROOT / "examples"):
    plt.style.use(ROOT / "observatory.mplstyle")
    df = pd.read_csv(run / "test_dice.csv")
    hist = pd.read_csv(run / "history.csv")
    best = hist.loc[hist[[f"tune_{k}" for k in KEYS]].mean(axis=1).idxmax()]
    md = [f"# Test results: {run.name}", "",
          f"{len(df)} unseen (test) patients, scored once with the checkpoint from epoch {int(best.epoch)}, "
          f"the epoch with the highest mean Dice on the tuning patients. Intervals come from resampling whole test "
          f"patients 1,000 times. A patient with no tumour of a region in both the reference and the prediction is "
          f"left out of that region's scores.", "", table(df), "", small_et_note(df), ""]
    (run / "results.md").write_text("\n".join(md), encoding="utf-8")
    chart_dice(df, run / "dice_by_region.png")
    chart_training(hist, run / "training.png")
    chart_examples(examples, run / "examples.png")
    print("\n".join(md))


if __name__ == "__main__":
    main(Path(sys.argv[1]), *(Path(p) for p in sys.argv[2:3]))
