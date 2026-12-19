import numpy as np
import pandas as pd


def bootstrap_ci(values, n: int = 1000, seed: int = 0, level: float = 0.95) -> tuple[float, float]:
    """Interval for the mean Dice from resampling whole patients. NaN (region absent in both) is skipped."""
    v = np.asarray(values, float)
    v = v[~np.isnan(v)]
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), (n, len(v)))].mean(1)
    a = (1 - level) / 2
    return float(np.quantile(means, a)), float(np.quantile(means, 1 - a))


def pick_examples(df: pd.DataFrame) -> dict[str, str]:
    """Best, median and worst test patient by whole-tumour Dice."""
    s = df.sort_values("wt").reset_index(drop=True)
    return {"good": s.patient.iloc[-1], "typical": s.patient.iloc[len(s) // 2], "hard": s.patient.iloc[0]}


def to_grey(img: np.ndarray) -> np.ndarray:
    """One z-scored channel to uint8, stretched over the 0.5–99.5th brain percentiles; background stays 0."""
    brain = img != 0
    lo, hi = np.percentile(img[brain], [0.5, 99.5])
    g = np.clip((img - lo) / (hi - lo), 0, 1) * 254 + 1
    return np.where(brain, np.rint(g), 0).astype(np.uint8)
