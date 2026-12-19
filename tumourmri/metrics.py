import numpy as np


def dice(pred: np.ndarray, true: np.ndarray) -> np.ndarray:
    """Dice per region (first axis). NaN when both masks are empty."""
    p = pred.reshape(len(pred), -1).astype(bool)
    t = true.reshape(len(true), -1).astype(bool)
    denom = p.sum(1) + t.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(denom == 0, np.nan, 2 * (p & t).sum(1) / denom)
