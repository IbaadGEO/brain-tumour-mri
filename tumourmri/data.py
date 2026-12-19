import numpy as np

REGIONS = ("whole tumour", "tumour core", "enhancing tumour")


def to_regions(label: np.ndarray) -> np.ndarray:
    """MSD labels (0 bg, 1 oedema, 2 non-enhancing, 3 enhancing) -> nested WT/TC/ET masks."""
    return np.stack([label > 0, label >= 2, label == 3]).astype(np.uint8)


def normalise(img: np.ndarray) -> np.ndarray:
    """Z-score each channel over its non-zero (brain) voxels; background stays 0."""
    out = np.zeros_like(img, dtype=np.float32)
    for c in range(img.shape[0]):
        m = img[c] != 0
        v = img[c][m]
        out[c][m] = (v - v.mean()) / (v.std() + 1e-8)
    return out


def patient_split(ids: list[str], seed: int = 0, frac=(0.70, 0.15)) -> dict[str, list[str]]:
    ids = sorted(ids)
    order = np.random.default_rng(seed).permutation(len(ids))
    a = round(frac[0] * len(ids))
    b = a + round(frac[1] * len(ids))
    pick = lambda s: sorted(ids[i] for i in order[s])
    return {"train": pick(slice(0, a)), "tune": pick(slice(a, b)), "test": pick(slice(b, None))}
