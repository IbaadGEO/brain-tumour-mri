import numpy as np
import pandas as pd

from tumourmri.report import bootstrap_ci, pick_examples, to_grey


def test_bootstrap_ci_brackets_the_mean_and_skips_nan():
    v = np.r_[np.linspace(0.6, 0.9, 50), np.nan]
    lo, hi = bootstrap_ci(v, n=500, seed=0)
    assert lo < np.nanmean(v) < hi
    assert 0.6 <= lo and hi <= 0.9


def test_bootstrap_ci_is_reproducible():
    v = np.random.default_rng(1).random(30)
    assert bootstrap_ci(v, seed=3) == bootstrap_ci(v, seed=3)


def test_pick_examples_takes_best_median_worst_whole_tumour():
    df = pd.DataFrame({"patient": list("abcde"), "wt": [0.5, 0.9, 0.7, 0.95, 0.8]})
    assert pick_examples(df) == {"good": "d", "typical": "e", "hard": "a"}


def test_to_grey_maps_brain_to_bytes_and_keeps_background_black():
    img = np.zeros((8, 8, 8), np.float32)
    img[2:6, 2:6, 2:6] = np.random.default_rng(0).normal(size=(4, 4, 4))
    g = to_grey(img)
    assert g.dtype == np.uint8
    assert (g[img == 0] == 0).all()
    assert g[img != 0].max() == 255
