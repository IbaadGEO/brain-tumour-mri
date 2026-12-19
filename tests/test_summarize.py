import json

import numpy as np
import pandas as pd

import summarize


def _fake_run(tmp_path):
    run, ex = tmp_path / "run", tmp_path / "examples"
    run.mkdir(), ex.mkdir()
    rng = np.random.default_rng(0)
    pd.DataFrame({"patient": [f"BRATS_{i:03d}" for i in range(20)], "wt": rng.uniform(0.7, 0.95, 20),
                  "tc": rng.uniform(0.5, 0.9, 20), "et": np.r_[rng.uniform(0.4, 0.9, 19), np.nan],
                  "ref_et_vox": np.r_[[0, 300], np.full(18, 5000)]}
                 ).to_csv(run / "test_dice.csv", index=False)
    pd.DataFrame({"epoch": range(1, 11), "loss": np.linspace(1, 0.3, 10),
                  "tune_wt": [np.nan] * 4 + [0.8] + [np.nan] * 4 + [0.85],
                  "tune_tc": [np.nan] * 4 + [0.6] + [np.nan] * 4 + [0.7],
                  "tune_et": [np.nan] * 4 + [0.6] + [np.nan] * 4 + [0.72]}).to_csv(run / "history.csv", index=False)
    lab = np.zeros((20, 24, 16), np.uint8)
    lab[6:14, 8:16, 5:11] = 1
    lab[8:12, 10:14, 6:10] = 3
    meta = {}
    for kind in ("good", "typical", "hard"):
        grey = rng.integers(1, 255, lab.shape).astype(np.uint8)
        prob = (np.stack([lab > 0, lab >= 2, lab == 3]) * 230).astype(np.uint8)
        np.savez_compressed(ex / f"{kind}.npz", flair=grey, t1gd=grey, ref=lab, model=lab, prob=prob)
        meta[kind] = {"patient": "BRATS_001", "wt": 0.9, "tc": 0.8, "et": None}
    (ex / "examples.json").write_text(json.dumps(meta))
    return run, ex


def test_summarize_writes_table_and_charts(tmp_path):
    run, ex = _fake_run(tmp_path)
    summarize.main(run, ex)
    md = (run / "results.md").read_text(encoding="utf-8")
    assert "Whole tumour" in md and "20" in md
    assert "19" in md  # enhancing tumour scored on 19 patients, one had none
    assert "at least 1 ml" in md
    for name in ("dice_by_region.png", "training.png", "examples.png"):
        assert (run / name).stat().st_size > 1000
