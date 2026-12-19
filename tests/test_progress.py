import json

import pandas as pd

from progress import render


def test_render_stages(tmp_path):
    data, runs = tmp_path / "data", tmp_path / "runs"
    (data / "prepared").mkdir(parents=True)
    for i in range(242):
        (data / "prepared" / f"BRATS_{i:03d}_lab.npy").touch()
    out = render(data, runs)
    assert "242/484" in out and "not started" in out

    run = runs / "r1"
    run.mkdir(parents=True)
    (run / "config.json").write_text(json.dumps({"epochs": "10"}))
    pd.DataFrame({"epoch": [1, 2], "train_s": [60, 60], "val_s": [None, 30],
                  "tune_wt": [None, .8], "tune_tc": [None, .7], "tune_et": [None, .6]}).to_csv(run / "history.csv", index=False)
    out = render(data, runs)
    assert "epoch 2/10" in out and "0h 10m left" in out and "0.700" in out
