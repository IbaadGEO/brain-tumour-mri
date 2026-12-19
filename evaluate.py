"""Score the best checkpoint once on the test patients and save three example cases.

usage: python evaluate.py --data data/prepared --run runs/<name>
writes RUN/test_dice.csv and examples/<good|typical|hard>.npz (FLAIR, T1gd, reference and model labels)
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from train import load_case, predict_case
from tumourmri.metrics import dice
from tumourmri.model import build_model
from tumourmri.report import pick_examples, to_grey

FLAIR, T1GD = 0, 2  # MSD channel order: FLAIR, T1w, T1gd, T2w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--examples", type=Path, default=Path("examples"))
    a = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model().to(device)
    model.load_state_dict(torch.load(a.run / "checkpoints" / "best.pt", map_location=device, weights_only=True)["model"])
    model.eval()

    cases = pd.read_csv(a.data / "cases.csv")
    ids = cases.loc[cases.split == "test", "patient"].tolist()
    rows, preds = [], {}
    for i, pid in enumerate(ids, 1):
        c = load_case(a.data, pid)
        p = predict_case(model, c["img"], device)
        rows.append([pid, *dice(p, c["lab"]), *c["lab"].reshape(3, -1).sum(1), *p.reshape(3, -1).sum(1)])
        preds[pid] = p
        print(f"{i}/{len(ids)} {pid} wt {rows[-1][1]:.3f}", flush=True)
    df = pd.DataFrame(rows, columns=["patient", "wt", "tc", "et", "ref_wt_vox", "ref_tc_vox", "ref_et_vox",
                                     "pred_wt_vox", "pred_tc_vox", "pred_et_vox"])
    df.to_csv(a.run / "test_dice.csv", index=False, float_format="%.4f")

    picks = pick_examples(df)
    a.examples.mkdir(exist_ok=True)
    for kind, pid in picks.items():
        img = np.load(a.data / f"{pid}_img.npy").astype(np.float32)
        lab = np.load(a.data / f"{pid}_lab.npy")
        p = preds[pid]
        model_lab = np.where(p[2], 3, np.where(p[1], 2, np.where(p[0], 1, 0))).astype(np.uint8)  # nested, like the reference
        np.savez_compressed(a.examples / f"{kind}.npz", flair=to_grey(img[FLAIR]), t1gd=to_grey(img[T1GD]),
                            ref=lab.astype(np.uint8), model=model_lab)
    rec = df.set_index("patient")
    meta = {k: {"patient": v, **{r: None if np.isnan(rec.at[v, r]) else round(float(rec.at[v, r]), 3)
                                 for r in ("wt", "tc", "et")}} for k, v in picks.items()}
    (a.examples / "examples.json").write_text(json.dumps(meta, indent=1))
    print(df[["wt", "tc", "et"]].describe().round(3))


if __name__ == "__main__":
    main()
