"""Train the 3D U-Net on converted scans.

usage: python train.py --data data/prepared --out runs/<name> [--epochs N]
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from monai.inferers import sliding_window_inference
from monai.losses import DiceCELoss
from monai.transforms import (Compose, RandCropByPosNegLabeld, RandFlipd, RandScaleIntensityd,
                              RandShiftIntensityd, SpatialPadd)
from torch.utils.data import DataLoader, Dataset

from tumourmri.data import to_regions
from tumourmri.metrics import dice
from tumourmri.model import build_model

ROI = (128, 128, 128)


def load_case(data: Path, pid: str) -> dict:
    img = np.load(data / f"{pid}_img.npy").astype(np.float32)
    lab = np.load(data / f"{pid}_lab.npy")
    return {"img": img, "lab": to_regions(lab).astype(np.float32)}


class Crops(Dataset):
    def __init__(self, data: Path, ids: list[str], crops: int):
        self.data, self.ids = data, ids
        self.tf = Compose([
            SpatialPadd(["img", "lab"], ROI),
            RandCropByPosNegLabeld(["img", "lab"], "lab", ROI, pos=2, neg=1, num_samples=crops),
            RandFlipd(["img", "lab"], 0.5, 0), RandFlipd(["img", "lab"], 0.5, 1),
            RandFlipd(["img", "lab"], 0.5, 2),
            RandScaleIntensityd("img", 0.1, 1.0), RandShiftIntensityd("img", 0.1, prob=1.0),
        ])

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        return self.tf(load_case(self.data, self.ids[i]))


def collate(batch):  # each item is a list of crops
    flat = [c for item in batch for c in item]
    return torch.stack([torch.as_tensor(c["img"]) for c in flat]), torch.stack([torch.as_tensor(c["lab"]) for c in flat])


@torch.no_grad()
def predict_prob(model, img: np.ndarray, device: str) -> np.ndarray:
    """Sigmoid confidence per region, (3, x, y, z) float32."""
    x = torch.as_tensor(img[None]).to(device)
    with torch.no_grad(), torch.autocast(device, dtype=torch.bfloat16):
        logits = sliding_window_inference(x, ROI, 2, model, overlap=0.25)
    return torch.sigmoid(logits[0].float()).cpu().numpy()


def predict_case(model, img: np.ndarray, device: str) -> np.ndarray:
    return (predict_prob(model, img, device) > 0.5).astype(np.uint8)


def evaluate(model, data: Path, ids: list[str], device: str) -> pd.DataFrame:
    model.eval()
    rows = []
    for pid in ids:
        c = load_case(data, pid)
        rows.append([pid, *dice(predict_case(model, c["img"], device), c["lab"])])
    return pd.DataFrame(rows, columns=["patient", "wt", "tc", "et"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--crops", type=int, default=2, help="random crops per case per epoch")
    ap.add_argument("--batch", type=int, default=1, help="cases per batch (x crops)")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--val-every", type=int, default=5)
    ap.add_argument("--max-cases", type=int, default=0, help="limit train cases (timing runs)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true", help="continue from checkpoints/last.pt")
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    device = "cuda"
    cases = pd.read_csv(a.data / "cases.csv")
    train_ids = cases.patient[cases.split == "train"].tolist()
    tune_ids = cases.patient[cases.split == "tune"].tolist()
    if a.max_cases:
        train_ids = train_ids[: a.max_cases]
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "checkpoints").mkdir(exist_ok=True)
    (a.out / "config.json").write_text(json.dumps({k: str(v) for k, v in vars(a).items()}, indent=1))

    ds = Crops(a.data, train_ids, a.crops)
    ds.tf.set_random_state(a.seed)
    dl = DataLoader(ds, a.batch, shuffle=True, num_workers=a.workers, collate_fn=collate,
                    persistent_workers=a.workers > 0)
    model = build_model().to(device)
    loss_fn = DiceCELoss(sigmoid=True)
    opt = torch.optim.AdamW(model.parameters(), a.lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)

    best, history, start = -1.0, [], 1
    last = a.out / "checkpoints" / "last.pt"
    if a.resume and last.exists():
        # shortcut: RNG state is not restored, so a resumed run's crops differ from an unbroken one
        ck = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        best, history, start = ck["best"], ck["history"], ck["epoch"] + 1
        print(f"resumed after epoch {ck['epoch']}", flush=True)
    for epoch in range(start, a.epochs + 1):
        model.train()
        t0, losses = time.time(), []
        for x, y in dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device, dtype=torch.bfloat16):
                loss = loss_fn(model(x), y)
            if not torch.isfinite(loss):  # stop early instead of wasting the run
                raise RuntimeError(f"non-finite loss at epoch {epoch}")
            loss.backward()
            opt.step()
            losses.append(loss.item())
        sched.step()
        row = {"epoch": epoch, "loss": float(np.mean(losses)), "train_s": round(time.time() - t0, 1)}
        if epoch % a.val_every == 0 or epoch == a.epochs:
            t1 = time.time()
            d = evaluate(model, a.data, tune_ids, device)[["wt", "tc", "et"]].mean()
            row.update({f"tune_{k}": round(v, 4) for k, v in d.items()}, val_s=round(time.time() - t1, 1))
            if d.mean() > best:
                best = d.mean()
                torch.save({"model": model.state_dict(), "epoch": epoch, "config": vars(a) | {"data": str(a.data), "out": str(a.out)}},
                           a.out / "checkpoints" / "best.pt")
        history.append(row)
        pd.DataFrame(history).to_csv(a.out / "history.csv", index=False)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "epoch": epoch, "best": best, "history": history}, last.with_suffix(".tmp"))
        last.with_suffix(".tmp").replace(last)  # atomic: a kill mid-save never corrupts last.pt
        print(row, flush=True)


if __name__ == "__main__":
    main()
