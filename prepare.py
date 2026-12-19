"""Convert MSD Task01 NIfTI scans to brain-cropped, normalised .npy files plus a patient split.

usage: python prepare.py SRC_DIR OUT_DIR   (SRC_DIR holds imagesTr/ and labelsTr/)
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

from tumourmri.data import normalise, patient_split


def brain_box(img: np.ndarray) -> tuple[slice, ...]:
    nz = np.argwhere(img.any(0))
    lo, hi = nz.min(0), nz.max(0) + 1
    return tuple(slice(a, b) for a, b in zip(lo, hi))


def convert(f: Path, out: Path) -> dict:
    pid = f.name.removesuffix(".nii.gz")
    lab = np.asarray(nib.load(f.parent.parent / "labelsTr" / f.name).dataobj).astype(np.uint8)
    img = np.moveaxis(np.asarray(nib.load(f).dataobj, dtype=np.float32), -1, 0)  # (4, X, Y, Z)
    assert img.shape[1:] == lab.shape, pid
    box = brain_box(img)
    np.save(out / f"{pid}_img.npy", normalise(img[(slice(None),) + box]).astype(np.float16))
    np.save(out / f"{pid}_lab.npy", lab[box])  # written last: its presence marks the case done
    print(pid, flush=True)
    return {"patient": pid, "x0": box[0].start, "y0": box[1].start, "z0": box[2].start,
            **{f"n_label{k}": int((lab == k).sum()) for k in (1, 2, 3)}}


def main(src: Path, out: Path, workers: int = 6):
    out.mkdir(parents=True, exist_ok=True)
    files = sorted((src / "imagesTr").glob("BRATS_*.nii.gz"))
    with ProcessPoolExecutor(workers) as ex:
        rows = list(ex.map(convert, files, [out] * len(files)))
    meta = pd.DataFrame(rows)
    split = patient_split(meta.patient.tolist(), seed=0)
    meta["split"] = meta.patient.map({p: k for k, ps in split.items() for p in ps})
    meta.to_csv(out / "cases.csv", index=False)
    print(meta.split.value_counts().to_dict())


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
