import numpy as np
import torch

from tumourmri.data import normalise, patient_split, to_regions
from tumourmri.metrics import dice
from tumourmri.model import build_model


def test_regions_are_nested():
    label = np.array([0, 1, 2, 3])
    r = to_regions(label)
    assert r.shape == (3, 4)
    assert r[0].tolist() == [0, 1, 1, 1]  # whole tumour
    assert r[1].tolist() == [0, 0, 1, 1]  # tumour core
    assert r[2].tolist() == [0, 0, 0, 1]  # enhancing


def test_normalise_uses_brain_voxels_only():
    img = np.zeros((1, 4, 4, 4), np.float32)
    img[0, 0, 0, :3] = [1.0, 3.0, 5.0]
    out = normalise(img)
    brain = out[img != 0]
    assert np.allclose(brain.mean(), 0, atol=1e-5)
    assert np.allclose(brain.std(), 1, atol=1e-3)
    assert (out[img == 0] == 0).all()


def test_split_is_by_patient_and_fixed():
    ids = [f"BRATS_{i:03d}" for i in range(100)]
    a, b = patient_split(ids, seed=0), patient_split(ids, seed=0)
    assert a == b
    assert [len(a[k]) for k in ("train", "tune", "test")] == [70, 15, 15]
    assert not set(a["train"]) & set(a["test"])


def test_dice():
    p = np.array([[1, 1, 0, 0]])
    t = np.array([[1, 0, 0, 0]])
    assert np.isclose(dice(p, t)[0], 2 / 3)
    assert np.isnan(dice(np.zeros((1, 4)), np.zeros((1, 4)))[0])  # empty both: undefined


def test_model_shape():
    m = build_model()
    assert m(torch.zeros(1, 4, 32, 32, 32)).shape == (1, 3, 32, 32, 32)
