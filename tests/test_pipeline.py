import numpy as np

from prepare import brain_box
from train import Crops, collate


def test_brain_box_crops_to_nonzero():
    img = np.zeros((4, 10, 10, 10), np.float32)
    img[2, 3:6, 4:9, 1:2] = 1
    assert brain_box(img) == (slice(3, 6), slice(4, 9), slice(1, 2))


def test_crops_shapes(tmp_path):
    np.save(tmp_path / "P1_img.npy", np.random.rand(4, 60, 70, 50).astype(np.float16))
    lab = np.zeros((60, 70, 50), np.uint8)
    lab[20:30, 20:30, 20:30] = 3
    np.save(tmp_path / "P1_lab.npy", lab)
    x, y = collate([Crops(tmp_path, ["P1"], crops=2)[0]])
    assert x.shape == (2, 4, 128, 128, 128) and y.shape == (2, 3, 128, 128, 128)
    assert y.sum() > 0  # positive-biased crop keeps the tumour
