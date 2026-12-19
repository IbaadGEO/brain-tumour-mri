import numpy as np

from tumourmri.guide import agreement, brain_slices, cut, dice, dice_curve, paint


def test_dice_curve_matches_direct_dice():
    rng = np.random.default_rng(0)
    prob = rng.integers(0, 256, (6, 5, 4)).astype(np.uint8)
    ref = rng.random((6, 5, 4)) > 0.6
    curve = dice_curve(prob, ref)
    for k in (0, 1, 100, 128, 255):
        assert np.isclose(curve[k], dice(ref, prob >= k))


def test_cut_at_half_is_the_model_outline():
    p = np.array([0.49, 0.5, 0.51])
    assert ((np.round(p * 255).astype(np.uint8) >= cut(50)) == (p >= 0.5)).all()


def test_agreement_splits_every_marked_voxel_once():
    ref = np.array([1, 1, 0, 0], bool)
    model = np.array([1, 0, 1, 0], bool)
    both, extra, missed = agreement(ref, model)
    assert both.tolist() == [1, 0, 0, 0] and extra.tolist() == [0, 0, 1, 0] and missed.tolist() == [0, 1, 0, 0]
    assert dice(ref, model) == 0.5 and dice(ref & False, model & False) is None


def test_paint_and_brain_slices():
    grey = np.zeros((2, 2), np.uint8)
    out = paint(grey, [(np.array([[1, 0], [0, 0]], bool), "#ffffff")], alpha=1)
    assert out.shape == (2, 2, 3) and out[0, 0].tolist() == [255, 255, 255] and out[1, 1].tolist() == [0, 0, 0]
    vol = np.zeros((3, 3, 6), np.uint8)
    vol[1, 1, 2:5] = 9
    assert brain_slices(vol) == (2, 4)


def test_atlas_packs_frames_in_order():
    import base64
    import io

    from PIL import Image

    from tumourmri.guide import atlas

    frames = [np.full((4, 6), v, np.uint8) for v in (0, 100, 200)]
    a = atlas(frames, cols=2, quality=100)
    assert (a["fw"], a["fh"], a["count"], a["cols"]) == (6, 4, 3, 2)
    sheet = np.asarray(Image.open(io.BytesIO(base64.b64decode(a["atlas"].split(",")[1]))).convert("L"), float)
    assert sheet.shape == (8, 12)
    assert abs(sheet[1:3, 7:11].mean() - 100) < 8 and abs(sheet[5:7, 1:5].mean() - 200) < 8
