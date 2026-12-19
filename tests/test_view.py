import numpy as np

from tumourmri.view import centre, planes, surface


def _vol():
    v = np.zeros((10, 12, 8), np.uint8)
    v[3:7, 4:9, 2:6] = 1
    return v


def test_planes_cut_through_the_point_in_display_order():
    v = np.arange(10 * 12 * 8).reshape(10, 12, 8)
    ax, cor, sag = planes(v, 2, 3, 4)
    assert ax.shape == (12, 10) and (ax == v[:, :, 4].T).all()
    assert cor.shape == (8, 10) and (cor == v[:, 3, :].T).all()
    assert sag.shape == (8, 12) and (sag == v[2, :, :].T).all()


def test_centre_is_the_middle_of_the_mask_or_the_volume():
    assert centre(_vol()) == (4, 6, 3)
    assert centre(np.zeros((10, 12, 8), bool)) == (5, 6, 4)


def test_surface_wraps_the_mask_and_handles_empty():
    verts, faces = surface(_vol(), step=1)
    assert len(faces) > 0 and verts[:, 0].min() >= 2 and verts[:, 0].max() <= 7
    assert surface(np.zeros((10, 12, 8), bool)) is None
