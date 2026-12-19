"""Helpers for the explorer: plane cuts, a starting point and tumour surfaces. Volumes are (x, y, z) in RAS order."""
import numpy as np
from skimage.measure import marching_cubes


def planes(vol: np.ndarray, x: int, y: int, z: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Axial, coronal and sagittal cuts through (x, y, z), transposed so origin="lower" draws them upright."""
    return vol[:, :, z].T, vol[:, y, :].T, vol[x, :, :].T


def centre(mask: np.ndarray) -> tuple[int, int, int]:
    """Middle of the mask, or of the volume when the mask is empty."""
    if not mask.any():
        return tuple(int(s) // 2 for s in mask.shape)
    return tuple(int(c.mean()) for c in np.nonzero(mask))


def surface(mask: np.ndarray, step: int = 2):
    """Closed triangle mesh (verts, faces) around a mask, or None when it is empty."""
    if not mask.any():
        return None
    verts, faces, _, _ = marching_cubes(np.pad(mask.astype(np.float32), 1), 0.5, step_size=step)
    return verts - 1, faces
