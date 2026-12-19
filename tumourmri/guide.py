"""Plain-language guide helpers: coloured slices, agreement maps and match scores at any confidence cut-off.

Slices are taken axially (vol[:, :, z]) and flipped so the front of the head is at the top of the picture.
"""
import numpy as np

AGREE, EXTRA, MISSED = "#56c7b8", "#f2c94c", "#9b7cf2"
REGION_COLOURS = ("#56c7b8", "#f2c94c", "#9b7cf2")  # whole area, tumour itself, active edge


def rgb(hex_colour: str) -> np.ndarray:
    return np.array([int(hex_colour[i:i + 2], 16) for i in (1, 3, 5)], dtype=np.float32)


def axial(vol: np.ndarray, z: int) -> np.ndarray:
    return vol[:, :, z].T[::-1]


def paint(grey: np.ndarray, layers, alpha: float = 0.55) -> np.ndarray:
    """Blend coloured masks over a 2D uint8 grey image; later layers paint over earlier ones."""
    out = np.repeat(grey[..., None].astype(np.float32), 3, axis=2)
    for mask, colour in layers:
        out[mask] = (1 - alpha) * out[mask] + alpha * rgb(colour)
    return out.clip(0, 255).astype(np.uint8)


def agreement(ref: np.ndarray, model: np.ndarray):
    """Masks for where both marked, where only the model marked, where only the experts marked."""
    return ref & model, model & ~ref, ref & ~model


def dice(ref: np.ndarray, model: np.ndarray) -> float | None:
    total = int(ref.sum()) + int(model.sum())
    return None if total == 0 else 2 * int((ref & model).sum()) / total


def dice_curve(prob: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Dice at every 0-255 cut-off k (model marks prob >= k), from two histograms instead of 256 passes."""
    marked = np.bincount(prob.ravel(), minlength=256)[::-1].cumsum()[::-1]
    hits = np.bincount(prob[ref].ravel(), minlength=256)[::-1].cumsum()[::-1]
    total = marked + int(ref.sum())
    return np.where(total > 0, 2 * hits / np.maximum(total, 1), np.nan)


def cut(percent: int) -> int:
    """Confidence percent to the 0-255 scale the examples store; 50% gives the model's own outline (p > 0.5)."""
    return int(round(percent / 100 * 255))


def brain_slices(scan: np.ndarray) -> tuple[int, int]:
    """First and last axial slice that contain any brain."""
    zs = np.nonzero(scan.any((0, 1)))[0]
    return int(zs[0]), int(zs[-1])


def busiest_slice(mask: np.ndarray) -> int:
    return int(mask.sum((0, 1)).argmax())


def atlas(frames: list[np.ndarray], cols: int = 8, quality: int = 85) -> dict:
    """Pack equal-sized frames (grey or RGB uint8) into one WebP data URL for the moving diagrams."""
    import base64
    import io

    from PIL import Image

    fh, fw = frames[0].shape[:2]
    rows = -(-len(frames) // cols)
    sheet = np.zeros((rows * fh, cols * fw, 3), np.uint8)
    for k, f in enumerate(frames):
        r, c = divmod(k, cols)
        sheet[r * fh:(r + 1) * fh, c * fw:(c + 1) * fw] = f[..., None] if f.ndim == 2 else f
    buf = io.BytesIO()
    Image.fromarray(sheet).save(buf, "WEBP", quality=quality)
    return {"atlas": "data:image/webp;base64," + base64.b64encode(buf.getvalue()).decode(), "cols": cols,
            "fw": fw, "fh": fh, "count": len(frames)}
