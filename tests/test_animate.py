from PIL import Image

import animate
from test_summarize import _fake_run


def test_animate_writes_looping_webps(tmp_path):
    _, ex = _fake_run(tmp_path)
    animate.main(ex / "typical.npz", tmp_path / "media")
    for name in ("sweep.webp", "surface.webp"):
        im = Image.open(tmp_path / "media" / name)
        assert im.n_frames > 2
