from streamlit.testing.v1 import AppTest

from test_summarize import _fake_run


def test_explorer_renders_every_example(tmp_path, monkeypatch):
    _, ex = _fake_run(tmp_path)
    monkeypatch.setenv("TUMOUR_EXAMPLES", str(ex))
    at = AppTest.from_file("../explorer.py", default_timeout=60).run()
    assert not at.exception
    for kind in ("typical", "hard"):
        at.radio[0].set_value(kind).run()
        assert not at.exception
    for area in range(3):  # each area in the guide's last step
        at.radio(key=f"g3r_hard").set_value(area).run()
        assert not at.exception
    at.slider(key="g3c_hard").set_value(5).run()
    assert not at.exception
    at.radio(key="er_hard").set_value(2).run()  # enhancing tumour in the expert view
    at.button[0].click().run()  # back to the tumour
    assert not at.exception


def test_explorer_says_what_is_missing(tmp_path, monkeypatch):
    monkeypatch.setenv("TUMOUR_EXAMPLES", str(tmp_path))
    at = AppTest.from_file("../explorer.py", default_timeout=60).run()
    assert "evaluate.py" in at.error[0].value
