from streamlit.testing.v1 import AppTest

from test_summarize import _fake_run


def test_explorer_renders_every_example(tmp_path, monkeypatch):
    _, ex = _fake_run(tmp_path)
    monkeypatch.setenv("TUMOUR_EXAMPLES", str(ex))
    at = AppTest.from_file("../explorer.py", default_timeout=60).run()
    assert not at.exception
    for kind in ("typical", "hard"):
        at.sidebar.radio[0].set_value(kind).run()
        assert not at.exception
    at.sidebar.radio[2].set_value(2).run()  # enhancing tumour
    assert not at.exception


def test_explorer_says_what_is_missing(tmp_path, monkeypatch):
    monkeypatch.setenv("TUMOUR_EXAMPLES", str(tmp_path))
    at = AppTest.from_file("../explorer.py", default_timeout=60).run()
    assert "evaluate.py" in at.error[0].value
