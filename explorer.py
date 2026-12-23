"""Tumour explorer: an overview, then three linked planes and a 3D surface
for the example test patients, with the reference outline next to the model's.

Run: streamlit run explorer.py              (reads examples/)
     TUMOUR_EXAMPLES=DIR streamlit run explorer.py   (reads another folder)

The example scans come from the Medical Segmentation Decathlon (BraTS) under CC BY-SA 4.0,
so this app can be deployed.
"""
import base64
import io
import json
import os
from pathlib import Path

import numpy as np

from tumourmri.data import REGIONS, to_regions
from tumourmri.guide import (AGREE, EXTRA, MISSED, REGION_COLOURS, agreement, atlas, axial, brain_slices,
                             busiest_slice, cut, dice, dice_curve, paint)
from tumourmri.view import centre, planes, surface

ROOT = Path(__file__).parent
REF, MODEL = "#56c7b8", "#f2c94c"
KINDS = {"good": "Patient A", "typical": "Patient B", "hard": "Patient C"}
VERDICT = {"good": "highest whole-tumour Dice", "typical": "median whole-tumour Dice", "hard": "lowest whole-tumour Dice"}
SCANS = {"flair": "FLAIR", "t1gd": "T1 with contrast (T1gd)"}
PLAIN = ("Whole tumour", "Tumour core", "Enhancing tumour")
PLAIN_WHAT = ("including oedema", "excluding oedema", "the part that brightens after contrast")
CREDIT = ("Scans and reference labels: Medical Segmentation Decathlon, Task01 BrainTumour (BraTS 2016 "
          "and 2017), CC BY-SA 4.0. Images were cropped to the brain and converted to 8-bit greyscale, and the "
          "model outlines were added.")


def examples_dir() -> Path:
    return Path(os.environ.get("TUMOUR_EXAMPLES", ROOT / "examples"))


def big(img: np.ndarray, k: int = 3) -> np.ndarray:
    """Nearest-neighbour enlargement so the browser doesn't blur 1 mm voxels."""
    return img.repeat(k, 0).repeat(k, 1)


def chip(colour: str, text: str) -> str:
    return f'<span style="color:{colour}">■</span> {text}'


def ml(mask: np.ndarray) -> str:
    v = mask.sum() / 1000
    if v >= 2.5:
        return f"{v:.1f} ml"
    return f"{v:.1f} ml" if v >= 1 or v == 0 else f"{v:.2f} ml"


LIVE_CSS = """
.live { border: 1px solid rgba(214,222,230,.12); border-radius: 4px; padding: 8px; background: #161c22; }
.bar { display: flex; gap: 8px; align-items: center; margin-bottom: 6px; }
button { font: 600 14px "Barlow Semi Condensed", sans-serif;
  border-radius: 4px; padding: 4px 12px; cursor: pointer; border: 1px solid rgba(214,222,230,.22); background: none; color: #e8e4da; }
button.play { background: #56c7b8; color: #0b0f13; border-color: #56c7b8; }
button:focus-visible { outline: 2px solid #56c7b8; outline-offset: 2px; }
.cap { font: 13px Manrope, sans-serif; color: #a9b2b9; margin-left: 4px; }
canvas { display: block; }
"""
LENS_CSS = """
.lens { max-width: 520px; }
.view { position: relative; overflow: hidden; border-radius: 4px; cursor: none; touch-action: pan-y; }
.view:focus-visible { outline: 2px solid #56c7b8; outline-offset: 3px; }
img { display: block; width: 100%; image-rendering: pixelated; user-select: none; }
.inside { position: absolute; inset: 0; }
i { position: absolute; left: 0; top: 0; box-sizing: border-box; border: 2px solid #e8e4da; border-radius: 50%; pointer-events: none; }
.key { display: flex; flex-wrap: wrap; gap: 4px 24px; margin: 8px 0 0; font: 14px Manrope, sans-serif; color: #a9b2b9; }
.in { color: #e8e4da; }
"""


def data_url(img: np.ndarray) -> str:
    """A picture as text, so the page can hold it without a file."""
    from PIL import Image

    out = io.BytesIO()
    Image.fromarray(img).save(out, "PNG")
    return "data:image/png;base64," + base64.b64encode(out.getvalue()).decode()


def lens(key, base, inside, **labels):
    """Two pictures of the same size: a scope that follows the pointer shows the second over the first (lens.js)."""
    import streamlit.components.v2 as components

    component = components.component("tumour_lens", js=(ROOT / "tumourmri" / "lens.js").read_text(encoding="utf-8"), css=LENS_CSS)
    component(key=key, data={"base": data_url(base), "inside": data_url(inside), **labels})


CONFS = list(range(5, 96, 5))


def live(st, key, height, caption, **data):
    """A moving diagram with Play/Pause (tumourmri/live.js); every frame and value it draws is passed in here."""
    import streamlit.components.v2 as components

    component = components.component("tumour_live", js=(ROOT / "tumourmri" / "live.js").read_text(encoding="utf-8"),
                                      css=LIVE_CSS)
    component(key=key, data={"scene": "frames", "height": height, "caption": caption, **data})


def sweep_frames(e, ref_all, layers: bool) -> dict:
    """Bottom-to-top slice sweep: FLAIR and T1gd side by side, or FLAIR with the expert layers painted on."""
    lo, hi = brain_slices(e["flair"])
    zs = list(range(lo, hi + 1, 2))
    bands = (ref_all[0] & ~ref_all[1], ref_all[1] & ~ref_all[2], ref_all[2])
    frames = []
    for z in zs:
        if layers:
            frames.append(paint(axial(e["flair"], z), [(axial(bands[i], z), REGION_COLOURS[i]) for i in range(3)]))
        else:
            frames.append(np.concatenate([axial(e["flair"], z), np.zeros((axial(e["flair"], z).shape[0], 6), np.uint8),
                                          axial(e["t1gd"], z)], axis=1))
    return {**atlas(frames), "labels": [f"Slice {z - lo + 1} of {hi - lo + 1}" for z in zs]}


def confidence_frames(e, ref, prob, z) -> dict:
    """The agreement map on one slice as the confidence the computer needs rises from 5% to 95%."""
    curve = dice_curve(prob, ref)
    frames, scores = [], []
    for c in CONFS:
        model = prob >= cut(c)
        both, extra, missed = agreement(ref, model)
        frames.append(paint(axial(e["flair"], z), [(axial(both, z), AGREE), (axial(extra, z), EXTRA),
                                                   (axial(missed, z), MISSED)], alpha=0.7))
        v = curve[cut(c)]
        scores.append(0.0 if np.isnan(v) else round(float(v), 3))
    return {**atlas(frames), "curve": scores, "xfrom": "5%", "xto": "95%", "xlabel": "threshold",
            "readout": [f"Threshold {c}% / Dice {v:.2f}" for c, v in zip(CONFS, scores)]}


def plane_figure(scan, ref, model, xyz, show_ref, show_model):
    import matplotlib.pyplot as plt

    x, y, z = xyz
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.8), facecolor="#0b0f13")
    names = ("Axial (from below)", "Coronal (from the front)", "Sagittal (from the side)")
    lines = ((x, y), (x, z), (y, z))  # crosshair: the other two planes in each view
    for ax, img, r, m, name, (u, v) in zip(axes, planes(scan, *xyz), planes(ref, *xyz), planes(model, *xyz),
                                          names, lines):
        ax.imshow(img, cmap="gray", origin="lower", vmin=0, vmax=255)
        if show_ref and r.any():
            ax.contour(r, [0.5], colors=REF, linewidths=1.2)
        if show_model and m.any():
            ax.contour(m, [0.5], colors=MODEL, linewidths=1.2, linestyles="dashed")
        ax.axvline(u, color="#e8e4da", alpha=0.25, lw=0.6)
        ax.axhline(v, color="#e8e4da", alpha=0.25, lw=0.6)
        ax.set_title(name, color="#e8e4da", fontsize=11, loc="left")
        ax.set_axis_off()
    fig.tight_layout()
    return fig


def surface_figure(ref, model, show_ref, show_model):
    import plotly.graph_objects as go

    fig = go.Figure()
    for mask, colour, name, show in ((ref, REF, "Reference", show_ref), (model, MODEL, "Model", show_model)):
        mesh = surface(mask) if show else None
        if mesh is not None:
            (v, f) = mesh
            fig.add_trace(go.Mesh3d(x=v[:, 0], y=v[:, 1], z=v[:, 2], i=f[:, 0], j=f[:, 1], k=f[:, 2],
                                    color=colour, opacity=0.45 if name == "Reference" else 0.6, name=name,
                                    showlegend=True, hoverinfo="name"))
    fig.update_layout(height=460, margin=dict(l=0, r=0, t=10, b=0), paper_bgcolor="#0b0f13",
                      font_color="#e8e4da", legend=dict(x=0, y=1),
                      scene=dict(aspectmode="data", bgcolor="#0b0f13",
                                 **{f"{a}axis": dict(title=t, showticklabels=False, gridcolor="#2b333b")
                                    for a, t in (("x", "right"), ("y", "front"), ("z", "up"))}))
    return fig


def guide(st, kind, e):
    cache = st.session_state.setdefault("frames", {})

    def cached(key, make):  # frames are built once per patient and area, then reused on every rerun
        if key not in cache:
            cache[key] = make()
        return cache[key]

    ref_all = to_regions(e["ref"]).astype(bool)
    lo, hi = brain_slices(e["flair"])
    start = busiest_slice(ref_all[0])

    @st.fragment
    def step_scans():
        st.subheader("1. MRI sequences")
        st.write("FLAIR shows the full extent of the tumour and the surrounding oedema. T1 with contrast shows the "
                 "enhancing part, which brightens after the contrast injection.")
        live(st, f"live1_{kind}", 360, "Slices from the bottom of the head to the top. FLAIR on the left, T1 with "
             "contrast on the right.", seconds=9, **cached(f"sweep1_{kind}", lambda: sweep_frames(e, ref_all, False)))
        st.markdown("**Compare the two sequences**")
        z = st.slider("Slice from bottom to top", lo, hi, start, key=f"g1_{kind}")
        flair = axial(e["flair"], z)
        rows, cols = np.nonzero(axial(ref_all[0], start))  # the scope starts on the tumour
        lens(f"lens_{kind}", big(flair), big(axial(e["t1gd"], z)), base_label="FLAIR", inside_label="T1 with contrast",
             base_alt="FLAIR slice", inside_alt="T1 with contrast, same slice",
             x=float(cols.mean() / flair.shape[1]), y=float(rows.mean() / flair.shape[0]))
        st.caption("The circle shows T1 with contrast over the FLAIR slice.")

    @st.fragment
    def step_experts():
        st.subheader("2. Reference regions")
        st.write("The expert labels define three nested regions. The whole tumour includes the oedema, the tumour core "
                 "excludes it, and the enhancing tumour is part of the core.")
        live(st, f"live2_{kind}", 380, "Reference regions from the bottom of the head to the top.", seconds=9,
             **cached(f"sweep2_{kind}", lambda: sweep_frames(e, ref_all, True)))
        st.markdown("**Show or hide a region**")
        show = [st.checkbox(f"{PLAIN[i]} ({PLAIN_WHAT[i]})", True, key=f"g2r{i}_{kind}") for i in range(3)]
        z = st.slider("Slice from bottom to top", lo, hi, start, key=f"g2_{kind}")
        bands = (ref_all[0] & ~ref_all[1], ref_all[1] & ~ref_all[2], ref_all[2])  # each pixel gets one colour
        st.image(big(paint(axial(e["flair"], z), [(axial(bands[i], z), REGION_COLOURS[i])
                                                  for i in range(3) if show[i]])), width=480)
        st.markdown(" &nbsp; ".join(chip(REGION_COLOURS[i], f"{PLAIN[i]} {ml(ref_all[i])}") for i in range(3)),
                    unsafe_allow_html=True)
        st.caption("Voxels are 1 mm on each side, so 1,000 voxels are 1 ml. The regions are nested, so their volumes "
                   "cannot be added.")

    @st.fragment
    def step_model():
        st.subheader("3. Model and reference")
        st.write("The model gives each voxel a probability of belonging to the region. Voxels at or above the "
                 "threshold form the outline. The reported results use 50%.")
        r = st.radio("Region", range(3), format_func=lambda i: PLAIN[i], horizontal=True, key=f"g3r_{kind}")
        ref = ref_all[r]
        prob = e["prob"][r]
        zb = busiest_slice(ref) if ref.any() else start
        live(st, f"live3_{kind}_{r}", 360, "Agreement as the threshold rises, on the slice with the most "
             "tumour.", seconds=8, **cached(f"conf_{kind}_{r}", lambda: confidence_frames(e, ref, prob, zb)))
        st.markdown(" &nbsp; ".join((chip(AGREE, "Overlap"), chip(EXTRA, "Model only"),
                                     chip(MISSED, "Reference only"))), unsafe_allow_html=True)
        st.markdown("**Set the threshold**")
        conf = st.slider("Threshold (%)", 5, 95, 50, step=5, key=f"g3c_{kind}",
                         help="The reported results use 50%.")
        model = prob >= cut(conf)
        z = st.slider("Slice from bottom to top", lo, hi, zb, key=f"g3z_{kind}_{r}")
        both, extra, missed = agreement(ref, model)
        c1, c2 = st.columns([3, 2])
        c1.image(big(paint(axial(e["flair"], z), [(axial(both, z), AGREE), (axial(extra, z), EXTRA),
                                                  (axial(missed, z), MISSED)], alpha=0.7)), width=480)
        c1.markdown(" &nbsp; ".join((chip(AGREE, "Overlap"), chip(EXTRA, "Model only"),
                                     chip(MISSED, "Reference only"))), unsafe_allow_html=True)
        score = dice(ref, model)
        c2.metric("Dice, whole scan", "n/a" if score is None else f"{score:.2f}",
                  help="1 for identical outlines, 0 for no overlap. Undefined if both outlines are "
                       "empty.")
        c2.write(f"Reference **{ml(ref)}**  \nModel **{ml(model)}**  \nOverlap **{ml(both)}**")
        sz = dice(axial(ref, z), axial(model, z))
        c2.caption("This region is absent from both outlines on this slice." if sz is None
                   else f"Dice on this slice: {sz:.2f}.")

        import altair as alt
        import pandas as pd

        curve = dice_curve(prob, ref)
        df = pd.DataFrame({"Threshold (%)": range(5, 96, 5),
                           "Dice": [curve[cut(p)] for p in range(5, 96, 5)]})
        line = alt.Chart(df).mark_line(color=AGREE).encode(
            x="Threshold (%)", y=alt.Y("Dice", scale=alt.Scale(domain=[0, 1])))
        rule = alt.Chart(pd.DataFrame({"x": [conf]})).mark_rule(color=EXTRA).encode(x=alt.X("x", title=None))
        c2.altair_chart((line + rule).properties(height=180), width="stretch")
        c2.caption("Dice for the whole scan at each threshold. The vertical line is the selected value.")

    step_scans()
    step_experts()
    step_model()


def expert(st, kind, e, meta):
    @st.fragment
    def view():
        c1, c2 = st.columns(2)
        scan_key = c1.radio("Scan", list(SCANS), format_func=SCANS.get, horizontal=True, key=f"es_{kind}")
        region = c2.radio("Region", range(3), format_func=lambda i: REGIONS[i].capitalize(), horizontal=True,
                          key=f"er_{kind}")
        c1, c2, c3 = st.columns(3)
        show_ref = c1.checkbox("Reference outline (teal)", True, key="eref")
        show_model = c2.checkbox("Model outline (dashed yellow)", True, key="emod")
        ref, model = to_regions(e["ref"])[region].astype(bool), to_regions(e["model"])[region].astype(bool)
        scan = e[scan_key]
        keys = [f"e{a}_{kind}_{region}" for a in "xyz"]

        def recentre():
            for k, c in zip(keys, centre(ref)):
                st.session_state[k] = c

        c3.button("Centre on the tumour", on_click=recentre)
        cx, cy, cz = centre(ref)
        s1, s2, s3 = st.columns(3)
        x = s1.slider("Left to right", 0, scan.shape[0] - 1, cx, key=keys[0])
        y = s2.slider("Back to front", 0, scan.shape[1] - 1, cy, key=keys[1])
        z = s3.slider("Bottom to top", 0, scan.shape[2] - 1, cz, key=keys[2])
        st.pyplot(plane_figure(scan, ref, model, (x, y, z), show_ref, show_model))
        st.plotly_chart(surface_figure(ref, model, show_ref, show_model), width="stretch")

    st.write("Axial, coronal and sagittal slices through the selected point, with 3D surfaces of both outlines.")
    view()
    m = meta[kind]
    st.markdown(f"**{m['patient']}**, test set")
    st.dataframe({"Region": [r.capitalize() for r in REGIONS],
                  "Dice": ["n/a" if m[k] is None else f"{m[k]:.3f}" for k in ("wt", "tc", "et")],
                  "Reference (ml)": [f"{to_regions(e['ref'])[i].sum() / 1000:.1f}" for i in range(3)],
                  "Model (ml)": [f"{to_regions(e['model'])[i].sum() / 1000:.1f}" for i in range(3)]},
                 hide_index=True)
    st.caption("Dice is 1 for identical outlines and 0 for no overlap. n/a: both outlines are empty.")


def app():
    import streamlit as st

    st.set_page_config(page_title="Brain tumour MRI explorer", layout="wide")
    st.html('<style>[data-testid="stCaptionContainer"] { color: #a9b2b9; opacity: 1; }</style>')  # Streamlit fades captions too far to read
    ex = examples_dir()
    if not (ex / "examples.json").exists():
        st.error(f"No examples in {ex}. Run evaluate.py first.")
        return
    meta = json.loads((ex / "examples.json").read_text())

    @st.cache_resource
    def load(kind):
        return dict(np.load(ex / f"{kind}.npz"))

    st.title("Brain tumour MRI explorer")
    st.caption("3D U-Net segmentation of glioma compared with expert outlines, for the unseen (test) patients with the "
               "highest, median and lowest whole-tumour Dice.")
    kind = st.radio("Patient", list(KINDS), horizontal=True,
                    format_func=lambda k: f"{KINDS[k]}: {VERDICT[k]} ({meta[k]['wt']:.2f})")
    e = load(kind)
    start, expert_tab = st.tabs(["Overview", "Three planes and 3D"])
    with start:
        guide(st, kind, e)
    with expert_tab:
        expert(st, kind, e, meta)
    st.divider()
    st.caption(CREDIT)


if __name__ == "__main__":
    app()
