"""Tumour explorer: a plain-language guide for newcomers, then three linked planes and a 3D surface
for the example test patients, with the reference outline next to the model's.

Run: streamlit run explorer.py              (reads examples/)
     TUMOUR_EXAMPLES=DIR streamlit run explorer.py   (reads another folder)

The example scans come from the Medical Segmentation Decathlon (BraTS) under CC BY-SA 4.0,
so unlike the bleed project this app can be deployed.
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
VERDICT = {"good": "Best whole-tumour match", "typical": "Typical whole-tumour match", "hard": "Lowest whole-tumour match"}
SCANS = {"flair": "FLAIR", "t1gd": "T1 with contrast (T1gd)"}
PLAIN = ("Whole affected area", "Tumour core", "Enhancing tumour")
PLAIN_WHAT = ("including swelling", "excluding swelling", "the part that brightens after contrast")
CREDIT = ("I used scans and reference labels from the Medical Segmentation Decathlon, Task01 BrainTumour (BraTS 2016 "
          "and 2017), under CC BY-SA 4.0. I cropped the images to the brain, converted them to 8-bit greyscale and "
          "added my model's outlines.")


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
        return f"{v:.1f} ml (about {v / 5:.0f} teaspoons)"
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
    return {**atlas(frames), "curve": scores, "xfrom": "5%", "xto": "95%", "xlabel": "cut-off",
            "readout": [f"Cut-off {c}% / Match {v:.2f}" for c, v in zip(CONFS, scores)]}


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
        st.subheader("1. What changes between these two MRI images?")
        st.write("You're looking at the same slice of the same person's head in both images. I've put two types of "
                 "MRI side by side so you can follow the same area from the bottom of the head to the top.")
        live(st, f"live1_{kind}", 360, "Follow the slices upwards, with FLAIR on the left and T1 with contrast "
             "on the right.", seconds=9, **cached(f"sweep1_{kind}", lambda: sweep_frames(e, ref_all, False)))
        st.markdown("**Compare the two images**")
        z = st.slider("Slice from bottom to top", lo, hi, start, key=f"g1_{kind}")
        flair = axial(e["flair"], z)
        rows, cols = np.nonzero(axial(ref_all[0], start))  # the scope starts on the tumour
        lens(f"lens_{kind}", big(flair), big(axial(e["t1gd"], z)), base_label="FLAIR", inside_label="T1 with contrast",
             base_alt="FLAIR slice", inside_alt="T1 with contrast, same slice",
             x=float(cols.mean() / flair.shape[1]), y=float(rows.mean() / flair.shape[0]))
        st.caption("Move the circle over the scan. FLAIR shows how far the swelling extends. Inside the circle, parts "
                   "of the tumour appear brighter after the contrast injection.")

    @st.fragment
    def step_experts():
        st.subheader("2. What did the specialists include in the outline?")
        st.write("I used the specialists' labels to show three regions. They overlap, so the same spot can belong to "
                 "all three. Try turning off the whole affected area first. What's left is the tumour core, and part "
                 "of that core lights up after contrast.")
        live(st, f"live2_{kind}", 380, "Follow the specialists' outlines from the bottom of the head to the top.", seconds=9,
             **cached(f"sweep2_{kind}", lambda: sweep_frames(e, ref_all, True)))
        st.markdown("**Show or hide a region**")
        show = [st.checkbox(f"{PLAIN[i]} ({PLAIN_WHAT[i]})", True, key=f"g2r{i}_{kind}") for i in range(3)]
        z = st.slider("Slice from bottom to top", lo, hi, start, key=f"g2_{kind}")
        bands = (ref_all[0] & ~ref_all[1], ref_all[1] & ~ref_all[2], ref_all[2])  # each pixel gets one colour
        st.image(big(paint(axial(e["flair"], z), [(axial(bands[i], z), REGION_COLOURS[i])
                                                  for i in range(3) if show[i]])), width=480)
        st.markdown(" &nbsp; ".join(chip(REGION_COLOURS[i], f"{PLAIN[i]} {ml(ref_all[i])}") for i in range(3)),
                    unsafe_allow_html=True)
        st.caption("Each tiny square you see is one face of a cube measuring 1 mm on each side. It takes 1,000 of "
                   "those cubes to make 1 ml. The regions overlap, so don't add their volumes together.")

    @st.fragment
    def step_model():
        st.subheader("3. How closely did my model match the specialists?")
        st.write("For each tiny cube in the scan, the model gives a score from 0 to 100% for the region you've chosen. "
                 "I included cubes scoring 50% or above in my results. Move the slider to see how changing that "
                 "cut-off affects the outline.")
        r = st.radio("Choose a region", range(3), format_func=lambda i: PLAIN[i], horizontal=True, key=f"g3r_{kind}")
        ref = ref_all[r]
        prob = e["prob"][r]
        zb = busiest_slice(ref) if ref.any() else start
        live(st, f"live3_{kind}_{r}", 360, "Watch the outline change as the cut-off rises on the slice with the most "
             "tumour.", seconds=8, **cached(f"conf_{kind}_{r}", lambda: confidence_frames(e, ref, prob, zb)))
        st.markdown(" &nbsp; ".join((chip(AGREE, "Both marked it"), chip(EXTRA, "Model only"),
                                     chip(MISSED, "Specialists only"))), unsafe_allow_html=True)
        st.markdown("**Change the cut-off**")
        conf = st.slider("Minimum score to include a cube (%)", 5, 95, 50, step=5, key=f"g3c_{kind}",
                         help="Set this to 50% to see the results I reported for this project.")
        model = prob >= cut(conf)
        z = st.slider("Slice from bottom to top", lo, hi, zb, key=f"g3z_{kind}_{r}")
        both, extra, missed = agreement(ref, model)
        c1, c2 = st.columns([3, 2])
        c1.image(big(paint(axial(e["flair"], z), [(axial(both, z), AGREE), (axial(extra, z), EXTRA),
                                                  (axial(missed, z), MISSED)], alpha=0.7)), width=480)
        c1.markdown(" &nbsp; ".join((chip(AGREE, "Both marked it"), chip(EXTRA, "Model only"),
                                     chip(MISSED, "Specialists only"))), unsafe_allow_html=True)
        score = dice(ref, model)
        c2.metric("Match across the whole scan", "n/a" if score is None else f"{score:.2f}",
                  help="A score of 1 means the regions match exactly. A score of 0 means there's no overlap. If both "
                       "are empty, there's no score.")
        c2.write(f"Specialists **{ml(ref)}**  \nModel **{ml(model)}**  \nOverlap **{ml(both)}**")
        sz = dice(axial(ref, z), axial(model, z))
        c2.caption("Neither the model nor the specialists marked this region on this slice." if sz is None
                   else f"Match on this slice is {sz:.2f}.")

        import altair as alt
        import pandas as pd

        curve = dice_curve(prob, ref)
        df = pd.DataFrame({"Cut-off (%)": range(5, 96, 5),
                           "Match score": [curve[cut(p)] for p in range(5, 96, 5)]})
        line = alt.Chart(df).mark_line(color=AGREE).encode(
            x="Cut-off (%)", y=alt.Y("Match score", scale=alt.Scale(domain=[0, 1])))
        rule = alt.Chart(pd.DataFrame({"x": [conf]})).mark_rule(color=EXTRA).encode(x=alt.X("x", title=None))
        c2.altair_chart((line + rule).properties(height=180), width="stretch")
        c2.caption("Lower the cut-off and the model includes more of the scan. Some of that extra area may fall "
                   "outside the specialists' outline. Raise it too far and the model starts leaving out parts they "
                   "marked. Where do you get the closest match?")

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
        show_ref = c1.checkbox("Specialists' reference outline (teal)", True, key="eref")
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

    st.write("Here you can see the same patient from three angles. The slices meet at the point you select. Rotate "
             "the 3D view to check where the model's outline differs from the reference.")
    view()
    m = meta[kind]
    st.markdown(f"**{m['patient']}** from my test set")
    st.dataframe({"Region": [r.capitalize() for r in REGIONS],
                  "Dice": ["n/a" if m[k] is None else f"{m[k]:.3f}" for k in ("wt", "tc", "et")],
                  "Reference (ml)": [f"{to_regions(e['ref'])[i].sum() / 1000:.1f}" for i in range(3)],
                  "Model (ml)": [f"{to_regions(e['model'])[i].sum() / 1000:.1f}" for i in range(3)]},
                 hide_index=True)
    st.caption("Each voxel measures 1 mm on each side, so 1,000 voxels make 1 ml. Dice measures overlap. A perfect "
               "match scores 1 and no overlap scores 0. If both regions are empty, I leave the score as n/a.")


def app():
    import streamlit as st

    st.set_page_config(page_title="Brain Tumour MRI explorer", layout="wide")
    st.html('<style>[data-testid="stCaptionContainer"] { color: #a9b2b9; opacity: 1; }</style>')  # Streamlit fades captions too far to read
    ex = examples_dir()
    if not (ex / "examples.json").exists():
        st.error(f"No examples in {ex}. Run evaluate.py first.")
        return
    meta = json.loads((ex / "examples.json").read_text())

    @st.cache_resource
    def load(kind):
        return dict(np.load(ex / f"{kind}.npz"))

    st.title("Brain Tumour MRI explorer")
    st.caption("I trained a model to outline brain tumours on MRI scans. Compare its outlines with the specialists' "
               "outlines for three unseen (test) patients. I'd start with Patient C and see where "
               "the two outlines disagree.")
    kind = st.radio("Choose a patient", list(KINDS), horizontal=True,
                    format_func=lambda k: f"{KINDS[k]} – {VERDICT[k]} ({meta[k]['wt']:.2f})")
    e = load(kind)
    start, expert_tab = st.tabs(["Start here", "Expert view"])
    with start:
        guide(st, kind, e)
    with expert_tab:
        expert(st, kind, e, meta)
    st.divider()
    st.caption(CREDIT)


if __name__ == "__main__":
    app()
