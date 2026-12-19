"""Tumour explorer: three linked planes and a 3D surface for the example test patients,
with the reference outline next to the model's.

Run: streamlit run explorer.py              (reads examples/)
     TUMOUR_EXAMPLES=DIR streamlit run explorer.py   (reads another folder)

The example scans come from the Medical Segmentation Decathlon (BraTS) under CC BY-SA 4.0,
so unlike the bleed project this app can be deployed.
"""
import json
import os
from pathlib import Path

import numpy as np

from tumourmri.data import REGIONS, to_regions
from tumourmri.view import centre, planes, surface

ROOT = Path(__file__).parent
REF, MODEL = "#56c7b8", "#f2c94c"
KINDS = {"good": "Good", "typical": "Typical", "hard": "Hard"}
SCANS = {"flair": "FLAIR", "t1gd": "T1 with contrast (T1gd)"}
CREDIT = ("Scans and reference labels: Medical Segmentation Decathlon, Task01 BrainTumour (BraTS 2016 and 2017), "
          "CC BY-SA 4.0. Shown here as 8-bit greys cropped to the brain, with this project's model outlines added.")


def examples_dir() -> Path:
    return Path(os.environ.get("TUMOUR_EXAMPLES", ROOT / "examples"))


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


def app():
    import streamlit as st

    st.set_page_config(page_title="Brain Tumour MRI explorer", layout="wide")
    ex = examples_dir()
    if not (ex / "examples.json").exists():
        st.error(f"No examples in {ex}. Run evaluate.py first.")
        return
    meta = json.loads((ex / "examples.json").read_text())

    st.title("Brain Tumour MRI explorer")
    st.caption("A 3D U-Net outlines glioma regions on unseen (test) patients. Compare its outline with the "
               "reference drawn by expert raters. Not a medical device.")

    with st.sidebar:
        kind = st.radio("Test patient", list(KINDS), format_func=lambda k: f"{KINDS[k]} (whole-tumour Dice "
                        f"{meta[k]['wt']:.2f})")
        scan_key = st.radio("Scan", list(SCANS), format_func=SCANS.get)
        region = st.radio("Region", range(3), format_func=lambda i: REGIONS[i].capitalize())
        show_ref = st.checkbox("Reference outline (teal)", True)
        show_model = st.checkbox("Model outline (yellow, dashed)", True)

    e = np.load(ex / f"{kind}.npz")
    ref, model = to_regions(e["ref"])[region].astype(bool), to_regions(e["model"])[region].astype(bool)
    scan = e[scan_key]
    cx, cy, cz = centre(ref)
    c1, c2, c3 = st.columns(3)
    x = c1.slider("Left to right", 0, scan.shape[0] - 1, cx)
    y = c2.slider("Back to front", 0, scan.shape[1] - 1, cy)
    z = c3.slider("Bottom to top", 0, scan.shape[2] - 1, cz)
    st.pyplot(plane_figure(scan, ref, model, (x, y, z), show_ref, show_model))

    left = right = st
    left.plotly_chart(surface_figure(ref, model, show_ref, show_model), use_container_width=True)
    m = meta[kind]
    right.markdown(f"**{m['patient']}**, one of the unseen (test) patients")
    right.dataframe({"Region": [r.capitalize() for r in REGIONS],
                     "Dice": ["n/a" if m[k] is None else f"{m[k]:.3f}" for k in ("wt", "tc", "et")],
                     "Reference (ml)": [f"{to_regions(e['ref'])[i].sum() / 1000:.1f}" for i in range(3)],
                     "Model (ml)": [f"{to_regions(e['model'])[i].sum() / 1000:.1f}" for i in range(3)]},
                    hide_index=True)
    right.caption("Voxels are 1 mm, so 1,000 voxels make 1 ml. Dice is 1 when the outlines match exactly "
                  "and 0 when they don't overlap.")
    st.caption(CREDIT)


if __name__ == "__main__":
    app()
