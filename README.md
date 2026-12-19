<div align="center">

<img src="docs/media/banner.svg" width="100%" alt="Brain Tumour MRI: a 3D U-Net outlines glioma regions, tested on unseen (test) patients. Behind the title, the reference outlines of one test patient on an axial slice: whole tumour, tumour core and enhancing tumour, drawn from the labels only.">

![Python 3.13](https://img.shields.io/badge/Python-3.13-f2c94c?style=flat-square&labelColor=161c22) ![PyTorch 2.14](https://img.shields.io/badge/PyTorch-2.14-f2c94c?style=flat-square&labelColor=161c22) ![MONAI 1.6](https://img.shields.io/badge/MONAI-1.6-f2c94c?style=flat-square&labelColor=161c22) ![3D U-Net](https://img.shields.io/badge/model-3D_U--Net-56c7b8?style=flat-square&labelColor=161c22) [![Explorer: Streamlit](https://img.shields.io/badge/explorer-live-56c7b8?style=flat-square&labelColor=161c22)](https://brain-tumour-explorer.streamlit.app) [![Data: CC BY-SA 4.0](https://img.shields.io/badge/data-CC_BY--SA_4.0-8b949a?style=flat-square&labelColor=161c22)](DATA-LICENCES.md) [![Code: MIT](https://img.shields.io/badge/code-MIT-8b949a?style=flat-square&labelColor=161c22)](LICENSE)

**[The question](#the-question)** · **[Results](#results)** · **[Examples](#good-typical-and-hard)** · **[The explorer](#the-explorer)** · **[Run it](#run-it)**

<img src="docs/media/glance.svg" width="100%" alt="At a glance: 72 unseen test patients out of 484, split by patient; mean Dice 0.887 for whole tumour (95% interval 0.872 to 0.902), 0.783 for tumour core (0.736 to 0.823) and 0.731 for enhancing tumour (0.665 to 0.791).">

</div>

> [!NOTE]
> This is a personal learning project covering coding, data and machine learning, not commissioned research or a professional study. It is **not a medical device**. The scans come from the Medical Segmentation Decathlon under CC BY-SA 4.0, which allows sharing with credit, so this page and the [live explorer](https://brain-tumour-explorer.streamlit.app) show three example test patients. Every number and chart can be traced to the code and outputs in this repository.

## The question

<table>
<tr>
<td width="50%" valign="top">

**The data.** Task01 of the Medical Segmentation Decathlon holds 484 MRI scans of patients with glioma, drawn from the BraTS 2016 and 2017 challenges (Simpson et al., 2019; Antonelli et al., 2022). Each scan has four sequences (FLAIR, T1, T1 after contrast and T2) at 1 mm, and expert raters labelled every voxel as oedema, non-enhancing tumour or enhancing tumour (Menze et al., 2015; Bakas et al., 2017).

</td>
<td width="50%" valign="top">

**The problem.** A glioma is scored as three nested regions: the whole tumour, the tumour core inside it and the enhancing tumour inside that. Each region shows best on a different sequence, so the model sees all four at once, in 3D, where one slice at a time would lose the shape. The regions overlap, so each gets its own output and is scored with Dice, the overlap between two outlines.

</td>
</tr>
</table>

> [!IMPORTANT]
> **How closely can a 3D U-Net, trained for about two hours on one home GPU, match the expert outlines of the three tumour regions on unseen (test) patients?**

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/flow-dark.svg">
  <img src="docs/media/flow-light.svg" width="100%" alt="The pipeline: four MRI sequences per patient at 1 mm; cropped to the brain and scaled per sequence; trained on two 128-cubed crops per patient, two in three centred on tumour; a MONAI 3D U-Net with residual units; three overlapping region outputs (whole tumour, tumour core, enhancing tumour), each through a sigmoid; scored with Dice per region on unseen (test) patients.">
</picture>

| | |
|---|---|
| **Train** | 339 patients, 120 epochs of two random 128 × 128 × 128 crops each, two in three centred on tumour. Dice plus cross-entropy loss, AdamW with a cosine learning rate, random flips and brightness changes, bfloat16 mixed precision. About 2 h 20 min on an RTX 3060 Ti. |
| **Tune** | 73 patients, outlined in full every 5 epochs. The checkpoint with the highest mean Dice was kept; that was the last one, epoch 120. |
| **Test** | 72 patients, none seen in training or tuning, split by patient with a fixed seed ([splits.csv](runs/2026-12-18/splits.csv)). Each whole scan is outlined once by a sliding 128³ window and scored once, after training. |
| **Uncertainty** | 95% intervals from resampling whole test patients 1,000 times. |
| **Scope** | One seed, one dataset, and Dice only: no boundary distance and no second run to show the spread between seeds. |

## Results

Values are Dice on the 72 test patients, with 95% patient-bootstrap intervals in brackets. Full numbers for every patient are in [test_dice.csv](runs/2026-12-18/test_dice.csv), and the summary in [results.md](runs/2026-12-18/results.md).

| Region | Patients scored | Mean Dice | Median | Patients at 0.8 or above |
|---|---|---|---|---|
| Whole tumour | 72 | 0.887 [0.872, 0.902] | 0.906 | 62 of 72 |
| Tumour core | 72 | 0.783 [0.736, 0.823] | 0.844 | 42 of 72 |
| Enhancing tumour | 71 | 0.731 [0.665, 0.791] | 0.839 | 45 of 71 |

> [!IMPORTANT]
> **The model matches the whole tumour closely on almost every patient, and its misses on the enhancing tumour are mostly tiny tumours.** Ten patients scored below 0.5 for enhancing tumour, and nine of them had less than 1 ml of it in the reference outline. Two had none at all, and the model marked a little anyway. On the 60 patients with at least 1 ml, mean enhancing-tumour Dice is 0.824 [0.786, 0.854].

The means sit below the medians because a few patients score very low. Dice punishes small regions hard: missing 100 voxels out of 100 gives 0, while missing 100 out of 30,000 barely registers. One test patient had no enhancing tumour in either outline, so that region has no Dice for them and is left out instead of counted as a perfect match. Tuning Dice levelled off from about epoch 90 (whole tumour 0.904 at 90, 0.905 at 120), so a longer run would gain little.

<div align="center">

<img src="runs/2026-12-18/dice_by_region.png" width="100%" alt="Dot plot of test Dice for each patient in three columns: whole tumour, tumour core and enhancing tumour, each with its mean and 95% interval. Whole tumour is tight around 0.9 with one patient near 0.6. Tumour core spreads down to about 0.1. Enhancing tumour has most patients above 0.7 and a cluster at 0.">

<sub>Each dot is one test patient; white is the mean with its 95% interval. Whole tumour sits tightly around 0.9. The enhancing-tumour dots at 0 are patients with little or no enhancing tumour in the reference.</sub>

</div>

## Good, typical and hard

<div align="center">

<img src="runs/2026-12-18/examples.png" width="80%" alt="Three test patients, one per row, each with two axial MRI slices: FLAIR with the whole-tumour outlines and T1 with contrast with the enhancing-tumour outlines. The reference outline is teal and solid, the model's yellow and dashed. Good: Dice 0.97 and 0.96, outlines almost on top of each other. Typical: 0.91 and 0.89, close, with a few small extra spots from the model. Hard: 0.59 and 0, the outlines only partly overlap and the model misses a small enhancing patch.">

<sub>The test patients with the best, median and worst whole-tumour Dice (BRATS_451, BRATS_319 and BRATS_077), on the axial slice with the most tumour. Teal is the reference, yellow dashed is the model. In the hard case the model marks about as much whole tumour as the reference (36.5 ml against 36.6 ml), but only partly in the same place, and it misses a 0.3 ml enhancing patch entirely. Scans: Medical Segmentation Decathlon, CC BY-SA 4.0.</sub>

</div>

<div align="center">

<img src="docs/media/sweep.webp" width="100%" alt="Animation: axial slices sweep up and back down through the typical test patient (BRATS_319), one every 2 mm. Left, FLAIR with the whole-tumour outlines; right, T1 with contrast with the enhancing-tumour outlines. The teal reference and yellow dashed model outlines stay close on almost every slice; the model adds a few small specks the reference does not have.">

<sub>The typical test patient, slice by slice. Teal is the reference, yellow dashed is the model. Drawn by `animate.py` from the example scans (CC BY-SA 4.0).</sub>

</div>

<details>
<summary><b>Show the training curves</b></summary>

<img src="runs/2026-12-18/training.png" width="100%" alt="Two charts. Left: training loss falls fast over the first five epochs, then slowly from about 0.35 to 0.20 by epoch 120. Right: mean tuning Dice for the three regions, checked every 5 epochs, rising quickly and flattening after about epoch 60, ending near 0.90, 0.83 and 0.79.">

<sub>Training loss (Dice plus cross-entropy) and mean Dice on the 73 tuning patients every 5 epochs, from [history.csv](runs/2026-12-18/history.csv).</sub>

</details>

## The explorer

<div align="center">

<img src="docs/media/surface.webp" width="100%" alt="Animation: two brains turn side by side, the reference on the left and the model on the right, for the typical test patient. Inside each faint brain surface, the whole tumour is teal, the tumour core yellow and the enhancing tumour violet. The two sets of regions have nearly the same shape and place; the model's whole tumour has a few extra small islands.">

<sub>The same patient in 3D: the reference regions on the left, the model's on the right. The enhancing tumour (violet) is a rim that wraps most of the core. Drawn by `animate.py`; the explorer lets you turn it yourself.</sub>

</div>

**[brain-tumour-explorer.streamlit.app](https://brain-tumour-explorer.streamlit.app)** shows the three example test patients in 3D. The scans may be shared under their licence, so it runs online, unlike the bleed project's explorer.

| You choose | You get |
|---|---|
| A test patient | The good, typical or hard case above. |
| A scan and a region | FLAIR or T1 with contrast; whole tumour, tumour core or enhancing tumour. |
| A point in the head | Axial, coronal and sagittal slices through it, with the reference outline in teal and the model's dashed in yellow. |
| | A 3D surface of both outlines you can turn, and each region's Dice and volume in ml. |

## Where each part comes from

<details>
<summary><b>Show where each part comes from, with data and font credits</b></summary>

| Part | Status | Source |
|---|---|---|
| MRI scans, four sequences | Observed (BraTS 2016 and 2017, several institutions) | Medical Segmentation Decathlon, Task01 |
| Oedema, non-enhancing and enhancing tumour labels | Reported (expert raters) | Menze et al. (2015), Bakas et al. (2017) |
| Brain crop and per-sequence scaling | Derived by this project | `prepare.py`, `tumourmri/data.py` |
| 70/15/15 patient split | Chosen by this project (seed 0) | `tumourmri/data.py`, `runs/2026-12-18/splits.csv` |
| Region outlines on the test patients | Model output | this project |
| Dice per region | Computed against the reference labels | `tumourmri/metrics.py` |
| Confidence intervals | Estimated (patient bootstrap) | `tumourmri/report.py` |
| Example cases and the slices in the charts and banner | Adapted from the data (8-bit greys, cropped) | `evaluate.py`, `summarize.py` |

The data is from the Medical Segmentation Decathlon, used under CC BY-SA 4.0. The scans are not in this repository, apart from the three example test patients in `examples/`, which stay under CC BY-SA 4.0 with the charts that show them; see [DATA-LICENCES.md](DATA-LICENCES.md). The other README media are this project's own charts and diagrams. No figures from other authors are reproduced.

Fonts are stored in `static/fonts/`, each with its SIL Open Font License 1.1 file: [Manrope](https://github.com/sharanda/manrope) (The Manrope Project Authors), [Barlow Semi Condensed](https://github.com/jpt/barlow) (The Barlow Project Authors) and [JetBrains Mono](https://github.com/JetBrains/JetBrainsMono) (The JetBrains Mono Project Authors). The banner and figures strip embed Barlow Semi Condensed and JetBrains Mono.

</details>

## Run it

Code and method, step by step: [WALKTHROUGH.md](WALKTHROUGH.md) · File licences: [DATA-LICENCES.md](DATA-LICENCES.md)

<details>
<summary><b>Download, install, train, explore</b></summary>

### Download the data

Download `Task01_BrainTumour.tar` (7.6 GB) from medicaldecathlon.com and unpack it anywhere outside the repository. Converting it needs about 14 GB more; an internal SSD makes training much faster than a USB drive.

### Install

I tested this on Windows 11 with Python 3.13.7 and an RTX 3060 Ti (8 GB). The explorer needs only `requirements.txt`; training needs `requirements-train.txt`. Install the GPU build of PyTorch first:

```bash
python -m venv .venv
.venv/Scripts/pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
.venv/Scripts/pip install -r requirements-train.txt
```

### Train and evaluate

```bash
.venv/Scripts/python -m pytest                                                  # 19 unit tests, no data needed
.venv/Scripts/python prepare.py TASK01_DIR data/prepared                        # crop, scale, split: about 25 minutes
.venv/Scripts/python train.py --data data/prepared --out runs/my_run --epochs 120 --resume
.venv/Scripts/python evaluate.py --data data/prepared --run runs/my_run         # test patients, once
.venv/Scripts/python summarize.py runs/my_run                                   # results.md and the charts
```

`--resume` carries on from the last finished epoch after a pause or a restart. To watch it, run `python progress.py` in a second terminal: it shows a bar for each stage, with time left and the best tuning Dice so far.

### Explore

```bash
.venv/Scripts/streamlit run explorer.py
```

It reads `examples/`, which `evaluate.py` rewrites with your own run's good, typical and hard test patients.

### Code layout

| Path | Role |
|---|---|
| `prepare.py` | NIfTI to cropped, scaled arrays, in parallel; writes the patient split |
| `tumourmri/data.py` | nested regions, per-sequence scaling, patient split |
| `tumourmri/model.py`, `train.py` | MONAI 3D U-Net, random crops, bfloat16 training, sliding-window tuning checks, resumable checkpoints |
| `tumourmri/metrics.py`, `tumourmri/report.py` | Dice per region, patient bootstrap, example picks, 8-bit greys |
| `evaluate.py`, `summarize.py` | one scoring run on the test patients, then the table and charts |
| `tumourmri/view.py`, `explorer.py` | plane cuts and tumour surfaces, and the Streamlit app |
| `animate.py` | the two README animations |
| `progress.py` | live progress bars for every stage |

### Limitations

- One seed and one dataset. BraTS scans were already registered, resampled to 1 mm and skull-stripped, so this says nothing about raw scans from a new hospital.
- Training saw 128³ crops only; whole scans are outlined by a sliding window, which can leave small specks far from the tumour.
- Dice alone hides how far an outline strays at its edges, and it swings hard on very small regions.
- The reference outlines come from raters who sometimes disagree with each other, which caps the Dice any model can reach.

</details>

<details>
<summary><b>Built with</b></summary>

- Model and training: Python 3.13, PyTorch 2.14 (CUDA 12.6) and MONAI 1.6 for the 3D U-Net, the loss, the crops and sliding-window inference.
- Data: nibabel 5.5 reads the NIfTI scans; NumPy and pandas handle arrays and tables.
- Evaluation and plots: project-specific Dice and patient bootstrap, matplotlib with `observatory.mplstyle`.
- Explorer: Streamlit 1.68 with `.streamlit/config.toml` and the self-hosted fonts, plotly for the 3D surfaces and scikit-image for marching cubes.
- README graphics: SVG banner, figures strip and pipeline diagram drawn in Python with embedded fonts; `animate.py` draws the slice sweep and the turning 3D view with matplotlib and saves them as animated WebP with Pillow.
- Tests: 19 pytest tests on small synthetic volumes, covering the regions, scaling, split, Dice, the model's shape, crops, the bootstrap, the summary, the viewer helpers, the explorer, the animations and the progress bar.

</details>

<details>
<summary><b>References</b></summary>

**Research papers**

- Antonelli, M., Reinke, A., Bakas, S., Farahani, K., Kopp-Schneider, A., Landman, B.A. et al. (2022) 'The Medical Segmentation Decathlon', *Nature Communications*, 13, 4128. doi:10.1038/s41467-022-30695-9.
- Bakas, S., Akbari, H., Sotiras, A., Bilello, M., Rozycki, M., Kirby, J.S., Freymann, J.B., Farahani, K. and Davatzikos, C. (2017) 'Advancing The Cancer Genome Atlas glioma MRI collections with expert segmentation labels and radiomic features', *Scientific Data*, 4, 170117. doi:10.1038/sdata.2017.117.
- Çiçek, Ö., Abdulkadir, A., Lienkamp, S.S., Brox, T. and Ronneberger, O. (2016) '3D U-Net: learning dense volumetric segmentation from sparse annotation', *MICCAI 2016*, Lecture Notes in Computer Science, 9901, pp. 424–432. doi:10.1007/978-3-319-46723-8_49.
- Kerfoot, E., Clough, J., Oksuz, I., Lee, J., King, A.P. and Schnabel, J.A. (2019) 'Left-ventricle quantification using residual U-Net', *Statistical Atlases and Computational Models of the Heart (STACOM 2018)*, Lecture Notes in Computer Science, 11395, pp. 371–380. doi:10.1007/978-3-030-12029-0_40.
- Menze, B.H., Jakab, A., Bauer, S., Kalpathy-Cramer, J., Farahani, K., Kirby, J. et al. (2015) 'The Multimodal Brain Tumor Image Segmentation Benchmark (BRATS)', *IEEE Transactions on Medical Imaging*, 34(10), pp. 1993–2024. doi:10.1109/TMI.2014.2377694.
- Simpson, A.L., Antonelli, M., Bakas, S., Bilello, M., Farahani, K., van Ginneken, B. et al. (2019) 'A large annotated medical image dataset for the development and evaluation of segmentation algorithms', arXiv:1902.09063. doi:10.48550/arXiv.1902.09063.

**Data**

- Medical Segmentation Decathlon (2018) *Task01_BrainTumour*. medicaldecathlon.com. CC BY-SA 4.0.

**Software**

- Cardoso, M.J., Li, W., Brown, R., Ma, N., Kerfoot, E., Wang, Y. et al. (2022) 'MONAI: an open-source framework for deep learning in healthcare', arXiv:2211.02701. doi:10.48550/arXiv.2211.02701.
- Paszke, A. et al. (2019) 'PyTorch: an imperative style, high-performance deep learning library', *Advances in Neural Information Processing Systems 32 (NeurIPS 2019)*. arXiv:1912.01703, doi:10.48550/arXiv.1912.01703.

Accessed 19 December 2026.

</details>

## Licence

Code: [MIT](LICENSE). Fonts in `static/fonts/`: SIL Open Font License 1.1. The scans and labels are under CC BY-SA 4.0 from the Medical Segmentation Decathlon. The three example cases in `examples/`, `runs/2026-12-18/examples.png`, the two animations in `docs/media/` and the banner's outlines are adaptations of that data, shared under the same licence. Other charts and graphics are this project's own. See [DATA-LICENCES.md](DATA-LICENCES.md).
