<div align="center">

# Brain tumour MRI

**A 3D U-Net segmenting glioma on MRI into three regions, tested on 72 unseen patients**

[![Live explorer](https://img.shields.io/badge/live_explorer-brain--tumour--explorer.streamlit.app-56c7b8?style=flat-square)](https://brain-tumour-explorer.streamlit.app) ![Data: MSD Task01](https://img.shields.io/badge/data-MSD_Task01_(BraTS)-2f9e44?style=flat-square) [![Code: MIT](https://img.shields.io/badge/code-MIT-868e96?style=flat-square)](LICENSE)

<img src="docs/media/sweep.webp" width="100%" alt="Axial slices through BRATS_319, one every 2 mm. Left: FLAIR with the whole-tumour outlines. Right: T1 with contrast and the enhancing-tumour outlines. The model outline, dashed yellow, follows the teal reference on almost every slice and adds a few small specks.">

<sub>BRATS_319, the median test patient. Reference outline in teal, model outline in dashed yellow. Scan from the Medical Segmentation Decathlon, CC BY-SA 4.0.</sub>

| **484** | **0.887** | **0.783** | **0.731** |
|:---:|:---:|:---:|:---:|
| patients | Dice, whole tumour | Dice, tumour core | Dice, enhancing tumour |

**[Open the live explorer](https://brain-tumour-explorer.streamlit.app)** · [Example patients](#example-patients) · [Tumour size](#tumour-size) · [Method](#method) · [Limitations](#limitations) · [References](#references)

<sub>By [Ibaad Sidik](https://github.com/IbaadGEO)</sub>

</div>

I trained a 3D U-Net (Çiçek et al., 2016) on the brain tumour task of the Medical Segmentation Decathlon (Antonelli et al., 2022) and measured its agreement with expert outlines on patients outside the training data. Agreement is reported as Dice, which is 1 for identical outlines and 0 for no overlap.

## Main results

- Mean Dice was 0.887 for whole tumour, 0.783 for tumour core and 0.731 for enhancing tumour.
- Whole-tumour Dice was 0.8 or above in 62 of 72 patients.
- Low enhancing-tumour scores were mostly from small volumes. Nine of the ten patients below 0.5 had less than 1 ml.
- In the 60 patients with at least 1 ml, mean enhancing-tumour Dice was 0.824.
- Total volume was a poor guide to agreement. In BRATS_077 the volumes differed by 0.1 ml, with a Dice of 0.59.

| Region | Patients scored | Mean Dice | Median | Patients at 0.8 or above |
|---|---|---|---|---|
| Whole tumour | 72 | 0.887 [0.872, 0.902] | 0.906 | 62 of 72 |
| Tumour core | 72 | 0.783 [0.736, 0.823] | 0.844 | 42 of 72 |
| Enhancing tumour | 71 | 0.731 [0.665, 0.791] | 0.839 | 45 of 71 |

<sub>Brackets: 95% intervals from resampling the test patients 1,000 times. Whole tumour includes the surrounding oedema, tumour core excludes it, and enhancing tumour is the part of the core that brightens after contrast. One patient had no enhancing tumour in either outline, so Dice is undefined. Data: [scores by patient](runs/2026-12-18/test_dice.csv), [full summary](runs/2026-12-18/results.md).</sub>

## Example patients

The three patients have the highest, median and lowest whole-tumour Dice in the test set. Each figure shows the slice with the largest disagreement. Teal was marked only by the experts and yellow only by the model.

### Highest: BRATS_451, Dice 0.97

<img src="docs/media/film-good.svg" width="100%" alt="FLAIR slice of BRATS_451 with thin areas of disagreement at the tumour edge. Reference 186.3 ml, model 182.7 ml, 179.0 ml shared. Dice 0.97.">

This is the largest tumour of the three. The main disagreement is an area near the middle of the brain that the model left out.

### Median: BRATS_319, Dice 0.91

<img src="docs/media/film-typical.svg" width="100%" alt="FLAIR slice of BRATS_319 with a yellow rim around the tumour. Reference 73.4 ml, model 81.8 ml, 70.4 ml shared. Dice 0.91.">

The model covered 70.4 of the 73.4 ml marked by the experts and added 11.4 ml, mostly around the edge.

<details>
<summary>BRATS_319 in 3D</summary>

<img src="docs/media/surface.webp" width="100%" alt="Rotating 3D surfaces for BRATS_319, reference on the left and model on the right. Whole tumour in teal, tumour core in yellow and enhancing tumour in violet. The regions have nearly the same shape and position. The model has a few extra small islands.">

<sub>Reference on the left, model on the right.</sub>

</details>

### Lowest: BRATS_077, Dice 0.59

<img src="docs/media/film-hard.svg" width="100%" alt="FLAIR slice of BRATS_077 with a large yellow area in the cerebellum marked only by the model. Reference 36.6 ml, model 36.5 ml, 21.7 ml shared. Dice 0.59.">

The volumes are almost equal, at 36.6 ml and 36.5 ml, but only 21.7 ml overlaps. The model marked a large part of the cerebellum that the experts did not, and missed a 0.3 ml area of enhancing tumour.

## Tumour size

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/size-dark.svg">
  <img src="docs/media/size-light.svg" width="100%" alt="Enhancing-tumour Dice for 71 test patients against the reference volume on a log scale. Above 1 ml nearly every patient is above 0.6. Below 1 ml most are under 0.5 and several are 0.">
</picture>

Dice is sensitive to small regions, because an error of a few voxels is a large share of the total. The 60 patients with at least 1 ml of enhancing tumour had a mean Dice of 0.824 [0.786, 0.854]. The two points at "none" are patients with no enhancing tumour in the reference and a small area marked by the model.

## Live explorer

The [explorer](https://brain-tumour-explorer.streamlit.app) shows the three example patients. **Overview** compares the scans, the reference regions and the model at any probability threshold. **Three planes and 3D** has linked slices and rotating surfaces.

## Method

The data are 484 MRI scans of patients with glioma from Task01 of the Medical Segmentation Decathlon (Simpson et al., 2019; Antonelli et al., 2022), taken from the 2016 and 2017 BraTS challenges. Experts labelled the oedema, non-enhancing tumour and enhancing tumour (Menze et al., 2015; Bakas et al., 2017). The network receives four sequences together: FLAIR, T1, T1 with contrast and T2.

| Partition | Patients | Use |
|---|:---:|---|
| Training | 339 | Two random 128³ crops per patient per epoch, about two thirds centred on tumour |
| Tuning | 73 | Full scans segmented every five epochs. The checkpoint with the highest mean Dice was kept (epoch 120) |
| Test | 72 | Full scans segmented once with a sliding 128³ window |

The network is the residual 3D U-Net in MONAI (Kerfoot et al., 2019; Cardoso et al., 2022). It was trained for 120 epochs with Dice and cross-entropy loss, AdamW, a cosine learning rate, random flips and brightness changes. Training took about 2 hours 20 minutes on a single consumer GPU. Whole-tumour Dice on the tuning patients changed from 0.904 to 0.905 over the last 30 epochs. The partition of every patient is in [splits.csv](runs/2026-12-18/splits.csv), and a full description is in [WALKTHROUGH.md](WALKTHROUGH.md).

<details>
<summary>Training curves</summary>

<img src="runs/2026-12-18/training.png" width="100%" alt="Left: training loss falls from the first epochs to about 0.20 at epoch 120. Right: mean tuning Dice for the three regions, flattening after about epoch 60 and ending near 0.90, 0.83 and 0.79.">

<sub>Training loss, and mean Dice on the 73 tuning patients every five epochs. Values: [history.csv](runs/2026-12-18/history.csv).</sub>

</details>

### Limitations

- One model was trained on one dataset, so the variation between seeds is unknown.
- The BraTS scans were already registered, resampled to 1 mm and skull-stripped. Unprocessed scans from another hospital were not tested.
- Training on crops can leave small isolated predictions away from the tumour in a full scan.
- Dice does not measure the distance between outlines.
- Experts can disagree on a boundary. The scores measure agreement with the supplied outlines.

<details>
<summary><b>Sources and credits for each part</b></summary>

| Part | Status | Source |
|---|---|---|
| MRI scans, four sequences | Observed (BraTS 2016 and 2017, several institutions) | Medical Segmentation Decathlon, Task01 |
| Oedema, non-enhancing and enhancing tumour labels | Reported (expert raters) | Menze et al. (2015), Bakas et al. (2017) |
| Brain crop and per-sequence scaling | Derived by this project | `prepare.py`, `tumourmri/data.py` |
| 70/15/15 patient split | Chosen by this project (seed 0) | `tumourmri/data.py`, `runs/2026-12-18/splits.csv` |
| Region outlines on the test patients | Model output | this project |
| Dice per region | Computed against the reference labels | `tumourmri/metrics.py` |
| Confidence intervals | Estimated (patient bootstrap) | `tumourmri/report.py` |
| Example cases and the slices in the example figures | Adapted from the data (8-bit greys, cropped) | `evaluate.py`, `readme_figures.py` |

The data is from the Medical Segmentation Decathlon, used under CC BY-SA 4.0. The scans are not in this repository, apart from the three example test patients in `examples/`, which stay under CC BY-SA 4.0 with the charts that show them; see [DATA-LICENCES.md](DATA-LICENCES.md). The other README media are this project's own charts and diagrams. No figures from other authors are reproduced.

Fonts are stored in `static/fonts/`, each with its SIL Open Font License 1.1 file: [Manrope](https://github.com/sharanda/manrope) (The Manrope Project Authors), [Barlow Semi Condensed](https://github.com/jpt/barlow) (The Barlow Project Authors) and [JetBrains Mono](https://github.com/JetBrains/JetBrainsMono) (The JetBrains Mono Project Authors). The README figures embed Barlow Semi Condensed.

</details>

## Run it

[WALKTHROUGH.md](WALKTHROUGH.md) · [DATA-LICENCES.md](DATA-LICENCES.md)

<details>
<summary><b>Download, install, train, explore</b></summary>

### Download the data

Download `Task01_BrainTumour.tar` (7.6 GB) from medicaldecathlon.com and unpack it outside the repository. The converted files need another 14 GB. Training is much slower from a USB drive than from an internal SSD.

### Install

Python 3.13. The explorer needs only `requirements.txt`. Training needs an NVIDIA GPU with at least 8 GB of memory, the GPU build of PyTorch and `requirements-train.txt`.

```bash
python -m venv .venv
.venv/Scripts/pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
.venv/Scripts/pip install -r requirements-train.txt
```

### Train and evaluate

```bash
.venv/Scripts/python -m pytest                                                  # 24 unit tests, no data needed
.venv/Scripts/python prepare.py TASK01_DIR data/prepared                        # crop, scale, split: about 25 minutes
.venv/Scripts/python train.py --data data/prepared --out runs/my_run --epochs 120 --resume
.venv/Scripts/python evaluate.py --data data/prepared --run runs/my_run         # test patients, once
.venv/Scripts/python summarize.py runs/my_run                                   # results.md and the charts
```

`--resume` continues from the last completed epoch. `python progress.py` in a second terminal shows the time remaining for each stage and the best tuning Dice so far.

### Explore

```bash
.venv/Scripts/streamlit run explorer.py
```

The explorer reads from `examples/`. `evaluate.py` replaces those examples with the highest, median and lowest cases of a new run.

### Code layout

| Path | Role |
|---|---|
| `prepare.py` | NIfTI to cropped, scaled arrays, in parallel; writes the patient split |
| `tumourmri/data.py` | nested regions, per-sequence scaling, patient split |
| `tumourmri/model.py`, `train.py` | MONAI 3D U-Net, random crops, bfloat16 training, sliding-window tuning checks, resumable checkpoints |
| `tumourmri/metrics.py`, `tumourmri/report.py` | Dice per region, patient bootstrap, example picks, 8-bit greys |
| `evaluate.py`, `summarize.py` | one scoring run on the test patients, then the table and charts |
| `tumourmri/view.py`, `tumourmri/guide.py`, `explorer.py` | plane cuts, tumour surfaces, slice colouring and Dice by threshold, and the Streamlit app |
| `animate.py`, `readme_figures.py` | the README animations, example figures and size chart |
| `progress.py` | live progress bars for every stage |

</details>

<details>
<summary><b>Built with</b></summary>

- Model and training: Python 3.13, PyTorch 2.14 (CUDA 12.6) and MONAI 1.6 for the 3D U-Net, the loss, the crops and sliding-window inference.
- Data: nibabel 5.5 reads the NIfTI scans; NumPy and pandas handle arrays and tables.
- Evaluation and plots: project-specific Dice and patient bootstrap, matplotlib with `observatory.mplstyle`.
- Explorer: Streamlit 1.68 with `.streamlit/config.toml` and the self-hosted fonts, plotly for the 3D surfaces and scikit-image for marching cubes.
- README graphics: `readme_figures.py` draws the example figures and the size chart as SVG; `animate.py` draws the slice sweep and the turning 3D view with matplotlib and saves them as animated WebP with Pillow.
- Tests: 24 pytest tests on small synthetic volumes, covering the regions, scaling, split, Dice, the model's shape, crops, the bootstrap, the summary, the viewer helpers, the overview helpers, the explorer, the animations and the progress bar.

</details>

## References

<details>
<summary><b>Papers, data and software</b></summary>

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

Accessed 19th of December 2026.

</details>

## Notices

This is a learning project.

## Licence

Code: [MIT](LICENSE). Fonts in `static/fonts/`: SIL Open Font License 1.1. The scans and labels are under CC BY-SA 4.0 from the Medical Segmentation Decathlon. The three example cases in `examples/`, `runs/2026-12-18/examples.png`, and the example figures and two animations in `docs/media/` are adaptations of that data, shared under the same licence. Other charts and graphics are this project's own. See [DATA-LICENCES.md](DATA-LICENCES.md).
