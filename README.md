<div align="center">

<img src="docs/media/banner.svg" width="100%" alt="Brain Tumour MRI: a 3D U-Net outlines glioma regions, tested on unseen (test) patients. Behind the title, the reference outlines of one test patient on an axial slice: whole tumour, tumour core and enhancing tumour, drawn from the labels only.">

![Python 3.13](https://img.shields.io/badge/Python-3.13-56c7b8?style=flat-square&labelColor=161c22) ![PyTorch 2.14](https://img.shields.io/badge/PyTorch-2.14-56c7b8?style=flat-square&labelColor=161c22) ![MONAI 1.6](https://img.shields.io/badge/MONAI-1.6-56c7b8?style=flat-square&labelColor=161c22) ![3D U-Net](https://img.shields.io/badge/model-3D_U--Net-56c7b8?style=flat-square&labelColor=161c22) [![Explorer: Streamlit](https://img.shields.io/badge/explorer-live-56c7b8?style=flat-square&labelColor=161c22)](https://brain-tumour-explorer.streamlit.app) [![Data: CC BY-SA 4.0](https://img.shields.io/badge/data-CC_BY--SA_4.0-8b949a?style=flat-square&labelColor=161c22)](DATA-LICENCES.md) [![Code: MIT](https://img.shields.io/badge/code-MIT-8b949a?style=flat-square&labelColor=161c22)](LICENSE)

**[The question](#the-question)** · **[Results](#results)** · **[Examples](#good-typical-and-hard)** · **[The explorer](#the-explorer)** · **[Run it](#run-it)**

<img src="docs/media/glance.svg" width="100%" alt="At a glance: 72 unseen test patients out of 484, split by patient; mean Dice 0.887 for whole tumour (95% interval 0.872 to 0.902), 0.783 for tumour core (0.736 to 0.823) and 0.731 for enhancing tumour (0.665 to 0.791).">

</div>

## The question

On one of the scans, my model put the whole tumour at 36.5 ml. The expert outline came to 36.6 ml. Going off those two numbers alone, I'd have thought it had done really well.

That patient actually had the lowest whole-tumour Dice score (0.59) in my test set. You can see why in the [third example below](#good-typical-and-hard). The volumes were almost identical, but the outlines only partly overlapped.

I wanted to see how closely I could get a 3D U-Net to match the expert outlines on unseen (test) patients, with about two hours of training on my own GPU.

### What I asked the model to outline

I used 484 MRI scans of patients with glioma from Task01 of the Medical Segmentation Decathlon. The scans came from the 2016 and 2017 BraTS challenges (Simpson et al., 2019 and Antonelli et al., 2022). Each has four MRI sequences at 1 mm resolution, FLAIR, T1, T1 after contrast and T2. I gave the model all four together in 3D so it could follow the shape of the tumour across slices.

The expert labels distinguish oedema, non-enhancing tumour and enhancing tumour (Menze et al., 2015 and Bakas et al., 2017). I used those labels to score three overlapping regions.

- The **whole tumour** includes the surrounding oedema.
- The **tumour core** excludes that oedema.
- The **enhancing tumour** is the part of the core that enhances after contrast.

A voxel can belong to all three regions, so I gave each region its own output. I measured the overlap between each prediction and the expert outline using Dice. A score of 1 means they overlap perfectly and 0 means they don't overlap at all when at least one outline is present.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/flow-dark.svg">
  <img src="docs/media/flow-light.svg" width="100%" alt="The pipeline: four MRI sequences per patient at 1 mm; cropped to the brain and scaled per sequence; trained on two 128-cubed crops per patient, two in three centred on tumour; a MONAI 3D U-Net with residual units; three overlapping region outputs (whole tumour, tumour core, enhancing tumour), each through a sigmoid; scored with Dice per region on unseen (test) patients.">
</picture>

### How I trained it

I split the 484 patients once using a fixed seed. You can check which patients went into each set in [splits.csv](runs/2026-12-18/splits.csv).

| Split | What I did |
|---|---|
| 339 training patients | I took two random 128 × 128 × 128 crops per patient per epoch. Around two thirds of the crops were centred on tumour tissue. |
| 73 tuning patients | Every five epochs I ran the model on the full scans and kept the checkpoint with the highest mean Dice. That ended up being epoch 120. |
| 72 test patients | Once I'd chosen the checkpoint, I used a sliding 128³ window to outline each full scan and scored it once. |

The 120 epochs took about 2 hours and 20 minutes on a single consumer GPU. I combined Dice loss with cross-entropy and used AdamW with a cosine learning rate, random flips, brightness changes and bfloat16 mixed precision.

## Results

I've included both the mean and the median because a few very low scores pulled the averages down. The brackets show 95% intervals from resampling the test patients 1,000 times. You can see [each patient's scores](runs/2026-12-18/test_dice.csv) or read the [full summary](runs/2026-12-18/results.md).

| Region | Patients scored | Mean Dice | Median | Patients at 0.8 or above |
|---|---|---|---|---|
| Whole tumour | 72 | 0.887 [0.872, 0.902] | 0.906 | 62 of 72 |
| Tumour core | 72 | 0.783 [0.736, 0.823] | 0.844 | 42 of 72 |
| Enhancing tumour | 71 | 0.731 [0.665, 0.791] | 0.839 | 45 of 71 |

> [!IMPORTANT]
> **Whole-tumour Dice reached 0.8 or above for 62 of the 72 patients.** I was more interested in why the scores dropped so much for the enhancing tumour. Of the ten patients who scored below 0.5 for that region, nine had less than 1 ml of enhancing tumour in the expert outline.

For two of those patients, the experts hadn't marked any enhancing tumour at all and the model had marked a small amount. There was also one patient where both outlines were empty. Dice was undefined for that region, so I left it out. That's why the last row has 71 patients.

The size of the region makes a big difference here. Miss 100 voxels out of 100 and your Dice score is zero. Miss the same 100 out of 30,000 and the score barely changes if the rest lines up. Looking separately at the 60 patients with at least 1 ml of enhancing tumour, I got a mean Dice of 0.824 [0.786, 0.854].

By epoch 90, whole-tumour Dice on the tuning set was 0.904. Another 30 epochs took it to 0.905.

<div align="center">

<img src="runs/2026-12-18/dice_by_region.png" width="100%" alt="Dot plot of test Dice for each patient in three columns: whole tumour, tumour core and enhancing tumour, each with its mean and 95% interval. Whole tumour is tight around 0.9 with one patient near 0.6. Tumour core spreads down to about 0.1. Enhancing tumour has most patients above 0.7 and a cluster at 0.">

<sub>Each dot is one patient. The white markers show the means and their 95% intervals. Most whole-tumour scores cluster around 0.9. Look at the dots at zero for the enhancing tumour, where the expert outlines contained very little or none.</sub>

</div>

## Good, typical and hard

I ranked the test patients by whole-tumour Dice and picked the best, middle and worst cases. The order could change if you ranked them by tumour core or enhancing tumour instead.

<div align="center">

<img src="runs/2026-12-18/examples.png" width="80%" alt="Three test patients, one per row, each with two axial MRI slices: FLAIR with the whole-tumour outlines and T1 with contrast with the enhancing-tumour outlines. The reference outline is teal and solid, the model's yellow and dashed. Good: Dice 0.97 and 0.96, outlines almost on top of each other. Typical: 0.91 and 0.89, close, with a few small extra spots from the model. Hard: 0.59 and 0, the outlines only partly overlap and the model misses a small enhancing patch.">

<sub>From top to bottom, BRATS_451, BRATS_319 and BRATS_077, each on the axial slice with the most tumour. Follow the dashed yellow prediction against the teal expert outline. BRATS_077 is the 36.5 ml case I mentioned above. The model also missed a 0.3 ml patch of enhancing tumour entirely. Scans from the Medical Segmentation Decathlon, CC BY-SA 4.0.</sub>

</div>

<div align="center">

<img src="docs/media/sweep.webp" width="100%" alt="Animation: axial slices sweep up and back down through the typical test patient (BRATS_319), one every 2 mm. Left, FLAIR with the whole-tumour outlines; right, T1 with contrast with the enhancing-tumour outlines. The teal reference and yellow dashed model outlines stay close on almost every slice; the model adds a few small specks the reference does not have.">

<sub>Here's BRATS_319 one slice at a time. You can see where the yellow outline starts to separate from the teal one. I made this with `animate.py` using the example scans (CC BY-SA 4.0).</sub>

</div>

<details>
<summary><b>Show the training curves</b></summary>

<img src="runs/2026-12-18/training.png" width="100%" alt="Two charts. Left: training loss falls fast over the first five epochs, then slowly from about 0.35 to 0.20 by epoch 120. Right: mean tuning Dice for the three regions, checked every 5 epochs, rising quickly and flattening after about epoch 60, ending near 0.90, 0.83 and 0.79.">

<sub>I recorded the training loss (Dice plus cross-entropy) and checked mean Dice on all 73 tuning patients every five epochs. The values are in [history.csv](runs/2026-12-18/history.csv).</sub>

</details>

## The explorer

<div align="center">

<img src="docs/media/surface.webp" width="100%" alt="Animation: two brains turn side by side, the reference on the left and the model on the right, for the typical test patient. Inside each faint brain surface, the whole tumour is teal, the tumour core yellow and the enhancing tumour violet. The two sets of regions have nearly the same shape and place; the model's whole tumour has a few extra small islands.">

<sub>BRATS_319 in 3D, with the expert outline on the left and my model's on the right. The violet rim of enhancing tumour wraps around most of the core. I used `animate.py` for this view.</sub>

</div>

I put the three cases on **[brain-tumour-explorer.streamlit.app](https://brain-tumour-explorer.streamlit.app)**. The dataset licence allows me to share these examples with attribution.

If you're new to MRI or machine learning, open **Start here**. It walks through what the two scans show, where the experts marked the tumour and how closely my model matched them. A slider sets how sure the model has to be before it marks a voxel, and the picture and match score update as you move it. **Expert view** has the three-plane cuts and the 3D surfaces.

I'd start with Patient C (BRATS_077) and the enhancing tumour in step 3. The experts marked 0.3 ml there. Even when I let the model mark anything it's at least 5% sure of, the match only reaches 0.09.

| Tab | What you get |
|---|---|
| Start here | What FLAIR and T1 with contrast show, the expert outlines in plain names, and the model's outline coloured by where both marked, where only the model marked and where only the experts did. A live match score and a chart of how it changes with the confidence the model needs. |
| Expert view | Axial, coronal and sagittal slices through any point, with the reference outline in teal and the model's dashed in yellow, and a button to centre on the tumour. A 3D surface of both outlines you can turn, and each region's Dice and volume in ml. |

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

[WALKTHROUGH.md](WALKTHROUGH.md) · [DATA-LICENCES.md](DATA-LICENCES.md)

<details>
<summary><b>Download, install, train, explore</b></summary>

### Download the data

Download `Task01_BrainTumour.tar` (7.6 GB) from medicaldecathlon.com and unpack it outside the repository. Allow another 14 GB for the converted files. I'd use an internal SSD if you have one, as training is much slower over USB.

### Install

I used Python 3.13. Training needs an NVIDIA GPU with at least 8 GB of memory. If you only want to explore the examples, install `requirements.txt`. For training, install the GPU build of PyTorch first, followed by `requirements-train.txt`.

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

If you stop training, `--resume` picks up from the last completed epoch. I used `python progress.py` in a second terminal to see the time remaining for each stage and the best tuning Dice so far.

### Explore

```bash
.venv/Scripts/streamlit run explorer.py
```

The explorer reads from `examples/`. Running `evaluate.py` replaces those examples with the best, middle and worst cases from your own run.

### Code layout

| Path | Role |
|---|---|
| `prepare.py` | NIfTI to cropped, scaled arrays, in parallel; writes the patient split |
| `tumourmri/data.py` | nested regions, per-sequence scaling, patient split |
| `tumourmri/model.py`, `train.py` | MONAI 3D U-Net, random crops, bfloat16 training, sliding-window tuning checks, resumable checkpoints |
| `tumourmri/metrics.py`, `tumourmri/report.py` | Dice per region, patient bootstrap, example picks, 8-bit greys |
| `evaluate.py`, `summarize.py` | one scoring run on the test patients, then the table and charts |
| `tumourmri/view.py`, `tumourmri/guide.py`, `explorer.py` | plane cuts, tumour surfaces, the guide's colouring and match scores, and the Streamlit app |
| `animate.py` | the two README animations |
| `progress.py` | live progress bars for every stage |

### Limitations

- I trained once on one dataset, so I can't tell how much the results would vary with another seed. The BraTS scans were already registered, resampled to 1 mm and skull-stripped. I haven't tested raw scans from another hospital.
- I trained on 128³ crops. When the model works through a whole scan, it can leave small isolated predictions well away from the tumour.
- Dice measures overlap. It doesn't tell me how far apart the edges are, and a small error can dominate the score for a tiny region.
- Experts can disagree on where to draw a boundary. I'm measuring agreement with the supplied outlines.

</details>

<details>
<summary><b>Built with</b></summary>

- Model and training: Python 3.13, PyTorch 2.14 (CUDA 12.6) and MONAI 1.6 for the 3D U-Net, the loss, the crops and sliding-window inference.
- Data: nibabel 5.5 reads the NIfTI scans; NumPy and pandas handle arrays and tables.
- Evaluation and plots: project-specific Dice and patient bootstrap, matplotlib with `observatory.mplstyle`.
- Explorer: Streamlit 1.68 with `.streamlit/config.toml` and the self-hosted fonts, plotly for the 3D surfaces and scikit-image for marching cubes.
- README graphics: SVG banner, figures strip and pipeline diagram drawn in Python with embedded fonts; `animate.py` draws the slice sweep and the turning 3D view with matplotlib and saves them as animated WebP with Pillow.
- Tests: 24 pytest tests on small synthetic volumes, covering the regions, scaling, split, Dice, the model's shape, crops, the bootstrap, the summary, the viewer helpers, the plain-language guide, the explorer, the animations and the progress bar.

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

Accessed 19th of December 2026.

</details>

## Notices

This is a learning project and not a medical device. The scans are from the Medical Segmentation Decathlon (CC BY-SA 4.0), shown with credit. Every number and chart traces to the code and outputs in this repository.

## Licence

Code: [MIT](LICENSE). Fonts in `static/fonts/`: SIL Open Font License 1.1. The scans and labels are under CC BY-SA 4.0 from the Medical Segmentation Decathlon. The three example cases in `examples/`, `runs/2026-12-18/examples.png`, the two animations in `docs/media/` and the banner's outlines are adaptations of that data, shared under the same licence. Other charts and graphics are this project's own. See [DATA-LICENCES.md](DATA-LICENCES.md).
