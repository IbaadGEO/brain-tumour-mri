# Brain Tumour MRI

Three patients, one model. It outlines brain tumours on MRI, and I wanted to see how closely it matches the experts on people it wasn't trained on. Start with the one it got most wrong, or [open all three in the explorer](https://brain-tumour-explorer.streamlit.app).

## Case BRATS_077

<img src="docs/media/film-hard.svg" width="100%" alt="MRI slice of BRATS_077 with a large yellow patch in the cerebellum that only the model marked. Beside it, two bars of nearly equal length, 36.6 ml for the experts and 36.5 ml for the model, offset so that only 21.7 ml overlaps. Match score 0.59.">

The experts drew a 36.6 ml tumour. The model drew 36.5 ml. On volume alone I'd have thought it had done really well, but about 15 ml of each outline is somewhere the other isn't. In this slice, the one where they disagree most, the model has marked a large part of the cerebellum that the experts left clear.

It also missed a 0.3 ml patch of enhancing tumour completely.

## Case BRATS_319

<img src="docs/media/film-typical.svg" width="100%" alt="MRI slice of BRATS_319 with a yellow rim around the tumour where the model went further than the experts. The bars are 73.4 ml for the experts and 81.8 ml for the model, with 70.4 ml shared. Match score 0.91.">

This is the middle patient of the 72 I tested. The model covers nearly everything the experts marked, then goes 11.4 ml too far around the edges. Here is the whole scan, one slice at a time, with the experts in teal and the model dashed in yellow:

<img src="docs/media/sweep.webp" width="100%" alt="Animation: axial slices sweep up and back down through the typical test patient (BRATS_319), one every 2 mm. Left, FLAIR with the whole-tumour outlines; right, T1 with contrast with the enhancing-tumour outlines. The teal reference and yellow dashed model outlines stay close on almost every slice; the model adds a few small specks the reference does not have.">

## Case BRATS_451

<img src="docs/media/film-good.svg" width="100%" alt="MRI slice of BRATS_451 with thin slivers of colour at the tumour's edge. The bars are 186.3 ml for the experts and 182.7 ml for the model, with 179.0 ml shared. Match score 0.97.">

The best match in the set, and also the largest tumour of the three. Its worst disagreement is the teal patch near the middle of the brain, which the model left out.

I picked these three by how well the whole tumour matched. Ranked by tumour core, BRATS_177 would be the worst and BRATS_271 the best.

<sub>Untinted tumour is where both outlines agree. Each film shows the slice where they disagree most. Scans from the Medical Segmentation Decathlon, CC BY-SA 4.0.</sub>

In the **[explorer](https://brain-tumour-explorer.streamlit.app)** you can move the slider that sets how sure the model has to be. **Start here** explains the scans in plain words, and **Expert view** has three-plane cuts and 3D surfaces you can turn.

<details>
<summary>BRATS_319 in 3D</summary>

<img src="docs/media/surface.webp" width="100%" alt="Animation: two brains turn side by side, the reference on the left and the model on the right, for the typical test patient. Inside each faint brain surface, the whole tumour is teal, the tumour core yellow and the enhancing tumour violet. The two sets of regions have nearly the same shape and place; the model's whole tumour has a few extra small islands.">

Experts on the left, model on the right. The violet rim of enhancing tumour wraps around most of the core.

</details>

## All 72 patients

| Region | Patients scored | Mean Dice | Median | Patients at 0.8 or above |
|---|---|---|---|---|
| Whole tumour | 72 | 0.887 [0.872, 0.902] | 0.906 | 62 of 72 |
| Tumour core | 72 | 0.783 [0.736, 0.823] | 0.844 | 42 of 72 |
| Enhancing tumour | 71 | 0.731 [0.665, 0.791] | 0.839 | 45 of 71 |

Dice is the match score: 1 means the outlines overlap perfectly and 0 means they don't touch. The brackets are 95% intervals from resampling the test patients 1,000 times. Whole tumour includes the surrounding oedema, tumour core leaves it out, and enhancing tumour is the part of the core that lights up after contrast. You can read [every patient's scores](runs/2026-12-18/test_dice.csv) or the [full summary](runs/2026-12-18/results.md).

### Why the small ones score so badly

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/size-dark.svg">
  <img src="docs/media/size-light.svg" width="100%" alt="Scatter chart of enhancing-tumour Dice for 71 test patients against the volume the experts marked, on a log scale. Above 1 ml nearly every patient scores over 0.6. Below 1 ml most score under 0.5, and several score 0.">
</picture>

Ten patients scored below 0.5 for enhancing tumour, and nine of them had less than 1 ml of it. Miss 100 voxels out of 100 and the score is zero. Miss the same 100 out of 30,000 and it barely moves. For the 60 patients with at least 1 ml, mean Dice was 0.824 [0.786, 0.854].

The two dots at "none" are patients where the experts marked nothing and the model marked a little. In one more, both outlines were empty, which leaves Dice undefined, so the chart has 71 patients.

## How I trained it

I used 484 MRI scans of patients with glioma from Task01 of the Medical Segmentation Decathlon (Simpson et al., 2019 and Antonelli et al., 2022), which came from the 2016 and 2017 BraTS challenges. Experts had labelled the oedema, non-enhancing and enhancing tumour (Menze et al., 2015 and Bakas et al., 2017). A 3D U-Net sees all four sequences together, FLAIR, T1, T1 after contrast and T2, so it can follow the tumour across slices.

| Split | What I did |
|---|---|
| 339 training patients | I took two random 128 × 128 × 128 crops per patient per epoch. Around two thirds of the crops were centred on tumour tissue. |
| 73 tuning patients | Every five epochs I ran the model on the full scans and kept the checkpoint with the highest mean Dice. That ended up being epoch 120. |
| 72 test patients | Once I'd chosen the checkpoint, I used a sliding 128³ window to outline each full scan and scored it once. |

The split is by patient, and [splits.csv](runs/2026-12-18/splits.csv) says who went where. The 120 epochs took about 2 hours and 20 minutes on a single consumer GPU, with Dice loss plus cross-entropy, AdamW, a cosine learning rate, random flips, brightness changes and bfloat16 mixed precision. The last 30 epochs moved whole-tumour Dice on the tuning set from 0.904 to 0.905.

<details>
<summary>Training curves</summary>

<img src="runs/2026-12-18/training.png" width="100%" alt="Two charts. Left: training loss falls fast over the first five epochs, then slowly from about 0.35 to 0.20 by epoch 120. Right: mean tuning Dice for the three regions, checked every 5 epochs, rising quickly and flattening after about epoch 60, ending near 0.90, 0.83 and 0.79.">

<sub>I recorded the training loss (Dice plus cross-entropy) and checked mean Dice on all 73 tuning patients every five epochs. The values are in [history.csv](runs/2026-12-18/history.csv).</sub>

</details>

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
| Example cases and the slices in the case films | Adapted from the data (8-bit greys, cropped) | `evaluate.py`, `readme_figures.py` |

The data is from the Medical Segmentation Decathlon, used under CC BY-SA 4.0. The scans are not in this repository, apart from the three example test patients in `examples/`, which stay under CC BY-SA 4.0 with the charts that show them; see [DATA-LICENCES.md](DATA-LICENCES.md). The other README media are this project's own charts and diagrams. No figures from other authors are reproduced.

Fonts are stored in `static/fonts/`, each with its SIL Open Font License 1.1 file: [Manrope](https://github.com/sharanda/manrope) (The Manrope Project Authors), [Barlow Semi Condensed](https://github.com/jpt/barlow) (The Barlow Project Authors) and [JetBrains Mono](https://github.com/JetBrains/JetBrainsMono) (The JetBrains Mono Project Authors). The README figures embed Barlow Semi Condensed.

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
| `animate.py`, `readme_figures.py` | the README animations, case films and size chart |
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
- README graphics: `readme_figures.py` draws the case films and the size chart as SVG; `animate.py` draws the slice sweep and the turning 3D view with matplotlib and saves them as animated WebP with Pillow.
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

This is a learning project. The scans are from the Medical Segmentation Decathlon (CC BY-SA 4.0), shown with credit. Every number and chart traces to the code and outputs in this repository.

## Licence

Code: [MIT](LICENSE). Fonts in `static/fonts/`: SIL Open Font License 1.1. The scans and labels are under CC BY-SA 4.0 from the Medical Segmentation Decathlon. The three example cases in `examples/`, `runs/2026-12-18/examples.png`, and the case films and two animations in `docs/media/` are adaptations of that data, shared under the same licence. Other charts and graphics are this project's own. See [DATA-LICENCES.md](DATA-LICENCES.md).
