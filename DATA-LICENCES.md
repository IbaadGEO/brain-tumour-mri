# Data licences

The MIT licence in `LICENSE` covers the code only. The scans and labels come from the Medical Segmentation Decathlon (MSD), Task01 BrainTumour, which is shared under the Creative Commons Attribution-ShareAlike 4.0 licence (CC BY-SA 4.0). Its cases come from the BraTS 2016 and 2017 challenges.

| Item | Where it is | Terms |
|---|---|---|
| MRI scans (NIfTI, four sequences) and the reference labels | Not included, because of size (7.6 GB). Available from medicaldecathlon.com | CC BY-SA 4.0: credit the source and share adapted material under the same licence |
| The converted copy made by `prepare.py` (`*_img.npy`, `*_lab.npy`) | Not included (git-ignored) | CC BY-SA 4.0, as an adaptation of the data |
| Three example test patients in `examples/` (FLAIR and T1gd as 8-bit greys cropped to the brain, the reference labels, this project's model labels and its confidence for each region) | Included, and shown by the explorer and the README charts | CC BY-SA 4.0, as an adaptation of the data. Credit: Medical Segmentation Decathlon, Task01 BrainTumour (BraTS 2016 and 2017) |
| `runs/*/examples.png` | Included | CC BY-SA 4.0, because it draws slices of the example scans |
| Trained weights (`runs/*/checkpoints/`) | Not included (git-ignored) | Kept out to keep the repository small |
| Results tables and the other charts in `runs/` | Included | Summary numbers computed by this project |
| README graphics in `docs/media/` | Included | Drawn by this project from summary numbers and the example cases; the ones that show a scan are CC BY-SA 4.0 |
| Fonts in `static/fonts/` | Included | SIL Open Font License 1.1 (licence files alongside) |

## Citation

Anyone publishing work that uses the data should cite the Decathlon and the BraTS papers it asks for:

Antonelli M, Reinke A, Bakas S, et al. The Medical Segmentation Decathlon. *Nature Communications* 2022;13:4128. https://doi.org/10.1038/s41467-022-30695-9

Simpson AL, Antonelli M, Bakas S, et al. A large annotated medical image dataset for the development and evaluation of segmentation algorithms. arXiv:1902.09063, 2019. https://doi.org/10.48550/arXiv.1902.09063

Menze BH, Jakab A, Bauer S, et al. The Multimodal Brain Tumor Image Segmentation Benchmark (BRATS). *IEEE Transactions on Medical Imaging* 2015;34(10):1993–2024. https://doi.org/10.1109/TMI.2014.2377694

Bakas S, Akbari H, Sotiras A, et al. Advancing The Cancer Genome Atlas glioma MRI collections with expert segmentation labels and radiomic features. *Scientific Data* 2017;4:170117. https://doi.org/10.1038/sdata.2017.117
