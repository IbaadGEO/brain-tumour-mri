# Brain Tumour MRI: design

Approved 18th of December 2026.

## Intent
Train a model that outlines brain tumours on MRI, test it on unseen (test) patients, and show the scans with both outlines in a live explorer. A learning project in the same style as the ECG and brain bleed repos. Not a medical device.

## Data
MSD Task01 BrainTumour (BraTS 2016/2017 cases), 484 labelled scans, CC BY-SA 4.0.
- 4 sequences per scan (FLAIR, T1, T1 with contrast, T2), 240 × 240 × 155.
- Labels: 0 background, 1 oedema, 2 non-enhancing tumour, 3 enhancing tumour.
- Reported regions: whole tumour (1, 2, 3), tumour core (2, 3), enhancing tumour (3).
- Raw data stays out of Git. Images may be shown with credit and share-alike.

## Approach
- Patient split 70 / 15 / 15 (train / tune / test), fixed seed, saved to a file.
- MONAI 3D U-Net, 4 channels in, 3 region channels out (sigmoid), Dice + BCE loss, AdamW, mixed precision, 128³ random crops biased towards tumour.
- Per-channel z-score on non-zero brain voxels.
- Sliding-window inference on whole scans. Best tune-set checkpoint kept.
- One seed first. Time one epoch, then pick a run length near 2 hours.

## Results
Dice per region on test patients with patient-bootstrap intervals; good, typical and hard examples.

## Explorer
Streamlit: pick a test patient, three linked planes, reference vs model outline, 3D tumour surface.

## Not now
The combined bleed + tumour explorer. Code is laid out so a second model can plug in later.

## Approaches considered
- 2D U-Net on slices: runs on CPU, but loses 3D context; the GPU makes it unnecessary.
- React + Three.js viewer: more work, no free hosting; Streamlit matches the ECG explorer.
