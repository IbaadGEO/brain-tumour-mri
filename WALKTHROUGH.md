# Walkthrough

This follows one scan from the Decathlon download to a number in the results table.

## 1. The download

Task01 BrainTumour holds 484 labelled scans as NIfTI files. Each image file stores four MRI sequences of the same head, 240 × 240 × 155 voxels of 1 mm: FLAIR, T1, T1 after a contrast injection (T1gd) and T2. Each label file marks every voxel as background (0), oedema (1), non-enhancing tumour (2) or enhancing tumour (3). The image and label share one affine, so voxel (x, y, z) in one is the same point in the other.

## 2. Regions

Doctors and the BraTS challenge don't score the four labels separately. They score three nested regions: the whole tumour (labels 1, 2 and 3, the area visible on FLAIR), the tumour core (2 and 3, what a surgeon would remove) and the enhancing tumour (3, the part that lights up after contrast). `to_regions` turns one label volume into these three masks. Because the regions overlap, the model has three outputs with their own sigmoid, not one softmax over four labels.

## 3. Conversion

`prepare.py` crops each scan to the box around its non-zero voxels, which removes most of the empty air around the head. MRI has no fixed unit like CT's Hounsfield scale, so `normalise` gives each sequence a mean of 0 and a standard deviation of 1 over the brain voxels only, and leaves the background at 0. The four sequences are stored as one float16 array and the labels as uint8. Six processes convert the 484 scans in about 25 minutes.

## 4. Splitting by patient

Each scan is one patient. `patient_split` sorts the IDs and shuffles them with seed 0 into training (339), tuning (73) and test (72) patients, saved in `cases.csv`. The test patients are not looked at until the final run of `evaluate.py`.

## 5. Training

The network is MONAI's 3D U-Net with residual units: five levels from 16 to 256 channels, four sequences in and three regions out. A whole scan doesn't fit on an 8 GB GPU, so each step trains on two random 128 × 128 × 128 crops from one patient, two out of three centred on tumour. Crops are flipped at random along all three axes and their brightness is scaled and shifted a little. The loss adds Dice to binary cross-entropy: Dice handles the tiny enhancing region, and cross-entropy keeps the gradients steady early on. AdamW starts at a learning rate of 0.001 and follows a cosine curve down over 120 epochs.

Mixed precision uses bfloat16. The first attempt used float16, which overflowed in the forward pass. The loss scaler then kept halving its scale until it reached zero, and NaN ended up in the weights. bfloat16 has the same range as float32, so it can't overflow that way, and training now stops with an error if the loss is ever not finite.

Every 5 epochs the model outlines the 73 tuning patients in full, sliding a 128³ window across each scan with a quarter overlap, and the checkpoint with the best mean Dice is kept. A checkpoint with the optimiser state is also saved after every epoch, so `--resume` can carry on after a pause or a restart.

## 6. Scoring

`evaluate.py` loads the best checkpoint once and outlines each of the 72 test patients, thresholding each region's probability at 0.5. Dice measures the overlap between the model's mask and the reference: 2 × overlap / (size of one + size of the other), 1 for a perfect match and 0 for none. A patient with no enhancing tumour in either mask has no Dice for that region and is left out of it, not counted as a perfect score. `bootstrap_ci` resamples whole test patients 1,000 times for 95% intervals on the mean.

## 7. Examples and the explorer

`pick_examples` takes the test patients with the best, median and worst whole-tumour Dice. Their FLAIR and T1gd sequences are saved as 8-bit greys with both label volumes in `examples/`, about 2 MB each. The data licence (CC BY-SA 4.0) allows sharing them with credit, so the explorer can run online, unlike the bleed project. `summarize.py` writes the results table and draws the charts.
