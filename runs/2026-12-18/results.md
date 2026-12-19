# Test results: 2026-12-18

72 unseen (test) patients, scored once with the checkpoint from epoch 120, the epoch with the highest mean Dice on the tuning patients. Intervals come from resampling whole test patients 1,000 times. A patient with no tumour of a region in both the reference and the prediction is left out of that region's scores.

| Region | Patients scored | Mean Dice [95% interval] | Median | Patients at 0.8 or above |
|---|---|---|---|---|
| Whole tumour | 72 | 0.887 [0.872, 0.902] | 0.906 | 62 of 72 |
| Tumour core | 72 | 0.783 [0.736, 0.823] | 0.844 | 42 of 72 |
| Enhancing tumour | 71 | 0.731 [0.665, 0.791] | 0.839 | 45 of 71 |

Enhancing tumour: 10 patients scored below 0.5, and 9 of them had less than 1 ml of it in the reference (2 had none). On the 60 patients with at least 1 ml, mean Dice is 0.824 [0.786, 0.854].
