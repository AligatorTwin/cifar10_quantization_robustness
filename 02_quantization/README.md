# 02 Quantization study

Train a small CNN on CIFAR 10, then quantize that same trained model to 8 bit and 4 bit and compare all three.

- Notebook : `Quantization_FP32_vs_INT8.ipynb`
- Metrics write up : `Metrics_Explained.docx`
- Report : `02_New_Implementation_FP32_vs_INT8.docx`

## Work logs

- `02-10-2026.md` : new notebook, real CIFAR 10, the CNN
- `07-10-2026.md` : 32 bit baseline and real 8 bit quantization
- `15-10-2026.md` : 8 bit results and the proof cell
- `20-10-2026.md` : 4 bit and the extra cells
- `28-10-2026.md` : per class metrics and the write up

## How to run

- Open in Colab, set the runtime to T4 GPU, run all.
- On CPU it trains on 12000 images instead of 50000 and the accuracy is lower.
- The first cell downloads CIFAR 10, about 170 MB.

## What the notebook does, in order

1. Pulls CIFAR 10. 50000 train photos, 10000 test photos.
2. Trains the CNN in 32 bit. 2.34 million weights.
3. Tests it on the 10000 test photos.
4. Quantizes that same trained model to 8 bit. Weights and activations. Real integer kernels.
5. Tests the 8 bit model on the same photos.
6. Quantizes to 4 bit. Weights only, codes packed two per byte.
7. Tests the 4 bit model on the same photos.
8. Compares the three. Accuracy, size, CPU time, per class accuracy, precision, recall, F1, confusion matrix, top 2 accuracy.

## Results, measured

All three models on the same 10000 test photos, same trained weights, no retraining.

| | 32 bit | 8 bit | 4 bit |
|---|---|---|---|
| test accuracy | 80.94 percent | 80.72 percent | 78.08 percent |
| difference vs 32 bit | none | minus 0.22 | minus 2.86 |
| macro F1 | 80.94 | 80.77 | 78.30 |
| top 2 accuracy | 92.33 | 92.49 | 90.94 |
| file size | 9.38 MB | 2.36 MB | 1.18 MB |
| compression | 1.00x | 3.97x | 7.95x |
| CPU per batch of 128 | 367 ms | 176 ms | 358 ms |
| weight storage | float32 | int8 | int4 packed |
| agreement with 32 bit | 100 percent | 98.14 percent | 89.41 percent |

- 8 bit: 85 photos went right to wrong, 63 went wrong to right. Net effect 22 photos.
- 4 bit: 558 went right to wrong, 272 went wrong to right. Net effect 286 photos.
- The 8 bit weights use 241 of the 256 possible levels.
- 4 bit latency is not a speed claim. PyTorch has no 4 bit kernel, so it unpacks and multiplies in float.

## What the metrics showed that accuracy hid

- At 8 bit nothing moved. Macro F1 80.77 against 80.94, inside the noise.
- At 4 bit the damage is lopsided, not uniform. Deer recall 80.9 down to 69.3, frog 86.0 down to 75.5, dog 73.4 down to 63.3. But bird goes up 68.7 to 72.1 and cat up 65.3 to 69.3.
- Cat precision collapses at 4 bit, 64.5 down to 53.1. It misses fewer cats but calls many more non cats a cat.
- The confusions change shape. At 8 bit the top errors are dog read as cat, 175 photos, and cat read as dog, 137. At 4 bit, frog and deer are read as cat, 131 and 112.
- Top 2 accuracy barely moves, so the model is unsure at 4 bit rather than lost.

## Per class F1

| class | 32 bit | 8 bit | 4 bit |
|---|---|---|---|
| cat | 64.91 | 64.56 | 60.10 |
| bird | 71.49 | 71.24 | 69.70 |
| dog | 73.07 | 72.76 | 69.71 |
| deer | 79.35 | 79.21 | 74.20 |
| airplane | 81.27 | 81.19 | 80.31 |
| horse | 83.80 | 83.89 | 82.11 |
| frog | 85.44 | 85.26 | 81.71 |
| truck | 89.11 | 88.89 | 87.71 |
| ship | 90.47 | 90.43 | 87.57 |
| automobile | 90.51 | 90.24 | 89.86 |

## Extra cells

- A proof cell. Checks weight dtype, layer names, value counts, file size, CPU only kernels and 4 bit packing.
- A bit width sweep, 8 down to 2 bits, to show where accuracy breaks.
- A weights against activations test.
- A calibration test. The same 8 bit model fed wrong calibration photos.
- A metrics cell that writes `metrics_by_class.csv` and one confusion csv per model.

## Notes

- Every model uses the same trained weights. No retraining anywhere.
- Every model sees the same test photos in the same order.
- Calibration uses training photos only, so the test set stays untouched.
- Runs are seeded and repeat.
- The numbers above come from the latest saved run. An earlier run gave 80.66 and 80.61 for the first two, so expect small changes when the model retrains.
