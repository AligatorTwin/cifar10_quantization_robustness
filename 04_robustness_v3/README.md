# 04 Robustness study, v3 / v4

RobustMQ-style robustness evaluation on the same CIFAR-10 SimpleCNN family, with the protocol corrected to the paper's definitions. v3 is the corrected weight-only run; v4 extends it with weight+activation quantization and stability checks.

## Files

- `Robustness_vs_Quantization_v3.ipynb` : v3 run. 5000 images, all attacks, all metrics, weight-only quantization (1 seed).
- `v4-pt2.ipynb` : v4 run (step 1 + step 2). Adds weight+activation QAT (W8A8/W4A4/W2A2), 3 seeds, and an AutoAttack per-component breakdown.
- `Robustness_v3_step1_step2_fast.ipynb` : current paired step-1 + step-2 notebook (ResNet-18 / CIFAR-10). One cell per seed (`run_seed(42/43/44)`), checkpointed (models, eval state, AA progress), flushed progress prints and per-seed CSV export/download.
- `ResNet18_paired_report.md` : ResNet-18 results report — step-1 table, step-2 AutoAttack breakdown, gradient-masking check and findings.
- `Robustness_vs_Quantization_v3.ORIGINAL.ipynb` : pre-fix v3 notebook, retained to document the L-1/L-2/AutoAttack protocol bugs. Its L-1, L-2 and AutoAttack columns are not comparable with the corrected runs.
- `30-11-2026.md` : what was wrong in ORIGINAL, and the evidence.
- `07-12-2026.md` : v3 fix log (pass-1 numbers, superseded by the final v3 run).
- `Comparison_Before_vs_Final.md` : v3 before/after table and claim verdict.

## What changed across v3 and v4

- v3 fixed the protocol: FGSM/PGD L-inf, L-1, L-2 plus AutoAttack L-inf; budgets 0.5/255, 1/255, 2/255, 4/255; 15 official ImageNet-C corruptions x 5 severities; confusion-matrix metrics (accuracy, precision, recall, F1, macro, top-2).
- v3 quantized 4/2-bit models as weight-only (activations stayed FP32). That left one open explanation for the mismatch with RobustMQ, because the paper quantizes activations too.
- v4 (step 1) added weight+activation QAT models (`W8A8-QAT`, `W4A4-QAT`, `W2A2-QAT`, symmetric fake-quant with STE) alongside the same weight-only family, so the comparison isolates the effect of quantizing activations.
- v4 (step 2) ran 3 seeds (42/43/44) and broke AutoAttack into components (`apgd-ce`, `apgd-t`, `fab-t`, `square`) to measure run-to-run variance and check for gradient masking.

## ResNet-18 / CIFAR-10 extension (step 1 + step 2)

The same protocol was rerun on `QuantResNet18` (CIFAR-32×32) instead of the SimpleCNN: 3 seeds, 5000 step-1 images, 2000 corruption images, 1000 AutoAttack images, AA models `FP32, INT8-QAT, INT4-QAT, INT2-QAT, W4A4-QAT, W2A2-QAT`. Full tables and paired/unpaired consistency in `ResNet18_paired_report.md`.

- Step 1 (3-seed mean, clean / PGD-linf 2/255 / WCAR(linf) 0.5/255 / mNR): FP32 84.78 / 8.92 / 64.12 / 37.68; INT8-QAT 86.35 / 12.43 / 68.47 / 39.56; INT4-QAT 89.27 / 7.10 / 67.84 / 39.42; INT2-QAT 88.60 / 7.87 / 68.51 / 37.92; W8A8-QAT 89.77 / 6.39 / 68.05 / 39.25; W4A4-QAT 86.25 / 29.70 / 70.97 / 36.77; W2A2-QAT collapsed (~10%).
- Step 2 (3-seed AA worst component at 2/255): FP32 5.30, INT8-QAT 6.87, INT4-QAT 3.13, INT2-QAT 3.77, W4A4-QAT 33.87, W2A2-QAT 10.47 (collapsed). No gradient masking on the healthy models (`square − min_gradient` between +35 and +53 pp).
- The bit order still does not flip: PTQ `8 > 4 > 2`; W+A `W4A4 > W8A8 > W2A2` (W2A2 collapsed); natural `8 > 4 > 2`.

## v3 results (weight-only, 1 seed)

5000 images, seed 42, SimpleCNN (2,341,514 weights).

| model | clean | PGD-linf 2/255 | AA 2/255 | WCAR(linf) 1/255 | mNR | NCI % | SR |
|---|---|---|---|---|---|---|---|
| FP32 | 80.74 | 12.38 | 8.80 | 42.40 | 37.07 | 54.08 | 5.32 |
| INT8-PTQ | 80.56 | 12.92 | 8.74 | 43.38 | 36.99 | 54.09 | 5.42 |
| INT8-QAT | 81.04 | 14.26 | 9.68 | 44.46 | 38.15 | 52.93 | 5.87 |
| INT4-PTQ | 78.20 | 13.18 | 9.62 | 40.62 | 33.84 | 56.73 | 5.40 |
| INT2-PTQ | 29.88 | 6.40 | 4.90 | 14.42 | 17.67 | 40.86 | 3.00 |
| INT4-QAT | 81.28 | 12.98 | 9.06 | 42.92 | 37.96 | 53.30 | 6.04 |
| INT2-QAT | 78.08 | 16.90 | 13.22 | 44.36 | 36.12 | 53.74 | 5.61 |

At the paper's small budget (0.5/255) the WCAR(linf) order was INT8-PTQ 61.14, INT8-QAT 60.98, INT4-QAT 59.94, FP32 59.82, INT2-QAT 59.20, INT4-PTQ 56.64, INT2-PTQ 20.28 (largest gap over FP32 1.32 pp, inside noise). Bit order was 8 > 4 > 2 for PTQ and QAT on natural robustness and at the mild adversarial budget.

## v4 results (weight+activation QAT, 3 seeds)

Mean over seeds 42/43/44, 5000 attack/clean images, 2000 corruption images, 1000 AutoAttack images. (`FP32 clean` sanity-print lines in the raw log are unnormalized and should be ignored; the table values come from the normalized evaluation path.)

| model | clean | PGD-linf 2/255 | WCAR(linf) 0.5/255 | mNR | clean std |
|---|---:|---:|---:|---:|---:|
| FP32 | 77.73 | 13.10 | 60.03 | 34.91 | 1.90 |
| INT8-PTQ | 77.76 | 13.49 | 60.37 | 35.10 | 1.68 |
| INT8-QAT | 82.85 | 13.67 | 65.44 | 37.98 | 0.56 |
| INT4-PTQ | 75.35 | 13.17 | 57.71 | 33.11 | 2.54 |
| INT2-PTQ | 39.25 | 6.97 | 27.98 | 20.30 | 6.30 |
| INT4-QAT | 82.57 | 10.76 | 63.91 | 37.06 | 0.38 |
| INT2-QAT | 78.80 | 13.59 | 60.59 | 35.29 | 1.91 |
| W8A8-QAT | 83.63 | 9.90 | 64.23 | 37.35 | 0.26 |
| W4A4-QAT | 77.03 | 26.47 | 59.91 | 35.15 | 1.25 |
| W2A2-QAT | 9.59 | 9.70 | 9.39 | 10.20 | 0.20 |

AutoAttack per-component (mean over 3 seeds, L-inf 2/255, 1000 images):

| model | apgd-ce | apgd-t | fab-t | square | min gradient - square |
|---|---:|---:|---:|---:|---:|
| FP32 | 9.50 | 9.07 | 10.07 | 45.17 | grad much stronger |
| INT8-QAT | 8.20 | 7.90 | 9.10 | 49.43 | grad much stronger |
| INT4-QAT | 6.27 | 6.07 | 7.00 | 47.00 | grad much stronger |
| INT2-QAT | 9.67 | 9.57 | 10.50 | 44.93 | grad much stronger |
| W2A2-QAT | 10.80 | 10.80 | 10.80 | 10.80 | collapsed (all ~random) |

## What the v4 results show

- **Weight+activation quantization did not flip the bit order.** In the weight-only families the order stays 8 > 4 > 2; in the new weight+activation family it is also `W8A8 > W4A4 > W2A2` for both adversarial (WCAR linf 0.5/255) and natural (mNR) robustness. This rules out the simple explanation that v3 missed the paper's claim 1 only because activations were left in FP32: in this SimpleCNN/CIFAR-10 setup, quantizing activations (symmetric fake-quant STE) does not produce the "lower bit is more adversarially robust" ordering.
- **No gradient-masking signal for the healthy models.** For FP32/INT8/INT4/INT2, gradient-based AutoAttack components reduce accuracy to ~6-10% while Square (gradient-free) leaves ~45-49%. A masking effect would show the opposite.
- **W2A2-QAT collapsed to random accuracy** (~9.6% clean, ~10.8% under every AA component) across all 3 seeds, so its robustness numbers are not informative.
- **W4A4-QAT is an outlier at high budgets** (PGD-linf 2/255 mean 26.47, well above the other models) while sitting mid-pack at 0.5/255. It was not included in the AA breakdown, so this point is not confirmed.
- **The original v3 observation still stands.** The weight-only v3 run remains the clean baseline: protocol-correct, 5000 images, full metrics. v4 adds the activation-quantization and stability evidence on top of it.

## Against the paper

v3: 4/10 assertions reproduced, 1 partial, 5 failed (see `Comparison_Before_vs_Final.md`).

v4 does not change that score. The headline RobustMQ claim (lower bit width => stronger adversarial robustness) is still not reproduced on this setup, even after quantizing activations. The remaining plausible reasons are model/dataset scale (ResNet-18 / larger data, as in the paper) and a stronger learned activation-quantization method (e.g. LSQ/PACT/Brevitas) rather than symmetric STE fake-quant.

The ResNet-18 extension (`ResNet18_paired_report.md`) also does not reproduce the claim, and it confirms W4A4's high adversarial robustness is not gradient masking. The remaining gap is a learned activation-quantization method (LSQ/PACT/Brevitas) and the paper's ImageNet scale.

## Limitations

- `W2A2-QAT` collapsed in this run; 2-bit weight+activation QAT needs a different training recipe before it can be compared fairly.
- `W4A4-QAT` high-budget robustness is not covered by the AA per-component breakdown in v4 (SimpleCNN); the ResNet-18 run adds W4A4 to the AA breakdown and confirms the effect.
- v4 uses symmetric STE fake-quant for W+A, not a learned-scale method (LSQ/PACT/Brevitas).
- CIFAR-10, 3 seeds. v4 uses one small CNN (2.3M params); the ResNet-18 extension covers the model/scale axis but is still CIFAR-10, not ImageNet.
- The v3 `WCAR(all norms)` is dominated by L-1 (L-1 ball contains L-2/L-inf at the scaled radius); use `WCAR(linf)` for paper comparison.
- The raw v4 log prints an unnormalized `FP32 clean (5000)` sanity value; reported metrics use the normalized evaluation path.