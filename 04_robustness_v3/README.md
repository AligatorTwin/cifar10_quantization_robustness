# 04 — Robustness study, v3 / v4, and the ResNet-18 extension

I started from the RobustMQ paper: it claims that lower-bit quantized models survive attacks
better than the FP32 model. I rebuilt the protocol on CIFAR-10 (accuracy, precision, recall,
F1, macro, top-2; FGSM/PGD L-inf, L-1, L-2; 15 ImageNet-C corruptions; AutoAttack breakdown),
first on the small SimpleCNN (v3, then v4 with weight+activation QAT), then on a CIFAR-adapted
ResNet-18 (the `v3_s12` run, 3 seeds). Short version: the paper's bit-order claim does not
reproduce on this setup, the one model that looks extra-robust (W4A4-QAT) is not gradient-masked,
and the 2-bit weight+activation model collapses. Everything below is how I got there.

## Files

- `v3_s12_final/` : **the ResNet-18 results bundle** - per-seed tables, 3-seed aggregate, AA
  breakdown, PRF (including macro F1), provenance and checks. Start with
  `v3_s12_final/README.md`.
- `Robustness_v3_step1_step2_fast.ipynb` : the ResNet-18 paired notebook (step 1 + step 2). One
  cell per seed (`run_seed(42/43/44)`), checkpointed (models, eval state, AA progress), flushed
  progress prints, per-seed CSV export/download.
- `finish_seed44_colab.ipynb` : helper notebook I built afterwards to rerun seed-44 evaluation /
  AutoAttack from the saved `v3_s12_seed44_models.pt` checkpoint (STEP B full, or STEP B-fast for
  just the PRF conditions).
- `Robustness_vs_Quantization_v3.ipynb` : the v3 run on SimpleCNN (5000 images, all attacks, all
  metrics, weight-only quantization, 1 seed).
- `v4-pt2.ipynb` : the v4 run on SimpleCNN (step 1 + step 2). Adds weight+activation QAT
  (W8A8/W4A4/W2A2), 3 seeds, and the AutoAttack per-component breakdown.
- `aggregate_seeds.ipynb` : aggregation notebook for the per-seed CSVs (per-seed table,
  3-seed mean/std, bit-order check, AA aggregate, gradient-masking check).
- `ResNet18_paired_report.md` : the earlier ResNet-18 results report (two "unpaired" result sets:
  step-1 run and step-2 run from separate training runs, plus what survived from the first
  interrupted paired attempt). Kept for the record; the current paired tables are in
  `v3_s12_final/`.
- `Robustness_vs_Quantization_v3.ORIGINAL.ipynb` : pre-fix v3 notebook, kept to document the
  L-1/L-2/AutoAttack protocol bugs. Its L-1, L-2 and AutoAttack columns are not comparable with
  the corrected runs.
- `Comparison_Before_vs_Final.md` : v3 before/after table, the two protocol bugs and their
  evidence, and the claim verdict.

## Work logs

- `25-11-2026.md` : v3 protocol bugs and fixes, the metrics layer
- `01-12-2026.md` : v3 pass 2 run and the claim score
- `09-12-2026.md` : comparison document and cleanup
- `15-12-2026.md` : v4 design, weight + activation QAT, 3 seeds
- `23-12-2026.md` : v4 results and the start of the ResNet 18 extension
- `28-12-2026.md` : seed 44 recovery, final bundle, cleanup, report

## What changed across v3 and v4

- v3 fixed the protocol: FGSM/PGD L-inf, L-1, L-2 plus AutoAttack L-inf; budgets
  0.5/255, 1/255, 2/255, 4/255; 15 official ImageNet-C corruptions x 5 severities;
  confusion-matrix metrics (accuracy, precision, recall, F1, macro, top-2).
- v3 quantized 4/2-bit models as weight-only (activations stayed FP32). That left one open
  explanation for the mismatch with RobustMQ, because the paper quantizes activations too.
- v4 (step 1) added weight+activation QAT models (`W8A8-QAT`, `W4A4-QAT`, `W2A2-QAT`, symmetric
  fake-quant with STE) alongside the same weight-only family, so the comparison isolates the
  effect of quantizing activations.
- v4 (step 2) ran 3 seeds (42/43/44) and broke AutoAttack into components (`apgd-ce`, `apgd-t`,
  `fab-t`, `square`) to measure run-to-run variance and check for gradient masking.
- The ResNet-18 extension (`v3_s12`) repeated the whole protocol on `QuantResNet18` instead of
  the SimpleCNN: 3 seeds, 5000 step-1 images, 2000 corruption images, 1000 AutoAttack images,
  AA models `FP32, INT8-QAT, INT4-QAT, INT2-QAT, W4A4-QAT, W2A2-QAT`.

## ResNet-18 / CIFAR-10 (`v3_s12`) — paired run, 3 seeds

3-seed mean (clean / PGD-linf 2/255 / WCAR(linf) 0.5/255 / mNR):

| model | clean | PGD-linf 2/255 | WCAR(linf) 0.5/255 | mNR |
|---|---:|---:|---:|---:|
| FP32 | 84.66 | 8.81 | 63.98 | 36.97 |
| INT8-PTQ | 84.69 | 9.36 | 64.17 | 37.15 |
| INT8-QAT | 86.20 | 12.55 | 67.97 | 39.54 |
| INT4-PTQ | 84.32 | 9.74 | 64.18 | 36.65 |
| INT2-PTQ | 32.90 | 9.91 | 25.51 | 16.75 |
| INT4-QAT | 89.13 | 7.25 | 67.29 | 39.43 |
| INT2-QAT | 88.54 | 8.67 | 68.33 | 38.02 |
| W8A8-QAT | 89.65 | 6.37 | 67.42 | 39.48 |
| W4A4-QAT | 85.85 | 28.77 | 70.01 | 36.41 |
| W2A2-QAT | 9.93 | 9.93 | 9.89 | 10.43 |

- Step 2 (AA worst component at 2/255, seeds 42+43; seed-44 AA did not finish): FP32 4.45,
  INT8-QAT 5.85, INT4-QAT 3.15, INT2-QAT 4.40, W4A4-QAT 31.40, W2A2-QAT 10.70.
- Gradient-masking check (`square - min gradient`) is positive for every model: 36.35, 39.90,
  38.25, 38.95, 53.25, 0.00.
- Bit order still does not flip: PTQ `INT4 > INT8 > INT2` adversarially / `INT8 > INT4 > INT2`
  naturally; QAT weight-only `INT2 > INT8 > INT4` adversarially / `INT8 > INT4 > INT2` naturally;
  weight+activation `W4A4 > W8A8 > W2A2` adversarially / `W8A8 > W4A4 > W2A2` naturally.
- Per-seed PRF (accuracy + macro precision/recall/F1, clean and PGD-linf 2/255) is in
  `v3_s12_final/v3_s12_prf_per_seed.csv` and the 3-seed summary in
  `v3_s12_final/v3_s12_prf_summary_3seed.csv`; full detail and caveats in
  `v3_s12_final/README.md`.

## v3 results (SimpleCNN, weight-only, 1 seed)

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

At the paper's small budget (0.5/255) the WCAR(linf) order was INT8-PTQ 61.14, INT8-QAT 60.98,
INT4-QAT 59.94, FP32 59.82, INT2-QAT 59.20, INT4-PTQ 56.64, INT2-PTQ 20.28 (largest gap over FP32
1.32 pp, inside noise). Bit order was 8 > 4 > 2 for PTQ and QAT on natural robustness and at the
mild adversarial budget.

## v4 results (SimpleCNN, weight+activation QAT, 3 seeds)

Mean over seeds 42/43/44, 5000 attack/clean images, 2000 corruption images, 1000 AutoAttack
images. (`FP32 clean` sanity-print lines in the raw log are unnormalized and should be ignored;
the table values come from the normalized evaluation path.)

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

- **Weight+activation quantization did not flip the bit order.** In the weight-only families
  the order stays 8 > 4 > 2; in the new weight+activation family it is also
  `W8A8 > W4A4 > W2A2` for both adversarial (WCAR linf 0.5/255) and natural (mNR) robustness.
  This rules out the simple explanation that v3 missed the paper's claim 1 only because
  activations were left in FP32: in this SimpleCNN/CIFAR-10 setup, quantizing activations
  (symmetric fake-quant STE) does not produce the "lower bit is more adversarially robust"
  ordering.
- **No gradient-masking signal for the healthy models.** For FP32/INT8/INT4/INT2,
  gradient-based AutoAttack components reduce accuracy to ~6-10% while Square (gradient-free)
  leaves ~45-49%. A masking effect would show the opposite.
- **W2A2-QAT collapsed to random accuracy** (~9.6% clean, ~10.8% under every AA component)
  across all 3 seeds, so its robustness numbers are not informative.
- **W4A4-QAT is an outlier at high budgets** (PGD-linf 2/255 mean 26.47, well above the other
  models) while sitting mid-pack at 0.5/255. It was not included in the AA breakdown in v4
  (SimpleCNN); the ResNet-18 run adds W4A4 to the AA breakdown and confirms the effect.
- **The original v3 observation still stands.** The weight-only v3 run remains the clean
  baseline: protocol-correct, 5000 images, full metrics. v4 adds the activation-quantization and
  stability evidence on top of it.

## Against the paper

v3: 4/10 assertions reproduced, 1 partial, 5 failed (see `Comparison_Before_vs_Final.md`).

v4 does not change that score. The headline RobustMQ claim (lower bit width => stronger
adversarial robustness) is still not reproduced on this setup, even after quantizing
activations. The remaining plausible reasons are model/dataset scale (ResNet-18 / larger data,
as in the paper) and a stronger learned activation-quantization method (e.g. LSQ/PACT/Brevitas)
rather than symmetric STE fake-quant.

The ResNet-18 extension (`v3_s12_final/`) also does not reproduce the claim, and it confirms
W4A4's high adversarial robustness is not gradient masking. The remaining gap is a learned
activation-quantization method (LSQ/PACT/Brevitas) and the paper's ImageNet scale.

## Limitations

- `W2A2-QAT` collapsed in this run; 2-bit weight+activation QAT needs a different training
  recipe before it can be compared fairly.
- The ResNet-18 seed-44 AutoAttack breakdown never finished (session ended after `FP32` and part
  of `INT8-QAT`), so the AA tables there cover seeds 42+43. The step-1 tables cover all 3 seeds.
- v4 uses symmetric STE fake-quant for W+A, not a learned-scale method (LSQ/PACT/Brevitas).
- CIFAR-10, 3 seeds. v4 uses one small CNN (2.3M params); the ResNet-18 extension covers the
  model/scale axis but is still CIFAR-10, not ImageNet.
- The v3 `WCAR(all norms)` is dominated by L-1 (L-1 ball contains L-2/L-inf at the scaled
  radius); use `WCAR(linf)` for paper comparison.
- The raw v4 log prints an unnormalized `FP32 clean (5000)` sanity value; reported metrics use
  the normalized evaluation path.
