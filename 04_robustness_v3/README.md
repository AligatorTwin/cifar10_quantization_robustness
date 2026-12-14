# 04 Robustness study, v3

The RobustMQ protocol brought up to the paper's own definitions, run on the same seven models as v2, with the full metric layer on top.

## Files

• `Robustness_vs_Quantization_v3.ipynb` : **the run to quote.** 5000 images, all attacks, all metrics.
• `Robustness_vs_Quantization_v3.ORIGINAL.ipynb` : the same notebook before the two protocol fixes. Kept only as the "before" column. Never quote a number from it.
• `30-11-2026.md` : what was wrong with ORIGINAL, with the evidence that gave it away.
• `07-12-2026.md` : the fix log. Reports pass-1 numbers, superseded.
• `Comparison_Before_vs_Final.md` : the before/after table and the claim verdict.

## What v3 changes over v2

• Attacks. FGSM L-inf, PGD L-1, PGD L-2, PGD L-inf, plus AutoAttack L-inf.
• Budgets. 0.5/255, 1/255, 2/255, 4/255. 0.5/255 is the paper's small budget, where their WCAR differences are supposed to show.
• Corruptions. 15 official ImageNet-C types at 5 severities, 75 conditions, replacing 10 hand written ones at 3.
• Models. The same seven. Weight-only at 4 and 2 bit.
• Images. 5000 for clean, resize and all 16 attack conditions; 2000 for corruptions; 5000 for AutoAttack.
• Metrics. Every condition accumulates a 10x10 confusion matrix, which gives precision, recall, F1, macro average, top 2 and the matrix itself at no extra GPU cost.

## How to run

• Colab or Kaggle, T4 GPU, run all.
• Internet must be on. The notebook installs `imagecorruptions` and clones AutoAttack.
• AutoAttack at 5000 images is the dominant cost. The "40 to 70 minutes" in `07-12-2026.md` predates that change and is too low.

## Results, current run

5000 images, seed 42, SimpleCNN with 2,341,514 weights.

| model | clean | PGD-linf 2/255 | AA 2/255 | WCAR(linf) 1/255 | mNR | NCI % | SR |
|---|---|---|---|---|---|---|---|
| FP32 | 80.74 | 12.38 | 8.80 | 42.40 | 37.07 | 54.08 | 5.32 |
| INT8-PTQ | 80.56 | 12.92 | 8.74 | 43.38 | 36.99 | 54.09 | 5.42 |
| INT8-QAT | 81.04 | 14.26 | 9.68 | 44.46 | 38.15 | 52.93 | 5.87 |
| INT4-PTQ | 78.20 | 13.18 | 9.62 | 40.62 | 33.84 | 56.73 | 5.40 |
| INT2-PTQ | 29.88 | 6.40 | 4.90 | 14.42 | 17.67 | 40.86 | 3.00 |
| INT4-QAT | 81.28 | 12.98 | 9.06 | 42.92 | 37.96 | 53.30 | 6.04 |
| INT2-QAT | 78.08 | 16.90 | 13.22 | 44.36 | 36.12 | 53.74 | 5.61 |

Standard error is about +/-0.56 pp on clean and +/-0.38 pp on AutoAttack at these image counts. Read anything under about 1.1 pp as noise.

At the paper's small budget 0.5/255 the WCAR order is INT8-PTQ 61.14, INT8-QAT 60.98, INT4-QAT 59.94, FP32 59.82, INT2-QAT 59.20, INT4-PTQ 56.64, INT2-PTQ 20.28. The largest gap over FP32 is 1.32 pp, which is inside 1.5 standard errors.

Per class detail: clean macro F1 tracks accuracy to within 0.25 pp on the six healthy models (FP32 80.69), and top 2 runs 10.8 to 12.8 pp above top 1, so misses are near misses rather than a different prediction entirely.

## What the results say

• 8 bit ties with 32 bit in every family. Nothing is gained and nothing is lost.
• 4 bit pays about 2.5 points clean, and the plain 4 bit model is the clear loser under corruptions (mNR 33.84).
• 2 bit without QAT is not a model (29.88 clean). With QAT it recovers to 78.08.
• Bit order is monotone, 8 > 4 > 2, in both PTQ and QAT, for adversarial and natural robustness alike. That is the reverse of the paper's adversarial claim.
• AutoAttack is strictly stronger than PGD-linf on all seven models. That is the sanity check that the column is now correct.

## Against the paper

Of 10 testable assertions, 4 reproduce (AutoAttack is the strongest attack, AA > PGD > FGSM, higher bits are tougher on natural, brightness is the mildest corruption), 1 is partial (glass blur, 5th of 15), and 5 fail (quantized above FP32 adversarially, lower bits tougher adversarially, FP32 above all quantized naturally, impulse noise worst, severity curves fanning out). The full table is in `Comparison_Before_vs_Final.md`.

The paper's claim that L-inf is harsher than L-2 and L-1 is not testable here. With radius eps times 3072 the L-1 ball contains the others, so L-1 always wins.

## Side notes for me

• `WCAR(all norms)`. It collapses to the L-1 column by construction. Use `WCAR(linf)` or PGD-linf.
• `INT2-QAT` under AutoAttack. It moved from 7.70 to 13.22 between two training runs, about six standard errors, and it is the weakest model at 0.5/255 and the strongest at 2/255. That profile is consistent with gradient masking, not robustness.
• Anything from `ORIGINAL`.
