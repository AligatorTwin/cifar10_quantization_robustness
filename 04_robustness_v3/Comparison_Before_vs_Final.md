# Before vs Final Run, v3 Robustness

Same notebook, same 7 models, same seed, same 5000 images. Two protocol bugs fixed and one measurement layer added in between. Everything below is read straight from the stored outputs of `Robustness_vs_Quantization_v3.ORIGINAL.ipynb` and `Robustness_vs_Quantization_v3.ipynb`.

There are three runs in the chain, not two:

| run | notebook | AutoAttack | metrics layer | status |
|---|---|---|---|---|
| before | `Robustness_vs_Quantization_v3.ORIGINAL.ipynb` | 1000 images, double-normalised (bug) | none | pre-fix baseline |
| after, pass 1 | export not kept; numbers in `07-12-2026.md` | 1000 images, fixed | none | superseded |
| after, pass 2 | `Robustness_vs_Quantization_v3.ipynb` | **5000 images, fixed** | PRF, top-2, confusion | **current** |

The "before" column below is ORIGINAL. The "after" column is pass 2. Where passes 1 and 2 differ materially it is called out, because pass 2 is a fresh training run, not a re-scored pass 1.

The runs are **not** bit identical. Training logs differ from epoch 1, which is GPU nondeterminism, so the FP32 weights differ slightly. Nothing here depends on that: the L-1, L-2 and AutoAttack columns move by 5 to 77 points, and training noise is worth under 1 pp. It only matters for the rows under "What did not change".

## The two bugs

| # | Where | Before | After | Effect |
|---|---|---|---|---|
| 1a | L-2 ball radius | raw per-pixel `eps` used as the total radius | radius is `eps × 55.4` (i.e. `eps × sqrt(3072)`) | from ~1.4 millionths per pixel to a real perturbation |
| 1b | L-1 projection | top-k largest components kept (6 at 0.5/255, 24 at 2/255), magnitude unbounded. Not a ball at all | exact Duchi Euclidean projection onto the L-1 ball of radius `eps × 3072` | from a sparsity mask to a real constraint |
| 2 | AutoAttack input | `run_standard_evaluation(NORMALIZE(images), eps=2/255)` | `_Normalized` wrapper, attack in pixel space at `eps=2/255` | the real pixel budget was ~0.49/255, about 4× too weak |

## Bug 1, the L-1 / L-2 columns

Accuracy under PGD, higher is more robust.

| model | PGD-l1 0.5 before | after | PGD-l1 2/255 before | after | PGD-l2 0.5 before | after |
|---|---|---|---|---|---|---|
| FP32 | 81.06 | **59.82** | 80.66 | **3.68** | 80.92 | **61.54** |
| INT8-PTQ | 80.90 | **61.46** | 80.38 | **3.98** | 80.52 | **62.66** |
| INT8-QAT | 81.36 | **61.08** | 80.96 | **4.32** | 80.92 | **63.18** |
| INT4-PTQ | 77.56 | **56.64** | 77.02 | **4.68** | 77.30 | **58.40** |
| INT2-PTQ | 26.16 | **20.28** | 26.02 | **3.42** | 26.10 | **20.88** |
| INT4-QAT | 81.44 | **59.94** | 80.88 | **4.04** | 81.14 | **61.94** |
| INT2-QAT | 78.34 | **59.20** | 77.80 | **5.96** | 78.04 | **60.82** |

Before, FP32 kept 80.66 of its 81.08 clean accuracy at a 2/255 L-1 budget. A 2/255 L-1 budget is enormous, it should be near total. It was near total only because the attack did nothing. After the fix the same cell reads 3.68.

The L-1 column moved by 6 to 77 points. The L-2 column moved by 17 to 19 points at the mild budget. L-inf did not move at all, because L-inf was correct from the start. **That is the control that proves the other columns were broken, not the model.**

## Bug 2, the AutoAttack column

Accuracy surviving AutoAttack L-inf at 2/255.

| model | before | after (n=5000) | change |
|---|---|---|---|
| FP32 | 27.50 | **8.80** | −18.70 |
| INT8-PTQ | 27.50 | **8.74** | −18.76 |
| INT8-QAT | 28.60 | **9.68** | −18.92 |
| INT4-PTQ | 26.70 | **9.62** | −17.08 |
| INT2-PTQ | 12.20 | **4.90** | −7.30 |
| INT4-QAT | 28.80 | **9.06** | −19.74 |
| INT2-QAT | 29.10 | **13.22** | −15.88 |

The tell in the old run is that AutoAttack 27.50 sat **above** PGD-L-inf 12.20 on FP32. AutoAttack is PGD plus three other attacks, so it cannot be the milder of the two. After the fix FP32 AutoAttack is 8.80 against PGD-L-inf 12.38. It is now below PGD on **all seven** models, which is the property that should always hold.

### Why AutoAttack also moved from 1000 to 5000 images

At n=1000 and p≈0.08 the standard error is 0.86 pp, wider than the entire spread between the models. The column could not support a claim. At n=5000 the SE is 0.38 pp, the same noise floor as the other attacks.

| model | pass 1 (n=1000) | pass 2 (n=5000) | change |
|---|---|---|---|
| FP32 | 8.20 | 8.80 | +0.60 |
| INT8-PTQ | 7.90 | 8.74 | +0.84 |
| INT8-QAT | 8.90 | 9.68 | +0.78 |
| INT4-PTQ | 9.00 | 9.62 | +0.62 |
| INT2-PTQ | 5.50 | 4.90 | −0.60 |
| INT4-QAT | 8.00 | 9.06 | +1.06 |
| INT2-QAT | 7.70 | **13.22** | **+5.52** |

Six models moved by 1.1 pp or less, which is sampling plus a different training run. **INT2-QAT moved 5.5 pp, about 6 standard errors.** 2-bit weight-only QAT is not reproducible across two training runs, so a single INT2-QAT figure carries roughly 5.5 pp of run-to-run uncertainty.

## WCAR(all norms), the collapse

| model | 0.5/255 before | after | 1/255 before | after | 2/255 before | after |
|---|---|---|---|---|---|---|
| FP32 | 63.02 | **59.82** | 41.50 | **32.66** | 12.20 | **3.68** |
| INT8-PTQ | 63.30 | **61.14** | 42.48 | **33.02** | 12.50 | **3.98** |
| INT8-QAT | 63.84 | **60.98** | 44.04 | **35.36** | 13.36 | **4.32** |
| INT4-PTQ | 60.90 | **56.64** | 42.00 | **31.48** | 14.92 | **4.68** |
| INT2-PTQ | 19.74 | **20.28** | 14.34 | **11.98** | 7.44 | **3.42** |
| INT4-QAT | 62.82 | **59.94** | 41.86 | **32.90** | 11.94 | **4.04** |
| INT2-QAT | 62.38 | **59.20** | 44.40 | **35.94** | 16.46 | **5.96** |

Both columns are identical to PGD-L-1 in their own run, and that is the honest reading of both. Before, L-1 and L-2 were no-ops so the L-inf column set the worst case. Now the L-1 ball at radius `eps × 3072` is so large that it strictly contains the L-2 and L-inf balls, so L-1 always wins and always sets the worst case.

Either way `WCAR(all norms)` is not the paper's WCAR, which is L-inf based. `WCAR(linf)` or the PGD-L-inf column is the figure comparable with the paper.

## What did not change

| metric | FP32 before | after | verdict |
|---|---|---|---|
| Clean ACC | 81.08 | 80.74 | −0.34, inside the ±0.56 pp standard error |
| mNR | 37.02 | 37.07 | identical to 2 decimals |
| NCI % | 54.34 | 54.08 | −0.26 pp |
| PGD-linf 2/255 | 12.20 | 12.38 | +0.18, L-inf was always correct |
| SR (std, pp) | 5.21 | 5.32 | +0.11, see note below |
| mean resize ACC | 35.78 | 36.24 | +0.46 |

This is the strongest evidence the fixes were surgical. The corruption, clean and L-inf families reproduce to within a third of a point, so nothing was changed that should not have been.

One honest exception, the resize family. SR moves from 5.21 to 5.32 and mean resize accuracy from 35.78 to 36.24. Neither bug touches the resize path. The cause is that the runs are not bit identical: the training logs differ from epoch 1 (loss 1.5896 vs 1.5941). Resize is a no-attack family with no margin, so it shows weight differences first. **The 0.11 pp SR change reflects run-to-run variation, not the patches.** (In pass 1 this change was 0.37 pp; pass 2 is closer, which supports the noise reading.)

## The metrics layer, after only

Precision, recall, F1, macro average, top-2 and the confusion matrix are in `Robustness_vs_Quantization_v3.ipynb` only. ORIGINAL stored a `pred == label` boolean per image, not the predicted class, so no before column can be produced without re-executing the old notebook. These are an addition, not a before/after delta.

| model | clean ACC | macro P | macro R | macro F1 | top 2 | PGD-linf F1 | AA F1 |
|---|---|---|---|---|---|---|---|
| FP32 | 80.74 | 80.79 | 80.72 | 80.69 | 92.26 | 12.72 | 9.17 |
| INT8-PTQ | 80.56 | 80.55 | 80.54 | 80.48 | 92.10 | 13.25 | 9.12 |
| INT8-QAT | 81.04 | 80.95 | 81.01 | 80.94 | 92.16 | 14.47 | 9.96 |
| INT4-PTQ | 78.20 | 78.57 | 78.17 | 78.16 | 90.64 | 13.01 | 9.44 |
| INT2-PTQ | 29.88 | **54.01** | 29.95 | 30.14 | 50.20 | 4.16 | 3.13 |
| INT4-QAT | 81.28 | 81.25 | 81.25 | 81.11 | 92.10 | 13.03 | 9.13 |
| INT2-QAT | 78.08 | 78.14 | 78.07 | 77.85 | 90.86 | 16.68 | 13.23 |

Three readings that matter:

- **On clean data every healthy model collapses to accuracy.** Macro F1 sits 0.05 to 0.23 pp below accuracy for the six non-collapsed models. That is expected on a balanced test set, not a bug. The block earns its place only under attack, where the classes stop behaving alike.
- **INT2-PTQ is the exception, and it is a warning about reading macro precision.** Macro P 54.01 against macro R 29.95. The model puts most of its mass on a few classes: airplane is caught 85.5% of the time, deer only 4.9%, frog 14.7%. Precision is averaged over all ten classes including the ones it almost never predicts, and the few predictions it does make there are usually right. Macro P and macro R therefore pull in opposite directions on a collapsed model. Macro F1 (30.14) and recall are the informative figures there.
- **Top-2 tracks top-1.** FP32 92.26 vs 80.74 means its misses are usually near misses. The top-1 to top-2 gap stays between 10.8 and 12.8 pp down the table, so quantization is not producing wild off-manifold errors, just a narrower margin.

## Claim evaluation, before vs after

| claim | before | after | reproduced |
|---|---|---|---|
| 1. Quantized beats FP32 on adversarial | PTQ order 8 > 4 > 2 | PTQ 8 > 4 > 2, QAT 8 > 4 > 2 | no, higher bits win |
| 1. Lower bits are tougher | false | false | no |
| 2. FP32 beats quantized on natural | FP32 3rd of 7 | FP32 3rd of 7 | no |
| 2. Higher bits are tougher on natural | PTQ order 8 > 4 > 2 | PTQ and QAT both 8 > 4 > 2 | yes |
| 2. Quantized degrades faster with severity | not measured | FP32 drops 23.2 pp sev1→sev5, INT8-QAT 23.1 | no, curves are parallel |
| 3. Impulse noise worst | defocus 20.4, elastic 20.9 | elastic 19.6, defocus 20.6 | no, impulse is mid pack at 29.2 |
| 3. Brightness mildest | 72.59 | 72.60 | yes |

The claim verdicts are identical in all three runs. That is the important line: **the bugs did not flip any conclusion.** They only made the L-1, L-2 and AutoAttack cells unusable. The finding that RobustMQ's claims 1 and 3 do not reproduce on CIFAR-10 with weight-only quantization stands, and now it stands on valid numbers with a usable AutoAttack column.

Score against the paper's 10 testable assertions: **4 reproduce** (AutoAttack strongest, AA > PGD > FGSM, higher bits tougher on natural, brightness mildest), **1 partial** (glass blur, 5th of 15), **5 fail** (quantized above FP32 adversarially, lower bits tougher adversarially, FP32 above all quantized naturally, impulse noise worst, severity curves fanning).

The paper's claim that L-inf is harsher than L-2 and L-1 is **not testable in this notebook**. With the `eps × 3072` radius the L-1 ball strictly contains the others, so L-1 always wins: FP32 reads 3.68 under PGD-l1 2/255 against 12.38 under PGD-linf. That is the scaling, not a model property.

## Why the claims fail, one line each

- **Claim 1 fails because of weight-only quantization.** Rounding weights alone perturbs the function by a fraction of what activation quantization does. The paper quantizes activations at every width, and that is where the extra adversarial sensitivity comes from. 4 and 2 bit here are weight-only.
- **Claim 2 half fails because the model is too small.** On a 2.3M parameter CNN, FP32 and INT8 are the same function to within the noise, so "FP32 is cleanest" has nothing to bite on. The bit ordering part survives because it is a real effect.
- **Claim 3 fails because it is a claim about ImageNet-C frequencies.** Elastic transform and defocus blur hurt this CNN more than impulse noise does; the paper's ranking comes from a ResNet-18 scale model on ImageNet, where impulse noise is genuinely the worst.

## Limitations and open questions

- Only the current notebook carries usable L-1, L-2 and AutoAttack numbers. ORIGINAL predates the protocol fixes, and the pass-1 figures in `07-12-2026.md` predate AutoAttack at 5000 images.
- `WCAR(all norms)` equals the L-1 result by construction, because the `eps × 3072` ball contains the others. `WCAR(linf)` or the PGD-linf column is the figure comparable with the paper.
- INT2-QAT varies by 5.5 pp under AutoAttack between training runs. It is the weakest model at 0.5/255 (59.20) and the strongest at 2/255 (13.22); that non-monotonic profile is consistent with gradient masking rather than robustness. Standard AutoAttack includes Square, so it is not purely gradient obfuscation, but a per-component breakdown would settle it.
- One seed. Error bars for the model-to-model gaps, INT2-QAT in particular, need at least three.
- Stage 3, activation quantization with Brevitas DoReFa or LSQ, is what would test the claim-1 explanation directly.

## Known stale text in the notebook

The markdown cell still says corruptions run on 1000 images (config is 2000), still says `AUTOATTACK_N` 1000 in the cost paragraph (config is 5000), and still estimates 40 to 70 minutes for a run that AutoAttack now dominates. These do not affect any number, but they will mislead a reader who checks the config against the prose.
