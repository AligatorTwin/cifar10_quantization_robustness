# ResNet-18 / CIFAR-10 quantized robustness — results report

> **Update (Dec 2026):** this report documents the earlier ResNet-18 runs: two "unpaired" result
> sets (step-1 run and step-2 run from separate training runs) plus the first interrupted paired
> attempt. The paired run (same models for step 1 and step 2) was later completed for step 1 on
> all 3 seeds and for AutoAttack on seeds 42–43 (seed 44 AA did not finish). For reporting use
> `v3_s12_final/README.md` and the CSVs in `v3_s12_final/`; this file is kept for the record.

Status as of the latest logs. All numbers are from the ResNet-18 (CIFAR-adapted `QuantResNet18`) runs with the v3/v4 protocol:

- CIFAR-10, 10 classes
- seeds 42, 43, 44
- step 1: `ROBUST_N = 5000`, `CORRUPTION_IMAGES = 2000`, FGSM + PGD L1/L2/Linf at 0.5/1/2/4 /255 (10 PGD steps), 15 ImageNet-C corruptions × 5 severities
- step 2: AutoAttack L-inf at 2/255 on 1000 images, components `apgd-ce`, `apgd-t`, `fab-t`, `square`
- models: FP32, INT8-PTQ/QAT (torch x86), INT4/INT2 weight-only PTQ/QAT (STE), W8A8 / W4A4 / W2A2 QAT (weight+activation, symmetric fake-quant + STE)

Two **complete** result sets exist (protocol-identical, but from separate training runs — "unpaired"):

- **Step 1** (3 seeds) — full per-seed + aggregate step-1 metrics.
- **Step 2** (3 seeds) — AutoAttack per-component breakdown + gradient-masking check.

A **paired** run (same trained models for step 1 and step 2) was started afterwards: seeds 42 and 43 finished their evaluation and AutoAttack breakdown, seed 44 was interrupted, and the checkpoint files were lost when the Kaggle session ended (ephemeral `/kaggle/working`). The paired AutoAttack numbers for seeds 42–43 survive in the run log and are reported in section 4. This paired run was later resumed on Kaggle from the saved model checkpoints (seeds 42 and 43 completed; seed 44 finished step 1 and only `FP32` + part of `INT8-QAT` of its AutoAttack). The final paired tables are in `v3_s12_final/`.

---

## 1. Step 1 — robustness metrics (3 seeds, unpaired run)

Mean ± std over seeds 42/43/44.

| model | clean (%) | PGD-linf 2/255 (%) | WCAR(linf) 0.5/255 (%) | mNR (%) |
|---|---:|---:|---:|---:|
| FP32 | 84.78 ± 0.48 | 8.92 ± 2.21 | 64.12 ± 1.16 | 37.68 ± 1.09 |
| INT8-PTQ | 84.75 ± 0.43 | 9.38 ± 2.37 | 64.18 ± 1.34 | 37.78 ± 1.12 |
| INT8-QAT | 86.35 ± 1.32 | 12.43 ± 0.42 | 68.47 ± 1.04 | 39.56 ± 0.31 |
| INT4-PTQ | 83.85 ± 1.11 | 9.63 ± 2.26 | 63.31 ± 0.66 | 37.60 ± 0.99 |
| INT2-PTQ | 39.89 ± 8.72 | 9.53 ± 1.09 | 30.96 ± 6.47 | 18.34 ± 1.82 |
| INT4-QAT | 89.27 ± 0.28 | 7.10 ± 0.44 | 67.84 ± 0.54 | 39.42 ± 0.55 |
| INT2-QAT | 88.60 ± 0.09 | 7.87 ± 0.59 | 68.51 ± 0.84 | 37.92 ± 0.62 |
| W8A8-QAT | 89.77 ± 0.09 | 6.39 ± 0.33 | 68.05 ± 0.37 | 39.25 ± 0.49 |
| W4A4-QAT | 86.25 ± 0.84 | 29.70 ± 0.92 | 70.97 ± 0.92 | 36.77 ± 1.04 |
| W2A2-QAT | 9.99 ± 0.18 | 9.98 ± 0.17 | 9.97 ± 0.18 | 10.07 ± 0.52 |

Step-1 bit-order checks (as printed by the run):

- adversarial, WCAR(linf) 0.5/255:
  - PTQ weight-only: `INT8-PTQ > INT4-PTQ > INT2-PTQ`
  - QAT weight-only: `INT2-QAT > INT8-QAT > INT4-QAT`
  - QAT weight+activation: `W4A4-QAT > W8A8-QAT > W2A2-QAT`
- natural robustness, mNR:
  - PTQ weight-only: `INT8-PTQ > INT4-PTQ > INT2-PTQ`
  - QAT weight-only: `INT8-QAT > INT4-QAT > INT2-QAT`
  - QAT weight+activation: `W8A8-QAT > W4A4-QAT > W2A2-QAT`

---

## 2. Step 2 — AutoAttack per-component breakdown (3 seeds, unpaired run)

2/255 L-inf, 1000 images, mean ± std over seeds.

| model | apgd-ce | apgd-t | fab-t | square | AA worst component |
|---|---:|---:|---:|---:|---:|
| FP32 | 5.70 ± 1.36 | 5.30 ± 1.22 | 6.03 ± 1.48 | 40.73 ± 1.81 | 5.30 ± 1.22 |
| INT8-QAT | 7.43 ± 0.29 | 6.87 ± 0.39 | 7.43 ± 0.26 | 45.93 ± 0.90 | 6.87 ± 0.39 |
| INT4-QAT | 3.37 ± 0.69 | 3.13 ± 0.66 | 3.37 ± 0.66 | 41.80 ± 1.34 | 3.13 ± 0.66 |
| INT2-QAT | 4.17 ± 0.40 | 3.77 ± 0.25 | 4.27 ± 0.37 | 43.97 ± 0.83 | 3.77 ± 0.25 |
| W4A4-QAT | 33.87 ± 1.31 | 41.37 ± 0.58 | 76.37 ± 1.11 | 86.57 ± 0.25 | 33.87 ± 1.31 |
| W2A2-QAT | 10.47 ± 0.52 | 10.47 ± 0.52 | 10.47 ± 0.52 | 10.47 ± 0.52 | 10.47 ± 0.52 |

Gradient-masking check (`square mean − min gradient-attack mean`; negative would mean Square is stronger):

| model | min gradient attack | square | square − grad_min |
|---|---:|---:|---:|
| FP32 | 5.30 | 40.73 | 35.43 |
| INT8-QAT | 6.87 | 45.93 | 39.06 |
| INT4-QAT | 3.13 | 41.80 | 38.67 |
| INT2-QAT | 3.77 | 43.97 | 40.20 |
| W4A4-QAT | 33.87 | 86.57 | 52.70 |
| W2A2-QAT | 10.47 | 10.47 | 0.00 |

Per-seed AutoAttack (unpaired step-2 run, columns = apgd-ce / apgd-t / fab-t / square):

| seed | model | apgd-ce | apgd-t | fab-t | square |
|---|---|---:|---:|---:|---:|
| 42 | FP32 | 3.9 | 3.6 | 4.0 | 40.1 |
| 42 | INT8-QAT | 7.1 | 6.7 | 7.3 | 46.3 |
| 42 | INT4-QAT | 2.5 | 2.4 | 2.8 | 40.0 |
| 42 | INT2-QAT | 4.4 | 3.7 | 4.3 | 42.8 |
| 42 | W4A4-QAT | 32.3 | 40.6 | 77.2 | 86.9 |
| 42 | W2A2-QAT | 10.2 | 10.2 | 10.2 | 10.2 |
| 43 | FP32 | 6.0 | 5.9 | 6.6 | 38.9 |
| 43 | INT8-QAT | 7.4 | 6.5 | 7.2 | 44.7 |
| 43 | INT4-QAT | 4.2 | 4.0 | 4.3 | 42.2 |
| 43 | INT2-QAT | 4.5 | 4.1 | 4.7 | 44.7 |
| 43 | W4A4-QAT | 35.5 | 42.0 | 74.8 | 86.3 |
| 43 | W2A2-QAT | 11.2 | 11.2 | 11.2 | 11.2 |
| 44 | FP32 | 7.2 | 6.4 | 7.5 | 43.2 |
| 44 | INT8-QAT | 7.8 | 7.4 | 7.8 | 46.8 |
| 44 | INT4-QAT | 3.4 | 3.0 | 3.0 | 43.2 |
| 44 | INT2-QAT | 3.6 | 3.5 | 3.8 | 44.4 |
| 44 | W4A4-QAT | 33.8 | 41.5 | 77.1 | 86.5 |
| 44 | W2A2-QAT | 10.0 | 10.0 | 10.0 | 10.0 |

---

## 3. Paired run (interrupted) — what survived

Paired run = same trained models for step 1 and step 2, 6 AA models incl. W4A4.

Completed before the session ended:

- seed 42: trained, 5000-image evaluation done, AutoAttack breakdown done (all 6 models)
- seed 43: trained, 5000-image evaluation done, AutoAttack breakdown done (all 6 models)
- seed 44: FP32 training completed; interrupted; nothing saved

FP32 clean sanity check from the paired run: seed 42 = 84.78%, seed 43 = 84.06%, seed 44 = 83.90%.

Paired AutoAttack numbers (from log), columns = apgd-ce / apgd-t / fab-t / square:

| seed | model | apgd-ce | apgd-t | fab-t | square | worst component |
|---|---|---:|---:|---:|---:|---:|
| 42 | FP32 | 5.90 | 5.40 | 5.60 | 41.50 | 5.40 |
| 42 | INT8-QAT | 7.30 | 7.10 | 7.80 | 49.30 | 7.10 |
| 42 | INT4-QAT | 2.60 | 2.50 | 2.80 | 43.00 | 2.50 |
| 42 | INT2-QAT | 4.70 | 3.90 | 4.30 | 45.70 | 3.90 |
| 42 | W4A4-QAT | 36.80 | 45.00 | 78.30 | 85.10 | 36.80 |
| 42 | W2A2-QAT | 10.60 | 10.60 | 10.60 | 10.60 | 10.60 |
| 43 | FP32 | 4.90 | 4.60 | 5.10 | 37.30 | 4.60 |
| 43 | INT8-QAT | 7.00 | 6.50 | 6.70 | 45.00 | 6.50 |
| 43 | INT4-QAT | 4.20 | 3.80 | 4.00 | 41.90 | 3.80 |
| 43 | INT2-QAT | 4.10 | 3.60 | 4.20 | 44.80 | 3.60 |
| 43 | W4A4-QAT | 35.20 | 39.60 | 72.30 | 84.00 | 35.20 |
| 43 | W2A2-QAT | 11.20 | 11.20 | 11.20 | 11.20 | 11.20 |

Paired mean over seeds 42–43 (2 seeds):

| model | apgd-ce | apgd-t | fab-t | square |
|---|---:|---:|---:|---:|
| FP32 | 5.40 | 5.00 | 5.35 | 39.40 |
| INT8-QAT | 7.15 | 6.80 | 7.25 | 47.15 |
| INT4-QAT | 3.40 | 3.15 | 3.40 | 42.45 |
| INT2-QAT | 4.40 | 3.75 | 4.25 | 45.25 |
| W4A4-QAT | 36.00 | 42.30 | 75.30 | 84.55 |
| W2A2-QAT | 10.90 | 10.90 | 10.90 | 10.90 |

The paired step-1 metric tables for seeds 42–43 were not computed before the session ended (metric cells run after the full seed loop), so they are missing. No checkpoint files (.pt) survived: `/kaggle/working` is wiped when a Kaggle session stops.

Later the paired run was resumed on Kaggle from the saved model checkpoints: seeds 42 and 43 finished step 1 and AutoAttack (their final CSVs and PRF are in `v3_s12_final/`), and seed 44 finished step 1 (`v3_s12_seed44_step1.pt`). Seed 44's AutoAttack did not finish.

---

## 4. Consistency: paired vs unpaired AutoAttack

Comparing paired seeds 42–43 mean worst-component with the unpaired 3-seed mean:

| model | paired (42–43) AA worst | unpaired 3-seed AA worst | difference |
|---|---:|---:|---:|
| FP32 | 5.00 | 5.30 | −0.30 |
| INT8-QAT | 6.80 | 6.87 | −0.07 |
| INT4-QAT | 3.15 | 3.13 | +0.02 |
| INT2-QAT | 3.75 | 3.77 | −0.02 |
| W4A4-QAT | 36.00 | 33.87 | +2.13 |
| W2A2-QAT | 10.90 | 10.47 | +0.43 |

The paired re-run reproduces the unpaired AA numbers to ~0–2 pp per model, consistent with same-protocol retraining (seeds differ only by the training randomness).

---

## 5. Findings

1. **No gradient masking in healthy models.** For FP32 / INT8-QAT / INT4-QAT / INT2-QAT the gradient attacks (APGD-CE, APGD-T, FAB-T) reduce accuracy to below ~8%, while the gradient-free Square leaves 40–49%. Square is much weaker, i.e. the correct direction; `square − min_gradient` is large positive (35–40 pp).

2. **W4A4-QAT is genuinely more adversarially robust in this setup.** Its weakest AA component is ~34% (unpaired 3-seed mean) and ~36% in the paired run, vs ~3–6% for the other healthy models. Its gradient attacks are the strongest against it (APGD-CE/APGD-T ~34–42%), and Square ~85–87%; so the high robustness is not a masking artifact.

3. **W2A2-QAT collapsed.** Accuracy ~10% (= chance for 10 classes) on clean and every AA component; many zero-gradient points reported. Its robustness numbers are not informative.

4. **The bit-order claim (lower bit ⇒ more robust) is not reproduced.**
   - Weight-only PTQ: `INT8 > INT4 > INT2` on both adversarial (WCAR 0.5/255) and natural (mNR) robustness.
   - Weight-only QAT: non-monotonic, gaps small (`INT2 > INT8 > INT4` at WCAR 0.5/255; `INT8 > INT4 > INT2` for mNR).
   - Weight+activation QAT: `W4A4 > W8A8 > W2A2` adversarially (with W2A2 collapsed) and `W8A8 > W4A4 > W2A2` on natural robustness.

   So even with activation quantization (symmetric fake-quant + STE), the claimed "lower bit is more robust" ordering does not appear; the only real effect is W4A4's adversarial outlier, and W2A2 fails to train.

5. **Natural robustness order stays `8 > 4 > 2`** for both weight-only PTQ and weight+activation QAT (W2A2 excluded because collapsed).

---

## 6. Limitations / open items

- The paired run is now complete for step 1 (3 seeds) and for AutoAttack on seeds 42–43; seed 44's AutoAttack did not finish. Use `v3_s12_final/` for reporting. Sections 1–2 above are the earlier unpaired runs (protocol-valid but from separate training runs).
- ResNet-18 (CIFAR-32×32), 3 seeds; not the paper's ImageNet/large-model setting.
- Weight+activation QAT uses symmetric STE fake-quant (no learned scales like LSQ/PACT); W2A2 collapse suggests the 2-bit recipe is the limiting factor.
- Earlier SimpleCNN results (v3/v4) are documented separately in `04_robustness_v3/README.md` and `Comparison_Before_vs_Final.md`; the verdicts there are the same (claim 1 not reproduced; 4/10 assertions reproduce, 1 partial, 5 fail).

---

## 7. What is left / how to rerun

The paired step-1 and AutoAttack tables are done for seeds 42–43, and step 1 is done for seed 44 (`v3_s12_final/`). The only open item is seed 44's AutoAttack breakdown (FP32 done, INT8-QAT partial). From the saved `v3_s12_seed44_models.pt` checkpoint, `04_robustness_v3/finish_seed44_colab.ipynb` reruns it on a GPU (it loads the checkpoint without retraining; `run_aa_components` resumes from `v3_s12_aa_progress_seed44.csv`).

To redo a seed from scratch use `04_robustness_v3/Robustness_v3_step1_step2_fast.ipynb`: three cells (`run_seed(42)`, `run_seed(43)`, `run_seed(44)`), each runs the full paired pipeline and exports:
- `v3_s12_per_seed_seed{seed}.csv`
- `v3_s12_autoattack_components_seed{seed}.csv`
- combined `v3_s12_per_seed.csv` / `v3_s12_autoattack_components.csv`

On Kaggle download the CSVs after each seed (Output panel / data-URI links in cell output); on Colab the cell auto-downloads them via `google.colab.files`. Per seed ≈ 5.8–6h: train ~0.3h + eval ~2.8h + AA ~2.6h. Keep one seed per session or save checkpoint files to a dataset before the session ends, since `/kaggle/working` is wiped when the session stops.
