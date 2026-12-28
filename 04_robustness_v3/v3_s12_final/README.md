# v3_s12 — ResNet-18 / CIFAR-10 quantized robustness, final tables (seeds 42, 43, 44)

This is the results bundle of the `v3_s12` run (CIFAR-10, `QuantResNet18`, 10 models, 3 seeds).
It holds the outputs of the five analysis cells of `Robustness_v3_step1_step2_fast.ipynb`
(per-seed table → aggregate → bit-order check → AutoAttack breakdown → per-seed PRF with macro F1).

## How I got here (and what went wrong)

I ran `Robustness_v3_step1_step2_fast.ipynb` on Kaggle with a GPU, one seed per cell
(`run_seed(42)`, `run_seed(43)`, `run_seed(44)`). Each seed trains the FP32 ResNet-18, builds
INT8-PTQ/QAT (torch x86), INT4/INT2 weight-only PTQ/QAT (STE), and W8A8/W4A4/W2A2 weight+activation
QAT; then evaluates 5000 test images (clean, 4 resizes, FGSM + PGD L1/L2/Linf at 4 radii,
15 ImageNet-C corruptions x 5 severities on 2000 images) and runs the 4-component AutoAttack
breakdown on 1000 images for `FP32, INT8-QAT, INT4-QAT, INT2-QAT, W4A4-QAT, W2A2-QAT`.

- Seeds 42 and 43 finished in their sessions and I kept their CSVs and logs.
- I hit the 12-hour Kaggle limit during seed 44. When the session died `/kaggle/working` was
  wiped, so I only had `v3_s12_seed44_models.pt` that I had already downloaded. No results file,
  no CSV.
- I tried to recompute seed 44 from the model checkpoint. I set up CPU torch, loaded the 10 models
  (the checkpoint was pickled by torch 2.9 and my torch 2.8 could not rebuild the quantized
  `ConvReLU2d` nodes, so I wrote a small repair that rebuilds them from the stored attributes),
  and evaluated the clean pass. That matched the later official numbers, so I continued with
  PGD-linf 2/255 for the PRF table, but at ~10-12 min per model on CPU I stopped after 3 models.
  That was not needed in the end: I later resumed seed 44 on Kaggle with the same models
  checkpoint (no retraining - `run_one_seed` loads it), the 5000-image evaluation completed and
  I downloaded **`v3_s12_seed44_step1.pt`**. That file has `adv_correct`, `corrupt_correct`,
  `fooled`, `conf_adv` (10x10 confusion matrices), `conf_corrupt` and `top2_hits` - enough to
  rebuild seed 44's per-seed metrics and PRF exactly. My local clean + 3-model PGD numbers were
  discarded in favour of the official step-1 file.
- Seed 44's AutoAttack breakdown did not finish: I had downloaded the progress file after `FP32`
  (complete) and part of `INT8-QAT` (2 of 4 components), but the notebook tab lost its session
  connection and the run never came back. So cell 16 is 2 seeds (42+43) plus the FP32 row of
  seed 44; that is the only missing piece.
- I also had two seed-42 runs. The CSV I downloaded first was the earlier one (FP32 clean 84.38,
  AA 5.8/5.3/5.4/40.5). The console output I had pasted (FP32 clean 85.26, AA 4.7/4.2/4.5/40.7)
  was a later rerun, and it is the one whose confusion matrices I used for the PRF table. I
  switched everything to that later run and kept the older CSVs in `archive_seed42_earlier_run/`.
  Three columns the printed seed-42 table truncated (`PGD-l1 4/255`, `PGD-l2 0.5/255`,
  `PGD-l2 1/255`) I recomputed from the `conf_adv` diagonals in the same log.
- Seeds 42 and 43 have no `.pt` results file - their PRF tables come from the `conf_adv` matrices
  in the pasted logs. Every matrix was checked: each row sums to the class support
  (488, 505, 512, 497, 507, 488, 491, 495, 504, 513) and the diagonal equals the printed accuracy.

## What is in this folder

| file | what it is |
|---|---|
| `v3_s12_per_seed.csv` | cell 12: 30 rows (3 seeds x 10 models) x 23 columns (`clean`, `FGSM` x4, `PGD-l1` x4, `PGD-l2` x4, `PGD-linf` x4, `WCAR(linf) 0.5/255`, `WCAR(linf) 2/255`, `mNR`, `NCI %`) |
| `v3_s12_per_seed_seed42.csv`, `_seed43.csv`, `_seed44.csv` | the three per-seed tables (same 23 columns) |
| `v3_s12_aggregate_mean_std.csv` | cell 13: mean and std (ddof=0, 2 decimals) over the 3 seeds for every metric column |
| `v3_s12_compact.csv` | cell 13 compact view: clean / PGD-linf 2/255 / WCAR(linf) 0.5/255 / mNR |
| `v3_s12_autoattack_components_seed42.csv`, `_seed43.csv` | cell 16: 6 models x `apgd-ce`, `apgd-t`, `fab-t`, `square`, `AA_worst_component` |
| `v3_s12_autoattack_components.csv` | the two AA tables stacked (12 rows) |
| `v3_s12_autoattack_components_agg.csv` | AA mean/std over seeds 42+43 |
| `v3_s12_gradient_masking_check.csv` | `square mean - min(gradient attack mean)` per model |
| `v3_s12_aa_progress_seed44.csv` | what seed 44's AA stage had written before the session died (FP32 complete, INT8-QAT partial) |
| `v3_s12_prf_per_seed.csv` | cell 17: 60 rows (3 seeds x 10 models x `clean` / `PGD-linf 2/255`), `ACC %`, `macro P %`, `macro R %`, `macro F1 %`, `top2 %` (top2 only for clean) |
| `v3_s12_prf_summary_3seed.csv` | mean and sd over the 3 seeds of ACC / P / R / F1 (and top2 for clean), 20 rows |
| `archive_seed42_earlier_run/` | the earlier seed-42 rerun CSVs, kept for the record, not used in any table |

## Metrics

### Cell 13 — 3-seed mean ± std

| model | clean | PGD-linf 2/255 | WCAR(linf) 0.5/255 | mNR |
|---|---:|---:|---:|---:|
| FP32 | 84.66 ± 0.45 | 8.81 ± 0.63 | 63.98 ± 0.97 | 36.97 ± 0.37 |
| INT8-PTQ | 84.69 ± 0.45 | 9.36 ± 0.65 | 64.17 ± 0.88 | 37.15 ± 0.42 |
| INT8-QAT | 86.20 ± 0.89 | 12.55 ± 0.95 | 67.97 ± 2.10 | 39.54 ± 0.92 |
| INT4-PTQ | 84.32 ± 0.50 | 9.74 ± 0.66 | 64.18 ± 0.45 | 36.65 ± 0.31 |
| INT2-PTQ | 32.90 ± 1.30 | 9.91 ± 3.25 | 25.51 ± 1.82 | 16.75 ± 1.03 |
| INT4-QAT | 89.13 ± 0.16 | 7.25 ± 0.09 | 67.29 ± 0.22 | 39.43 ± 1.01 |
| INT2-QAT | 88.54 ± 0.49 | 8.67 ± 0.73 | 68.33 ± 0.20 | 38.02 ± 0.68 |
| W8A8-QAT | 89.65 ± 0.08 | 6.37 ± 0.48 | 67.42 ± 0.51 | 39.48 ± 0.56 |
| W4A4-QAT | 85.85 ± 1.23 | 28.77 ± 0.92 | 70.01 ± 1.71 | 36.41 ± 2.12 |
| W2A2-QAT | 9.93 ± 0.12 | 9.93 ± 0.11 | 9.89 ± 0.10 | 10.43 ± 0.54 |

(The full 23-column aggregate is `v3_s12_aggregate_mean_std.csv`; the 30-row per-seed table is
`v3_s12_per_seed.csv`.)

### Cell 14 — bit-order check (3 seeds)

- WCAR(linf) 0.5/255: PTQ weight-only `INT4-PTQ > INT8-PTQ > INT2-PTQ`; QAT weight-only
  `INT2-QAT > INT8-QAT > INT4-QAT`; weight+activation `W4A4-QAT > W8A8-QAT > W2A2-QAT`
- mNR: PTQ weight-only `INT8-PTQ > INT4-PTQ > INT2-PTQ`; QAT weight-only
  `INT8-QAT > INT4-QAT > INT2-QAT`; weight+activation `W8A8-QAT > W4A4-QAT > W2A2-QAT`

So the "lower bit is more robust" ordering does not show up: PTQ is monotone on natural
robustness but flips on 0.5/255 (INT4 > INT8 once seed 42 is the 85.26 run); QAT weight-only is
non-monotone in both; W4A4 is the only model with a large adversarial gap, and W2A2 collapsed.

### Cell 16 — AutoAttack per-component, 2/255 L-inf, 1000 images (seeds 42 + 43)

| model | apgd-ce | apgd-t | fab-t | square | AA worst | square − min grad |
|---|---:|---:|---:|---:|---:|---:|
| FP32 | 5.00 ± 0.30 | 4.45 ± 0.25 | 4.80 ± 0.30 | 40.80 ± 0.10 | 4.45 ± 0.25 | 36.35 |
| INT8-QAT | 6.25 ± 0.85 | 5.85 ± 1.15 | 6.30 ± 1.30 | 45.75 ± 0.85 | 5.85 ± 1.15 | 39.90 |
| INT4-QAT | 3.55 ± 0.45 | 3.15 ± 0.35 | 3.40 ± 0.40 | 41.40 ± 0.80 | 3.15 ± 0.35 | 38.25 |
| INT2-QAT | 5.00 ± 0.70 | 4.40 ± 0.60 | 4.80 ± 0.70 | 43.35 ± 0.15 | 4.40 ± 0.60 | 38.95 |
| W4A4-QAT | 31.40 ± 0.00 | 39.15 ± 0.15 | 73.45 ± 0.95 | 84.65 ± 0.85 | 31.40 ± 0.00 | 53.25 |
| W2A2-QAT | 10.70 ± 0.50 | 10.70 ± 0.50 | 10.70 ± 0.50 | 10.70 ± 0.50 | 10.70 ± 0.50 | 0.00 |

Seed 44 only got as far as `FP32`: apgd-ce 5.5, apgd-t 5.7, fab-t 6.2, square 43.0, worst 5.5.

The gradient-masking check is positive everywhere (square is much weaker than the gradient
attacks on the healthy models), and W4A4's robustness is not masking either: its strongest
attacks are the gradient ones (31-39%), square leaves 84.7%.

### Cell 17 — per-seed PRF, 3-seed mean ± std (macro P/R/F1 in %)

clean:

| model | ACC | P | R | F1 | top-2 |
|---|---:|---:|---:|---:|---:|
| FP32 | 84.66 ± 0.45 | 85.31 ± 0.43 | 84.62 ± 0.49 | 84.55 ± 0.48 | 93.90 ± 0.16 |
| INT8-PTQ | 84.69 ± 0.45 | 85.30 ± 0.42 | 84.66 ± 0.49 | 84.57 ± 0.47 | 93.81 ± 0.21 |
| INT8-QAT | 86.20 ± 0.89 | 86.84 ± 0.53 | 86.17 ± 0.89 | 86.00 ± 0.93 | 94.97 ± 0.56 |
| INT4-PTQ | 84.32 ± 0.50 | 84.91 ± 0.45 | 84.29 ± 0.51 | 84.18 ± 0.59 | 93.64 ± 0.45 |
| INT2-PTQ | 32.90 ± 1.30 | 65.02 ± 4.36 | 32.89 ± 1.41 | 26.78 ± 1.20 | 48.01 ± 1.29 |
| INT4-QAT | 89.13 ± 0.16 | 89.13 ± 0.12 | 89.11 ± 0.16 | 89.10 ± 0.14 | 96.01 ± 0.19 |
| INT2-QAT | 88.54 ± 0.49 | 88.62 ± 0.48 | 88.52 ± 0.50 | 88.53 ± 0.49 | 95.67 ± 0.47 |
| W8A8-QAT | 89.65 ± 0.08 | 89.62 ± 0.07 | 89.64 ± 0.08 | 89.60 ± 0.07 | 96.09 ± 0.09 |
| W4A4-QAT | 85.85 ± 1.23 | 86.36 ± 0.71 | 85.80 ± 1.25 | 85.84 ± 1.21 | 94.21 ± 0.65 |
| W2A2-QAT | 9.93 ± 0.12 | 2.11 ± 0.84 | 9.99 ± 0.02 | 1.85 ± 0.06 | 20.01 ± 0.24 |

PGD-linf 2/255:

| model | ACC | P | R | F1 |
|---|---:|---:|---:|---:|
| FP32 | 8.81 ± 0.63 | 8.65 ± 0.79 | 8.78 ± 0.62 | 8.40 ± 0.67 |
| INT8-PTQ | 9.36 ± 0.65 | 9.32 ± 0.94 | 9.33 ± 0.64 | 8.97 ± 0.73 |
| INT8-QAT | 12.55 ± 0.95 | 11.96 ± 1.61 | 12.50 ± 0.95 | 11.70 ± 1.45 |
| INT4-PTQ | 9.74 ± 0.66 | 9.49 ± 1.02 | 9.70 ± 0.64 | 9.19 ± 0.81 |
| INT2-PTQ | 9.91 ± 3.25 | 24.02 ± 7.20 | 9.91 ± 3.25 | 6.89 ± 2.06 |
| INT4-QAT | 7.25 ± 0.09 | 7.83 ± 0.07 | 7.20 ± 0.09 | 7.38 ± 0.05 |
| INT2-QAT | 8.67 ± 0.73 | 9.62 ± 0.78 | 8.64 ± 0.72 | 8.94 ± 0.69 |
| W8A8-QAT | 6.37 ± 0.48 | 6.99 ± 0.26 | 6.34 ± 0.48 | 6.56 ± 0.40 |
| W4A4-QAT | 28.77 ± 0.92 | 30.73 ± 0.45 | 28.68 ± 0.92 | 29.05 ± 0.96 |
| W2A2-QAT | 9.93 ± 0.11 | 5.68 ± 5.56 | 9.99 ± 0.01 | 1.87 ± 0.06 |

F1 exists only for `clean` and `PGD-linf 2/255` because it comes from the 10x10 confusion
matrices (`conf_adv`), which were only kept for those two conditions. The other tables
(12/13/14/16) are accuracy-only, as in the original notebook design.

## Provenance per seed

- **seed 42**: pasted console output of the run with FP32 clean 85.26 - per-seed row, AA
  components and PRF from its own `conf_adv` / `top2_hits`.
- **seed 43**: `v3_s12_per_seed_seed43.csv` and `v3_s12_autoattack_components_seed43.csv`
  (Kaggle exports) + PRF from the `conf_adv` matrices in the pasted log.
- **seed 44**: `v3_s12_seed44_step1.pt` (resumed Kaggle session): per-seed row, PRF and clean
  top-2 rebuilt from it. AA only `FP32` (progress CSV).

## Checks run on this folder (all pass)

- `v3_s12_per_seed.csv` == concatenation of the 3 per-seed files, identical 23-column schema
- aggregate recomputed from `v3_s12_per_seed.csv` equals the file exactly (mean, std ddof=0)
- `v3_s12_compact.csv` matches the aggregate columns
- PRF `ACC %` == the per-seed accuracy for all 60 rows (clean and PGD-linf 2/255)
- `v3_s12_prf_summary_3seed.csv` recomputes exactly from `v3_s12_prf_per_seed.csv`
- AA `AA_worst_component` == min of the 4 components; AA aggregate and gradient-masking check
  recompute exactly
- per-seed 42/43/44 PRF confusion matrices verified (row sums = class supports, diagonal =
  printed accuracy)
- copies in `Downloads/` and this folder are byte-identical

## Open items

- Seed 44 AutoAttack breakdown (5 missing models). The models checkpoint
  `v3_s12_seed44_models.pt` is in `Downloads/`; `04_robustness_v3/finish_seed44_colab.ipynb`
  can rerun it (STEP B / STEP B-fast) and `run_aa_components` resumes from
  `v3_s12_aa_progress_seed44.csv` if uploaded.
- `W2A2-QAT` collapsed to a constant-class predictor (~10% clean, F1 1.85 on clean) - its
  numbers are a failure of the naive symmetric STE quantizer, not a robustness result.
- Weight+activation QAT uses symmetric STE fake-quant (no learned scales like LSQ/PACT).

## Related files outside this folder

- `../Robustness_v3_step1_step2_fast.ipynb` - the notebook that produced the per-seed CSVs
- `../aggregate_seeds.ipynb` - CSV-driven aggregation notebook (per-seed table, aggregate,
  bit-order check, AA aggregate)
- `../finish_seed44_colab.ipynb` - Colab helper to rerun seed 44 from the checkpoint
  (STEP B full eval, STEP B-fast PRF only)
- `../v3_s12_prf_per_seed_recovered.csv` - PRF rows for seeds 42+43 only (what the helper
  notebook uploads to merge with new seed rows)
- `../README.md` - the study README (v3/v4 SimpleCNN results and the ResNet-18 summary)
- raw checkpoints are not in git (`*.pt` is ignored): `Downloads/v3_s12_seed44_models.pt`
  (363 MB) and `Downloads/v3_s12_seed44_step1.pt` (3.9 MB)
