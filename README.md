# CIFAR 10 quantization and robustness

What happens to a neural network when its numbers are rounded down to fewer bits, and how much that changes its behaviour under attacks and bad image quality.

Four stages, one folder each, plus the shared documents and the link bundle. Each stage has dated work logs, one per week: September in `01`, October in `02`, November in `03`, and late November plus December in `04`.

## Headline results

- 8 bit costs almost nothing. Accuracy 80.66 to 80.61 percent on 10000 test photos, file 9.38 MB to 2.36 MB, CPU time 352 ms to 178 ms for a batch of 128.
- 4 bit still works. About 1.18 MB, roughly 2 to 3 points of accuracy gone.
- 2 bit does not work unless the model is trained with the rounding switched on. 24 percent plain, 76 percent trained.
- Under attacks, 8 bit behaves like 32 bit and 4 bit loses a little. In v2 and v3 (SimpleCNN) the trained 2 bit model was the toughest against attacks, but its AutoAttack accuracy swings by 5 points between runs, so treat that as unresolved rather than a result.
- The RobustMQ paper's claims mostly do not carry over to CIFAR 10. Only 4 of 10 testable assertions reproduce, with 1 partial. The v4 follow-up also quantized activations (weight+activation QAT, 3 seeds, AutoAttack component breakdown) and the bit order still did not flip; details in `04_robustness_v3/README.md` and `04_robustness_v3/Comparison_Before_vs_Final.md`. A ResNet-18 extension (same protocol, 3 seeds) gives the same verdict; see `04_robustness_v3/v3_s12_final/README.md` (final tables) and `04_robustness_v3/ResNet18_paired_report.md` (earlier unpaired runs).

## Folders

- `01_first_attempt` : the first try. It failed. Kept for the record, with the defects report and the September work logs.
- `02_quantization` : the real study. A CNN, CIFAR 10, 8, 4 and 2 bit versions. Work logs for October.
- `03_robustness` : the same models under attacks, corruptions and resize, through v2. Work logs for November.
- `04_robustness_v3` : v3/v4 robustness runs. v3 corrects the protocol and metrics; v4 adds weight+activation QAT and stability checks. Also holds the ResNet-18 extension (`Robustness_v3_step1_step2_fast.ipynb`, `ResNet18_paired_report.md`) and its final results bundle `v3_s12_final/`. Work logs for late November and December. Start here.
- `docs` : the experiment flowchart and the work report (`docs/HSBI_Work_Report_Muhammad_Ubaid_Ur_Rehman_Aug-Dec_2026.docx`, also as pdf).
- `share` : repository and Colab links.

Each stage folder has its own README with that stage's results and a list of its dated work logs.

## Where to start

- The quantization story: `02_quantization/README.md`.
- The paper comparison: `04_robustness_v3/README.md`, then `04_robustness_v3/Comparison_Before_vs_Final.md`.
- The ResNet-18 numbers: `04_robustness_v3/v3_s12_final/README.md`.
- The work report: `docs/HSBI_Work_Report_Muhammad_Ubaid_Ur_Rehman_Aug-Dec_2026.docx`.
- How the project got here: `01_first_attempt/`, then `02_quantization/`, `03_robustness/`, `04_robustness_v3/` (with the dated work logs in each folder).

## How to run

- Everything runs in Google Colab or Kaggle, one notebook per stage.
- Use a GPU runtime. On CPU the training is smaller and the numbers drop.
- The first run downloads CIFAR 10, about 170 MB. Nothing to download by hand.

## What is inside

- Real 8 bit quantization, weights and activations, integer kernels on the CPU.
- Real 4 bit and 2 bit weight only quantization, codes packed two or four per byte.
- Quantization aware training for the low bit cases.
- Attacks, corruptions and resize tests, plus a transfer matrix between the models.
- A proof cell that checks the models really are quantized instead of trusting the printout.

## Limits

- CIFAR 10 and small models: SimpleCNN (2.3M) for v3/v4, ResNet-18 for the extension. Not ImageNet.
- v3 is 1 seed; v4 and the ResNet-18 extension run 3 seeds. Differences under about 1.2 points sit inside the noise.
- The low bit models store few bit weights but still compute in float, since PyTorch has no 4 bit or 2 bit CPU kernels.
- v3 quantized 4/2 bit as weights only. v4 also tested weight+activation QAT (W8A8/W4A4/W2A2, symmetric STE) and the bit order still did not flip; W2A2 collapsed, and W4A4's high adversarial robustness was confirmed by the AutoAttack breakdown in the ResNet-18 extension. The remaining gap to the paper is likely model/dataset scale or a stronger learned activation-quantization method (LSQ/PACT/Brevitas), not the weight-only setting alone.