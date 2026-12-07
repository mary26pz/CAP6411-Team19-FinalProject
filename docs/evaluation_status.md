# Evaluation status

All eight OSEDiff full100 variants, three combined pilot10 variants, M4
SPAN/bicubic full100 and T4 SPAN FP32/FP16 full100 are completed and audited.
Use `results/consolidated_quality_efficiency.csv` for exact means, hardware,
precision, reference, timing and memory definitions; no pilot/full100 pooling.

- Approved `Final_Report.pdf`: SHA256
  `4dadc0a15b8bb61901379e05834a3fafe9f477c5628e9cdf7e8f8fc958b21e0d`.
- Full100 OSEDiff: 800 predictions / 4,000 timings. T4 SPAN: 200 / 1,000.
  Combined pilot10: 30 / 150. M4 full100: 200 PNGs / 3,000 SPAN timings.
- Retained compact per-image quality/timings, configs/environments, prediction
  hashes and distinct source/license snapshots; bulky archives remain private.
- Pruned20 Canon045 exported/local PSNR difference: +3.8147e-06 dB; other
  PSNR/SSIM discrepancies are recorded in audit tables. SPAN T4 PSNR matches
  exports; maximum SSIM differences are 1.11e-16 / 2.22e-16 (FP32/FP16).
- Pilot/full overlap output variation is recorded; its precise cause is unproven.
- Earlier temporary Colab results were lost; completed persistent reruns provide
  the final evidence. Native macOS OpenMP subprocess failure remains documented
  as failed; later CPU toy checks and actual audited Colab runs are separate.

Current instructions: [reproduction](reproduction.md), [metric protocol](evaluation_protocol.md),
[evidence storage](evidence_storage.md). Superseded standing checklists, preparation
reports and recovery instructions are preserved in private local archives, not
advertised as public downloads. No additional SR inference was performed for cleanup.
