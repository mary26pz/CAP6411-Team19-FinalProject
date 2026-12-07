# Audited quality and efficiency

Shared PSNR-Y/SSIM-Y from saved uint8 RGB PNGs; pinned definitions in docs/evaluation_protocol.md. LPIPS CPU AlexNet-v0.1 / RGB[-1,1], no crop/resize; same existing weights. Arithmetic mean of per-image quality; latency median of image medians.

N/A means unavailable. Historical demo/baseline-agreement scores are excluded.

| Run | Pairs | Hardware | Precision | PSNR-Y dB | SSIM-Y | LPIPS | Median ms |
|---|---:|---|---|---:|---:|---:|---:|
| full100/osediff_original | 100 | Tesla T4 | FP16 | 25.152093 | 0.734128 | 0.292003 | 400.182791 |
| full100/osediff_packed_int8 | 100 | Tesla T4 | FP16 | 25.158935 | 0.735058 | 0.291943 | 426.188570 |
| full100/osediff_pruned5 | 100 | Tesla T4 | FP16 | 24.883339 | 0.726645 | 0.288898 | 399.633707 |
| full100/osediff_pruned10 | 100 | Tesla T4 | FP16 | 24.503027 | 0.717628 | 0.288616 | 406.202319 |
| full100/osediff_pruned20 | 100 | Tesla T4 | FP16 | 24.252318 | 0.698285 | 0.308738 | 395.075254 |
| full100/osediff_combined5 | 100 | Tesla T4 | FP16 | 24.886605 | 0.727406 | 0.288668 | 424.048745 |
| full100/osediff_combined10 | 100 | Tesla T4 | FP16 | 24.507327 | 0.718452 | 0.288468 | 423.671139 |
| full100/osediff_combined20 | 100 | Tesla T4 | FP16 | 24.262784 | 0.699273 | 0.308623 | 417.410511 |
| pilot10/osediff_combined5 | 10 | Tesla T4 | FP16 | 24.571347 | 0.811121 | 0.189129 | 397.445553 |
| pilot10/osediff_combined10 | 10 | Tesla T4 | FP16 | 24.271046 | 0.803830 | 0.189783 | 394.957331 |
| pilot10/osediff_combined20 | 10 | Tesla T4 | FP16 | 23.794032 | 0.786191 | 0.204158 | 390.624246 |
| full100/bicubic_m4 | 100 | Apple M4 | RGB uint8 PIL | 27.112750 | 0.755504 | 0.456380 | N/A |
| full100/span_m4 | 100 | Apple M4 | FP32 | 27.541828 | 0.773604 | 0.391458 | 10.168625 |
| full100/span_t4_fp32 | 100 | Tesla T4 | FP32 | 27.541828 | 0.773604 | 0.391458 | 14.741795 |
| full100/span_t4_fp16 | 100 | Tesla T4 | FP16 | 27.540605 | 0.773602 | 0.391667 | 14.810399 |

- M4 and T4 are different hardware and repeat protocols; no controlled cross-hardware speedup.
- T4 SPAN FP32 versus OSEDiff FP16 is not precision matched.
- T4 SPAN FP16 and OSEDiff FP16 labels do not establish identical internal arithmetic or timing/pipeline scopes.
- SPAN CUDA peaks are standalone; OSEDiff peaks include RAM/diffusion/text/VAE pipeline. Do not compare them as identical measurement scopes.
- Pilot10 is distinct from full100; baseline-agreement demo metrics are excluded.

See CSV/JSON for raw bytes, warmups/repeats, measurement scopes and evidence paths. PNGs and original exports remain in private local archives, not public download links.
