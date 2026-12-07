# SPAN T4 saved-export audit

Both precisions have 100 frozen RealSR pairs, 100 RGB 512×512 predictions,
500 CUDA-synchronized forward timings, complete matching receipts and no missing
measurements. Architecture/checkpoint/source/config hashes match the additive
notebook and verified M4 model identities. The original logs report all images
complete, and record zero pre-load allocator state with no other GPU processes.
This audits recorded execution evidence; no model was reconstructed or rerun.

| Precision | PSNR-Y dB | SSIM-Y | AlexNet LPIPS v0.1 | Median ms | Peak allocated bytes | Peak reserved bytes |
|---|---:|---:|---:|---:|---:|---:|
| FP32 | 27.5418278122 | 0.7736043036 | 0.3914580420 | 14.7417945 | 72,417,792 | 90,177,536 |
| FP16 | 27.5406051826 | 0.7736020382 | 0.3916670769 | 14.8103985 | 36,908,032 | 50,331,648 |

Logical registered tensor bytes: 8,946,912 (FP32), 4,473,456 (FP16), zero
registered buffer bytes. Both have 2,236,728 parameters. Original checkpoint:
18,029,841 bytes in both cases; it is not an FP16 deployment checkpoint.
Latency is the median of 100 per-image medians, batch1, two warmups/five measured
forwards with repeated fusion preserved. CUDA peaks are standalone SPAN process
allocator peaks, including input, model, activations and fusion temporaries.
OSEDiff's peaks include its RAM/diffusion/text/VAE pipeline. M4 peak GPU memory
remains unavailable; M4 uses five warmups/30 timings. No controlled cross-hardware
speedup or exact matched SPAN/OSEDiff internal precision is asserted. OSEDiff
packed/combined rows use FP16 arithmetic with INT8-packed Linear weights.

Local PSNR equals exported PSNR for every image. SSIM differs on one FP32 image
(max1.11e-16) and11 FP16 images (max2.22e-16); no larger discrepancy exists.
LPIPS used unchanged `.venv-metrics`, CPU FP32 pretrained AlexNet v0.1, eval,
spatial=False, RGB[-1,1], no crop/resize. Both weight hashes match prior M4/OSEDiff
scoring; HR identity distances are all0. Exact PyIQA LPIPS equivalence is not claimed.
The M4 PNG hashes are not identical to T4 PNG hashes; comparison diagnostics are
saved separately and are not an identity requirement or proof of a cause.

Compact evidence: `results/span_t4_final100/{fp32,fp16}/`. All per-image quality,
raw timings, receipts and input identities are retained in `per_image.jsonl`.
Configs, environments, source/license snapshots and discrepancy files remain in
Git's worktree. Consolidated CSV/JSON/Markdown includes15 explicitly labeled runs;
pilot10 and full100 are separate, N/A denotes unmeasured data. Demo agreement
measurements are not mixed with paired HR scores. Historical OSEDiff CSV is unchanged.

Private archive: `PROJECT/evidence_archive/span_t4_import_20261207_v1/`.
Original ZIPs remain unchanged in PROJECT. No private files are advertised as
public downloads. See `docs/evidence_storage.md` for local registry/resolver access.

Successful commands from PROJECT (fresh output destinations required to repeat):

```sh
.venv/bin/python -B team19/scripts/import_span_t4.py --archive-root evidence_archive/span_t4_import_20261207_v1 --fp32 span_t4_fp32_e8789b71.zip --fp16 span_t4_fp16_e7da7e7b.zip
.venv-metrics/bin/python -B team19/scripts/score_predictions.py --manifest team19/manifests/realsr_full100.json --data data/realsr_osediff --prediction fp32=evidence_archive/span_t4_import_20261207_v1/fp32/original_export/predictions --prediction fp16=evidence_archive/span_t4_import_20261207_v1/fp16/original_export/predictions --output evidence_archive/span_t4_import_20261207_v1/local_psnr_ssim
.venv-metrics/bin/python -B team19/scripts/score_predictions.py --manifest team19/manifests/realsr_full100.json --data data/realsr_osediff --prediction fp32=evidence_archive/span_t4_import_20261207_v1/fp32/original_export/predictions --prediction fp16=evidence_archive/span_t4_import_20261207_v1/fp16/original_export/predictions --output evidence_archive/span_t4_import_20261207_v1/local_lpips --lpips-only --torch-cache /Users/aishafathalla/Desktop/Fall26_classes/cv_systems/project/.venv-metrics/torch-cache
.venv/bin/python -B team19/scripts/finalize_span_t4_audit.py --archive-root evidence_archive/span_t4_import_20261207_v1
.venv/bin/python -B team19/scripts/verify_compact_evidence.py
```

Metric commands completed outside the sandbox to avoid the previously documented
OpenMP sandbox failure. No installations or model inference benchmarks occurred.
Original files were backed up before metadata updates. No report edits, staging,
commits or pushes occurred. The reviewed PDF and final README remain prerequisites
for publication.
