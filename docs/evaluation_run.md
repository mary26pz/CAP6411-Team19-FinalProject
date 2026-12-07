# Execution and results

Run from the project directory in a normal terminal with GPU access. The exact successful full-subset command (as recorded in environment.json) was:

```sh
cd /Users/aishafathalla/Desktop/Fall26_classes/cv_systems/project
/Users/aishafathalla/Desktop/Fall26_classes/cv_systems/project/.venv/bin/python team19/scripts/evaluate_span.py --device mps --output /Users/aishafathalla/Desktop/Fall26_classes/cv_systems/project/team19/results/realsr_pilot10
```

Python was invoked with `-B` (recorded in the actual shell invocation, not Python's sys.argv):

```sh
.venv/bin/python -B team19/scripts/evaluate_span.py --device mps --output /Users/aishafathalla/Desktop/Fall26_classes/cv_systems/project/team19/results/realsr_pilot10
```

The prior validation command added `--limit 1` and used output directory `team19/results/realsr_pilot10_validation`. Both finished successfully. To repeat without overwriting, choose a new output directory inside TEAM; existing output directories deliberately cause failure. No CPU fallback.

Metric verification and audit commands:

```sh
.venv/bin/python -B team19/scripts/validate_evaluation_metrics.py
.venv/bin/python -B team19/scripts/audit_span_evaluation.py
```

Validation/audit evidence files are also protected against overwriting. The audit reads saved PNGs, checks all hashes/identities/dimensions, independently reproduces bicubic, recomputes PSNR/SSIM against the pinned reference bodies, verifies aggregate means and all 300 positive finite timing values. It does not rerun the model. Hardware sysctl queries require execution outside this sandbox.

## Results

| Method | Mean PSNR-Y dB | Mean SSIM-Y | LPIPS |
|---|---:|---:|---|
| PIL bicubic | 25.5799705505 | 0.7844448601 | unavailable |
| SPAN | 26.1137205124 | 0.8071214301 | unavailable |

Mean differences: +0.5337499619 dB PSNR-Y and +0.0226765700 SSIM-Y on this subset. PSNR improved on 9/10 images, decreased on Nikon_003; SSIM increased on all 10. This is pilot evidence only.

SPAN: 10.2703647499 ms median of ten image medians, batch 1 FP32, MPS, 128×128 LR → 512×512 RGB. Each image uses 5 warmups + 30 synchronized measured forwards. Per-image medians and all 300 samples are in `results/realsr_pilot10/per_image.json`. Existing repeated fusion is included.

2,236,728 parameters; registered unique parameter/buffer logical footprint 8,946,912 bytes (8.532440 MiB), with 0 buffer bytes. Checkpoint file size 18,029,841 bytes (17.194596 MiB), distinct from logical tensors. Peak GPU memory unavailable.

Environment: macOS 15.6.1, Apple M4, 16 GiB unified memory; Python 3.11.18 arm64, torch 2.15.0, numpy 2.4.6, Pillow 13.0.0. All package versions, paths, UTC timestamp, source/code hashes and CLI arguments are saved in `environment.json`; no environment variables are dumped.

Architecture commit: `c77a5917759f09e66fbc7124220c5afc5ee221e5`.

Checkpoint SHA256: `28fef8c6c845a0169afed9f9f566679990ef4c03fef9885298655fb5e4036402`.

Architecture SHA256: `9ff5a8d5b570877a5cdb09e0ca31c9313b2a07177fb63d91d1c02d05c3118cd1`.

## Files

- `manifests/realsr_pilot10.json`: frozen 10 identities and 20 image hashes.
- `scripts/evaluation_metrics.py`: shared metric specialization (CC BY-NC-SA 4.0).
- `scripts/evaluate_span.py`: reusable runner, fail-fast explicit MPS and no overwrite.
- `scripts/validate_evaluation_metrics.py`, `scripts/audit_span_evaluation.py`: numeric source comparison and final evidence audit.
- `docs/evaluation_protocol.md`, `docs/evaluation_status.md`, this file: protocol, standing checklist and execution instructions.
- `docs/metric_sources/`: pinned source references, full licenses and blocked dependency resolution record.
- `results/realsr_pilot10_metric_validation.json`: exact equality evidence on four cases.
- `results/realsr_pilot10_validation/`: prior one-pair validation predictions/metadata/timings.
- `results/realsr_pilot10/`: 20 predictions, environment, per-image records, summary and final audit.

Datasets and checkpoint remain outside Git. All listed repository files are new; no pre-existing tracked files were edited. No commits or pushes. LPIPS install was rejected by automatic approval review due to potentially incompatible torchvision/torch; no dependencies or weights were installed/downloaded.
