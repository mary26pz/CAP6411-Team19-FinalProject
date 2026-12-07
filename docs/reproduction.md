# Current reproduction and publication path

## Scope and completed evidence

All eight OSEDiff full100 variants, three combined pilot10 variants, M4 SPAN/bicubic
full100 and T4 SPAN FP32/FP16 full100 are completed and locally audited. Use
`results/consolidated_quality_efficiency.csv` for exact cohort/hardware/precision,
HR reference, timing and memory scopes; do not combine pilot and full100 means.
Historical teammate notebooks/results remain separate baseline-agreement demos.
The approved `Final_Report.pdf` is the final report; private LaTeX is not distributed.

## New-machine prerequisites

Install Git and an arm64 Python 3.11 interpreter before starting. Create a parent
PROJECT directory, clone this repository there as `team19`, and check out
`aisha/evaluation`. Run the following only on a new setup; do not replace working
environments. Recorded package versions are requirements for exact reproduction;
installer availability on another system is not validated by our completed runs.
If a recorded build cannot be obtained, report that blocker instead of substituting.

```sh
# From PROJECT; skip clones/environments already present (inspect them instead).
git clone https://github.com/hongyuanyu/SPAN.git SPAN
git -C SPAN checkout --detach c77a5917759f09e66fbc7124220c5afc5ee221e5
python3.11 -m venv .venv
.venv/bin/python -m pip install --dry-run torch==2.15.0 numpy==2.4.6 Pillow==13.0.0
.venv/bin/python -m pip install torch==2.15.0 numpy==2.4.6 Pillow==13.0.0
python3.11 -m venv .venv-metrics
.venv-metrics/bin/python -m pip install --dry-run torch==2.5.1 torchvision==0.20.1 lpips==0.1.4 numpy==1.26.4 Pillow==10.4.0
.venv-metrics/bin/python -m pip install torch==2.5.1 torchvision==0.20.1 lpips==0.1.4 numpy==1.26.4 Pillow==10.4.0
```

Obtain official `spanx4_ch48.pth` from the links in the SPAN repository; put it at
`PROJECT/span_unzipped/spanx4_ch48.pth` (18,029,841 bytes). Verify before inference:

```sh
shasum -a 256 span_unzipped/spanx4_ch48.pth
# 28fef8c6c845a0169afed9f9f566679990ef4c03fef9885298655fb5e4036402
.venv/bin/python -c "import torch; assert torch.backends.mps.is_available(); print(torch.__version__)"
.venv/bin/python -B team19/scripts/download_realsr_eval.py
```

Keep pretrained weights, datasets and environments external. LPIPS first use may
download its pretrained AlexNet trunk; retained environment files record trunk and
calibration hashes. Do not reuse arbitrary weights or alter the working inference environment.

## Dataset and M4 reproduction

From PROJECT (the parent of this repository), keep data, environments, model weights
and new inference outputs outside `team19`. Validate the 200 frozen dataset images:

```sh
.venv/bin/python -B team19/scripts/download_realsr_eval.py --verify-only
mkdir -p evaluation_runs
RUN="$PWD/evaluation_runs/m4_repeat"
.venv/bin/python -B team19/scripts/evaluate_span_full100.py --device mps --output "$RUN"
.venv-metrics/bin/python -B team19/scripts/score_predictions.py --manifest team19/manifests/realsr_full100.json --data data/realsr_osediff --prediction "bicubic=$RUN/bicubic" --prediction "span=$RUN/span" --lpips-only --torch-cache "$PWD/.venv-metrics/torch-cache" --output "${RUN}_lpips"
```

Use the recorded environment/checkpoint in README and `docs/evaluation_protocol.md`.
MPS must work; there is no silent CPU fallback. Output paths must be fresh. No
model inference is necessary to inspect the retained measurements.

## One working Colab workflow

Rebuild a matching notebook/input ZIP at fresh external destinations; do not mix
an older notebook's bundle checksum with a newly generated ZIP. Builders validate
all frozen input hashes/dimensions and code-cell syntax; this is not a new GPU test.

```sh
mkdir -p evaluation_runs/colab_rebuild
.venv/bin/python -B team19/scripts/build_simple_colab.py --notebook evaluation_runs/colab_rebuild/osediff.ipynb --zip evaluation_runs/colab_rebuild/osediff_input.zip --report evaluation_runs/colab_rebuild/osediff_preparation.json
.venv/bin/python -B team19/scripts/build_span_t4_addon.py --notebook evaluation_runs/colab_rebuild/span_t4.ipynb --zip evaluation_runs/colab_rebuild/span_t4_input.zip --report evaluation_runs/colab_rebuild/span_preparation.json
```

For OSEDiff, open the generated notebook in Colab/T4, upload its matching input ZIP,
mount Drive, choose a new experiment directory, run Setup A–D and combined smoke,
then each labeled variant's inference, scoring and export cells separately.
Models/caches/environment use `/content`; each image is saved and verified on Drive
outside timed intervals. Completed images resume only after identity/config/file
verification. Exact model assets and complete tokenizer assets are validated before
setup is ready. The upstream commit is `cdd3b7b04850fa9bb7faf8f2187edd279cc96507`;
team compression sources are pinned at `1768444c245a969334c80ff981fba32cc2a0b525`.
See `docs/simple_colab_reproduction.md` for cell details.

For additive SPAN, use the generated matching notebook/ZIP in that compatible
working runtime. The ZIP includes the same official SPAN architecture/checkpoint
as M4; it is an external upload artifact, not a repository/source-code asset.
Run FP32 and FP16 in their separately labeled subprocess cells. No package upgrades;
SPAN process memory excludes OSEDiff/RAM. See `docs/span_t4_additive_reproduction.md`.

## Audit without SR inference

```sh
.venv/bin/python -B team19/scripts/verify_compact_evidence.py
.venv/bin/python -B team19/scripts/import_simple_exports.py --report-root evaluation_runs/colab_reaudit
```

These checks require owner-provided private archives, resolved through the local
registry described in `docs/evidence_storage.md`; no private archive is publicly
downloadable. Generic `scripts/score_predictions.py` accepts frozen manifest/data
and arbitrary saved prediction directories. Use the separate metrics environment
for CPU AlexNet-v0.1 LPIPS and its recorded weight hashes, never replace SPAN's
environment. Retained compact tables support numerical inspection without PNGs;
independent pixel rescoring needs the archived predictions and dataset.

The earlier native macOS OpenMP subprocess validation failed and remains recorded
as failed. Later completed Colab exports and local metric audits are separate
execution evidence; syntax checks do not repair that historical failed check.

## Source-code submission ZIP

From PROJECT:

```sh
.venv/bin/python -B team19/scripts/package_publication.py --output "$PWD/CAP6411_Team19_Source_Code.zip"
```

The builder includes current existing repository publication files, including
unstaged additions and the approved report, while excluding datasets, weights,
environments, caches, archives and private report sources. It refuses an existing
output; inspect its SHA256 inventory before submission. A generated local ZIP is
not a public download. The README links distinguish published main from the `aisha/evaluation` branch ZIP.
A local submission ZIP must be regenerated after subsequent repository changes.

## Import and score new Colab exports

Preserve downloaded ZIPs at PROJECT root (outside Git). For standard exports from
the current notebook, use fresh external destinations for import/audit and scoring:

```sh
.venv/bin/python -B team19/scripts/import_simple_exports.py --report-root evaluation_runs/new_export_audit
.venv-metrics/bin/python -B team19/scripts/score_imported_osediff.py --output evaluation_runs/new_export_quality
```

These scripts follow the frozen export identities/artifact registry for our archived
completed runs; they are not a generic arbitrary-run importer. For a new experiment,
safely extract ZIPs after path/hash checks, then use the generic scorer for each
prediction directory with a new output path:

```sh
.venv/bin/python -B team19/scripts/score_predictions.py --manifest team19/manifests/realsr_full100.json --data data/realsr_osediff --prediction original=/absolute/path/to/new_original/predictions --output evaluation_runs/new_original_psnr_ssim
.venv-metrics/bin/python -B team19/scripts/score_predictions.py --manifest team19/manifests/realsr_full100.json --data data/realsr_osediff --prediction original=/absolute/path/to/new_original/predictions --lpips-only --torch-cache "$PWD/.venv-metrics/torch-cache" --output evaluation_runs/new_original_lpips
```

Use each variant's label/path separately; pilot10 uses `realsr_pilot10.json` instead.
Generic scoring verifies filenames/dimensions and manifest LR/HR identities, but
export compression/timing/receipt audits are separate from image quality scoring.
