
# Efficient One-Step Diffusion Super-Resolution on a Laptop

CAP 6411 – Computer Vision Systems  
University of Central Florida | Fall 2026  
Team 19 | Topic 28

## Team Members

- Mary-Elena Perez
- Farhan Mahbub
- Aisha Fathalla

**Project Repository:** [GitHub – CAP6411 Team 19](https://github.com/mary26pz/CAP6411-Team19-FinalProject)

## 1. Project Overview

This project investigates the quality-efficiency trade-offs
of one-step diffusion super-resolution through post-training
quantization and structured pruning of OSEDiff, with SPAN
as a lightweight comparison baseline.

## Start here

### View completed results (no GPU or private files required)

- Read the approved [final report](Final_Report.pdf), the full100 tables in
  [Section 7](#7-experimental-results), or the exact
  [consolidated CSV](results/consolidated_quality_efficiency.csv).
- Full100 means 100 paired RealSR scenes; pilot10 is a separate filename-selected
  subset. Historical teammate demos use output-to-baseline agreement, not paired HR.
- Repository-only evidence includes per-image quality, every raw timing, prediction
  hashes, compression/config/environment metadata and source/license snapshots.
  These support checking aggregates, medians and storage reductions. Independent
  pixel rescoring requires owner-provided **private prediction archives**, public
  dataset files and LPIPS weights. Private archives/LaTeX are not public downloads.
  See [evidence access](docs/evidence_storage.md).

### Reproduce SPAN + bicubic on a laptop

Hardware: Apple Silicon Mac with working PyTorch MPS; recorded run: M4, 16 GB,
macOS 15.6.1. Use Python 3.11.18 with torch 2.15.0, NumPy 2.4.6, Pillow 13.0.0
for the recorded inference environment. LPIPS runs separately on CPU with
torch 2.5.1 / torchvision 0.20.1 / lpips 0.1.4 / NumPy 1.26.4 / Pillow 10.4.0.
These are measured versions; a different environment is not the recorded run.

Arrange a parent `PROJECT` directory containing this checkout named `team19`,
`SPAN` at commit `c77a5917759f09e66fbc7124220c5afc5ee221e5`, the official
[SPAN ×4/48-channel checkpoint](https://github.com/hongyuanyu/SPAN) at
`span_unzipped/spanx4_ch48.pth`, and separate `.venv` / `.venv-metrics` environments.
Checkpoint SHA256 is listed in Section 4. No weights or datasets are in this repo.
From PROJECT:

```sh
# Download only the public frozen evaluation images (~39 MiB), then verify.
.venv/bin/python -B team19/scripts/download_realsr_eval.py
.venv/bin/python -B team19/scripts/download_realsr_eval.py --verify-only
mkdir -p evaluation_runs
RUN="$PWD/evaluation_runs/m4_new_run" # must not already exist
.venv/bin/python -B team19/scripts/evaluate_span_full100.py --device mps --output "$RUN"
.venv-metrics/bin/python -B team19/scripts/score_predictions.py --manifest team19/manifests/realsr_full100.json --data data/realsr_osediff --prediction "bicubic=$RUN/bicubic" --prediction "span=$RUN/span" --lpips-only --torch-cache "$PWD/.venv-metrics/torch-cache" --output "${RUN}_lpips"
```

Expected: 100 bicubic + 100 SPAN RGB PNGs, per-image/mean PSNR-Y and SSIM-Y,
3,000 SPAN forward timings, hashes/environment/footprint, plus separate LPIPS
per-image/summary/environment files. It fails if MPS is unavailable or a run path
exists. First LPIPS use downloads pretrained AlexNet weights to the external cache;
recorded hashes must match for equivalent scoring. See
[setup and exact commands](docs/reproduction.md) and [metric definitions](docs/evaluation_protocol.md).

### Run the full Colab comparison

Use Google Colab with a **Tesla T4**, Google Drive mounted, internet for pinned
packages/model downloads, and roughly 2–2.4 GB free Drive space for results/exports
(extra retries need more). Models, environment and caches use temporary `/content`;
Drive holds per-image evidence. The notebook reuses a compatible runtime or creates
Python 3.10.22 / torch 2.0.1+cu117 from its recorded lock without changing laptop environments.

First prepare the public data and local builder environment above (the SPAN
checkpoint is needed only for the optional T4 add-on). From PROJECT build a
fresh, matching notebook/input ZIP pair (the local builder needs Python, torch,
NumPy and Pillow; no local GPU or OSEDiff inference):

```sh
mkdir -p evaluation_runs/colab_new
.venv/bin/python -B team19/scripts/build_simple_colab.py --notebook evaluation_runs/colab_new/osediff.ipynb --zip evaluation_runs/colab_new/osediff_input.zip --report evaluation_runs/colab_new/preparation.json
```

Open that generated notebook in Colab/T4, choose a **new** experiment name, then:

1. Run Setup A (Drive), B (upload matching input ZIP), C (environment), D (assets,
   complete offline tokenizer/data/hash validation). Keep the new notebook with its matching ZIP.
2. Run combined5 smoke: inference → HR scoring → export; inspect pruning/packing proof.
3. Run combined5, combined10 and combined20 pilot10 cells, each inference → scoring → export.
4. Run full100 original, packed INT8, pruned5/10/20 and combined5/10/20, one labeled
   variant per inference cell. Each has its own scoring/export cells; download each
   ZIP immediately. Save/copy verification and completion receipts happen after every image.
5. Import the exported ZIPs locally and calculate CPU LPIPS with the separate
   metrics environment; [detailed guide](docs/reproduction.md) gives commands.

Expected per variant: 100 verified PNGs, 500 synchronized raw timings, compression,
config/source/environment records, PSNR-Y/SSIM-Y and a downloadable export ZIP.
Pilot variants have 10 images/50 timings. LPIPS is deliberately local, not a zero
placeholder. Resume only the same matching configuration and verified saved files.
For same-runtime SPAN T4 FP32/FP16, build the separate matching add-on and follow
[the eight-cell guide](docs/span_t4_additive_reproduction.md); no package upgrades.
The paired workflow integrates Farhan's pruning and Mary's weight packing without
changing their original notebooks. [Full Colab details](docs/simple_colab_reproduction.md).

## 2. Repository Structure

| Path | Description |
|---|---|
| `notebooks/` | Experimental and reproduction notebooks |
| `pruning/` | Structured pruning and benchmarking scripts |
| `scripts/` | Manifest-driven inference, scoring, auditing and bundle builders |
| `results/` | Experimental results |
| `results/quantization-metrics/` | FP16 baseline and INT8 quantization measurements |
| `results/pruning-metrics/` | Structured pruning measurements |
| `figures/` | Output images and visual comparisons |
| `updated_osediff.py` | Modified OSEDiff implementation |
| `updated_test_osediff.py` | Modified inference script |
| `upgraded-requirements.txt` | Updated environment dependencies |
| `README.md` | Setup and reproduction instructions |
| `Final_Report.pdf` | Approved final project report |

## 3. Environment and Dependencies

### OSEDiff baseline and quantization (Mary)

- Environment: Google Colab, Linux, T4 GPU runtime.
- Python: isolated Python 3.10 environment (`uv`).
- PyTorch: `2.0.1+cu117`; CUDA 11.7 build.
- GPU: NVIDIA Tesla T4.
- GPU memory: 15 GiB (15,360 MiB).
- Precision: FP16 baseline; INT8 weight storage with FP16 computation for quantization.
- Dependencies: upstream OSEDiff `requirements.txt`, `numpy<2`, `torchvision==0.15.2`, and (quantization) `huggingface-hub==0.25.0`. The comparison cells use pandas, Pillow, matplotlib, and scikit-image in the Colab kernel.
- The quantization notebook exports `requirements_resolved.txt` with the installed model-environment dependencies.

### Structured pruning and combined compression (Farhan)

Historical pruning/combined demo records identify an RTX 5060 and torch
`2.7.1+cu128`; see `results/pruning-metrics` and `results/combined-metrics`.
Those baseline-agreement experiments are separate from the full100 Tesla T4
paired-HR evaluation below. Its environment is Python 3.10.22, torch
2.0.1+cu117, torchvision 0.15.2, NumPy 1.26.4 and Pillow 9.5.0.

### SPAN baseline and evaluation (Aisha)

Recorded environment: macOS 15.6.1, Apple M4, 16 GB unified memory, Python
3.11.18 arm64, torch 2.15.0, NumPy 2.4.6 and Pillow 13.0.0 in external
`PROJECT/.venv`. SPAN requires explicit MPS and fails if unavailable. MPS was
inaccessible inside the agent sandbox but worked in the normal host session.
These are measured environment versions, not an untested installation recipe.

LPIPS uses a separate CPU environment, `PROJECT/.venv-metrics`, without
system-site-packages: torch 2.5.1, torchvision 0.20.1, lpips 0.1.4,
NumPy 1.26.4 and Pillow 10.4.0. Its inspected dependency resolution and freeze
are in [`docs/metric_sources/`](docs/metric_sources/). The working SPAN environment
was preserved. No BasicSR training framework is imported for inference/metrics.

M4/FP32 SPAN and T4/FP16 OSEDiff use different hardware and precision. Their
absolute latencies do not establish a controlled cross-model speedup or completed
laptop deployment of OSEDiff.

## 4. Dataset and Model Preparation

**Owner: Aisha.** We use the paired RealSR test benchmark hosted by
[official OSEDiff at commit `cdd3b7b`](https://github.com/cswry/OSEDiff/tree/cdd3b7b04850fa9bb7faf8f2187edd279cc96507/preset/datasets/benchmark_realsr).
OSEDiff identifies StableSR as its benchmark source. This distribution has
100 RGB pairs (50 Canon, 50 Nikon), each 128×128 LR and 512×512 HR: exact 4×
dimensions. It is distinct from unpaired real-image collections and from the
original full-resolution RealSR capture distribution. No synthetic pairs,
extra crops, or resized HR references were substituted.

- [`manifests/realsr_pilot10.json`](manifests/realsr_pilot10.json): Canon 001–005
  and Nikon 001–005, selected by filename alone for initial validation.
- [`manifests/realsr_full100.json`](manifests/realsr_full100.json): all distributed
  test pairs. Both record relative paths, SHA256, native dimensions and source
  commit. LR/HR have identical names, e.g. `Canon_001_LR4.png`.

Keep datasets outside Git at `PROJECT/data/realsr_osediff/{test_LR,test_HR}`.
From PROJECT, download only the frozen evaluation files (about 39 MiB), or verify
an existing copy:

```sh
.venv/bin/python -B team19/scripts/download_realsr_eval.py
.venv/bin/python -B team19/scripts/download_realsr_eval.py --verify-only
```

The downloader resumes partial files when supported, validates every image,
reuses verified files and refuses to replace an existing mismatch. It downloads
no training data or checkpoints.

Keep the external official architecture at `PROJECT/SPAN`, commit
`c77a5917759f09e66fbc7124220c5afc5ee221e5`. Obtain the original ×4/48-channel
checkpoint using the [official SPAN model links](https://github.com/hongyuanyu/SPAN)
and place it at `PROJECT/span_unzipped/spanx4_ch48.pth`. Evaluated checkpoint
SHA256: `28fef8c6c845a0169afed9f9f566679990ef4c03fef9885298655fb5e4036402`.
Weights/data are not redistributed in Git. The current paired OSEDiff workflow
validates compatible existing runtime assets or provisions its pinned environment
and complete tokenizer assets. Models and caches stay under temporary `/content`;
verified per-image predictions, timings and receipts are copied to Drive.

## 5. Implementation and Reproduction

For the current paired workflow and fresh bundle commands start with
[docs/reproduction.md](docs/reproduction.md). Sections 5.1–5.3 also preserve the
teammates’ historical demo instructions; their sample/reference scopes differ
from the full100 paired evaluation.

### 5.1 OSEDiff Baseline

**Owner:** Mary-Elena Perez

- Notebook: [`notebooks/osediff_baseline.ipynb`](notebooks/osediff_baseline.ipynb).
- Original implementation: [OSEDiff](https://github.com/cswry/OSEDiff).

1. Open the notebook in Google Colab and select **Runtime → Change runtime type → T4 GPU**.
2. Run the cells in order from top to bottom in a fresh runtime. The notebook clones OSEDiff into `/content/OSEDiff`, creates an isolated Python 3.10 environment, installs dependencies, downloads model assets, and patches the upstream BERT tokenizer path.
3. Ensure that `preset/models/osediff.pkl` and `preset/models/DAPE.pth` are present in the cloned repository; if missing, obtain them using the upstream OSEDiff model instructions. The notebook downloads the SD 2.1 base components from `Manojb/stable-diffusion-2-1-base` and the RAM checkpoint `ram_swin_large_14m.pth` from `xinyu1205/recognize-anything` on Hugging Face.
4. Execute the inference cell (`test_osediff.py`, FP16). Outputs are saved under `/content/OSEDiff/preset/datasets/test_dataset/output/`.
5. Inspect the input/output comparison and run the export cell to download `OSEDiff_Baseline_Results.zip`.

Expected result: successful 4× super-resolution of the supplied sample
`0801_pch_00001.png` (128 × 128 → 512 × 512). For the controlled
efficiency measurements in Section 7, use the fresh matched FP16
baseline in Section 5 of the quantization notebook rather than this
initial demonstration.

### 5.2 Post-Training Quantization

**Owner:** Mary-Elena Perez

- Notebook: [`notebooks/osediff_quantization.ipynb`](notebooks/osediff_quantization.ipynb).
- Configuration: symmetric per-output-channel INT8 storage of selected U-Net linear weights after LoRA merging. Biases and computation remain FP16; no activation calibration or native INT8 matrix multiplication is used.
- Recorded upstream OSEDiff commit: `cdd3b7b04850fa9bb7faf8f2187edd279cc96507`.

1. Open the notebook in a fresh Google Colab T4 GPU runtime.
2. In Section 1, set `REPO_COMMIT` to the recorded commit above to reproduce the original source revision. Run the environment setup and model asset download cells (Sections 1–2). Ensure the same checkpoints listed in Section 5.1 are available.
3. In Section 3, retain the default sample `0801_pch_00001.png`, `HR_DIR = None`, `MERGE_LORA = True`, `WARMUP = 2`, `REPEATS = 5`, and `SEED = 42`.
4. Run Section 4 to generate `quant_benchmark.py`.
5. Run Section 5 to measure a fresh matched FP16 baseline, then Section 6 to measure the INT8 variant.
6. Run Section 7 to calculate efficiency and baseline-relative PSNR/SSIM, and generate the visual comparison.
7. Run Section 8 to export `osediff_quant_results.zip`.

Expected outputs under `/content/osediff_quant_results/`:

- `baseline_metrics.json`, `int8_metrics.json`
- `efficiency.csv`, `quality.csv`
- `baseline/` and `int8/` output PNGs
- `qualitative_comparison.png`
- `quant_benchmark.py`, `config.json`, `requirements_resolved.txt`

The recorded run quantized 216 linear layers (301,219,840 weight
elements). The experiment evaluates one image without HR ground truth.
LPIPS was not measured for this variant. The notebook requires CUDA;
laptop execution of this variant has not been established.

### 5.3 Structured Pruning

**Owner:** Farhan Mahbub

- Notebook: [`notebooks/osediff_pruning.ipynb`](notebooks/osediff_pruning.ipynb).
- Pruning configuration
    - 5%, 10%, 20% pruning ratios which get compared with the unpruned baseline.
- Execution instructions
    - Set up a Python venv environment
    - Install `pandas`, `matplotlib`, and `huggingface_hub` with "pip install"
    - After the first 2 steps, you can just follow through the notebooks.
    - If you have a modern GPU which uses CUDA that isn't support by this OSEDiff project. (I used a RTX5060 GPU)
        - Install requirements on [`upgraded-requirements.txt`](upgraded-requirements.txt).
- Expected output
    - All outputs and metrics are located under `/results/pruning-metrics`
        - `benchmark_metrics.json`
        - `pruned_0_metrics.json`
        - `pruned_5_metrics.json`
        - `pruned_10_metrics.json`
        - `pruned_20_metrics.json`
        - `quality_per_image.csv`
        - `summary.csv`

### 5.4 Combined Compression

Historical implementation: [`notebooks/osediff_combined.ipynb`](notebooks/osediff_combined.ipynb);
original demo measurements: [`results/combined-metrics/`](results/combined-metrics/).
The shared paired workflow credits Farhan’s structural pruning and Mary’s weight
packing, pinned at team commit `1768444c245a969334c80ff981fba32cc2a0b525`.
Operation order is merge LoRA → structurally prune → pack weights → inference.
The scale compatibility adapter preserves packing of all 216 selected layers,
including pruned projections. INT8 stores per-output-channel weights with FP32
scales and FP16 biases; weights are dequantized and cast for FP16 computation
each forward. This is storage compression, not native INT8 arithmetic.
Use the paired notebook linked below for the completed full100 protocol.

### 5.5 SPAN Baseline

**Owner: Aisha.** [`scripts/evaluate_span_full100.py`](scripts/evaluate_span_full100.py)
loads the official architecture, removing only its registry import/decorator in
memory. Architecture forward and repeated weight fusion are unchanged. Use
48 feature channels, upscale 4, `img_range=255`, default RGB mean
`(0.4488,0.4371,0.4040)`, strict `params_ema` loading and RGB float32 NCHW `[0,1]`.

From the external PROJECT directory containing `team19`, `SPAN`, data, weights
and both environments, choose a fresh output path for every repeat:

```sh
RUN="$PWD/evaluation_runs/realsr_final100_repeat"
mkdir -p "$PWD/evaluation_runs"
.venv/bin/python -B team19/scripts/evaluate_span_full100.py --device mps --output "$RUN"
.venv-metrics/bin/python -B team19/scripts/score_predictions.py   --manifest team19/manifests/realsr_full100.json --data data/realsr_osediff   --prediction "bicubic=$RUN/bicubic" --prediction "span=$RUN/span"   --lpips-only --torch-cache "$PWD/.venv-metrics/torch-cache" --output "${RUN}_lpips"
```

Existing output directories cause failure rather than overwrite. The successful
recorded run used `results/realsr_final100` and separate `results/realsr_final100_lpips`.
Outputs include RGB PNGs, per-image quality, all raw timings, aggregates and
source/checkpoint/environment hashes. See [exact commands](docs/reproduction.md)
and [metric protocol](docs/evaluation_protocol.md). Pilot scripts/results remain separate.

The working OSEDiff reproduction path is
[`osediff_simple_pilot10_full100.ipynb`](notebooks/osediff_simple_pilot10_full100.ipynb),
with one variant per cell; see [instructions](docs/simple_colab_reproduction.md).
The additive [SPAN T4 notebook](notebooks/span_t4_additive.ipynb) uses the current
Colab environment without upgrades. Historical recovery paths are archived locally.
See [evidence storage](docs/evidence_storage.md) for compact tables and private
prediction-archive access. No private archive is advertised as publicly downloadable.

## 6. Evaluation and Benchmarking

**Owner: Aisha.** Compare matching manifest-verified HR images with saved RGB
uint8 PNGs. SPAN output is clamped to `[0,1]`, multiplied by 255, rounded with
NumPy `rint`, and saved. Both methods are scored after PNG reload. The explicit
simple baseline uses Pillow bicubic enlargement to exact HR dimensions.

### Shared image quality

[`scripts/evaluation_metrics.py`](scripts/evaluation_metrics.py) specializes
OSEDiff's pinned `test_metrics.py` / PyIQA 0.1.10 definitions without importing
training frameworks; original sources, licenses and numerical equivalence checks
are archived.

- **PSNR-Y:** BT.601 YCbCr, unrounded normalized luminance, no explicit border
  crop; `10*log10(1/(MSE+1e-8))`. Average per-image dB values, not pooled-MSE PSNR.
- **SSIM-Y:** rounded 0–255 luminance, then float64 statistics; 11×11 Gaussian
  window, sigma 1.5, valid convolution, no downsampling; population weighted
  moments and nonnegative contrast-structure term. No extra crop; a 512×512
  image produces a 502×502 valid map.
- **LPIPS:** separate CPU pretrained AlexNet / learned v0.1 calibration,
  eval mode, `spatial=False`, float32 RGB `[-1,1]`, no resize/crop. Spatially
  averaged learned layer scores are summed, then averaged across scenes.
  Versions and both weight hashes are recorded. Exact PyIQA equivalence is
  not asserted. Unavailable metrics remain null, never zero.

[`scripts/score_predictions.py`](scripts/score_predictions.py) accepts
`--manifest`, `--data`, repeated `--prediction label=/directory`, and a fresh
`--output`. Omit `--lpips-only` for PSNR/SSIM; use it in `.venv-metrics` for LPIPS.
Wrong identities, missing/extra PNGs, non-RGB or mismatched dimensions fail.
Historical teammate scores versus an unpruned output remain separate from HR quality.

### Efficiency and verification

M4 SPAN uses batch 1, FP32, `inference_mode`, 5 warm-ups and 30 measured forwards per
image with MPS synchronization before/after each timing. Include existing
repeated fusion; exclude loading, preprocessing, transfers, metrics and saving.
Retain every timing and report median per image, then median of image medians.
Full100 audit checked 200 PNGs, 3,000 timings and recomputed saved-output metrics.

Logical tensor bytes count unique registered parameter/buffer objects
(`numel*element_size`), separately from checkpoint file size. M4 SPAN peak GPU memory
is unavailable; current allocation/RSS are not substitutes. T4 OSEDiff uses its
documented FP16, 2-warm-up/5-forward protocol. Cross-device absolute latencies
are descriptive, not controlled speedups.

## 7. Experimental Results

### Completed full100 paired-HR comparison

Each row uses all 100 frozen RealSR pairs, saved RGB PNGs, arithmetic mean
per-image PSNR-Y/SSIM-Y/LPIPS and the protocol in Section 6. Lower LPIPS is better.
Latency is the median of per-image median forwards; N/A means unavailable.

| Method | Hardware / precision | Pairs | PSNR-Y (dB) | SSIM-Y | LPIPS ↓ | Latency (ms) |
|---|---|---:|---:|---:|---:|---:|
| OSEDiff original | Tesla T4 / FP16 | 100 | 25.15209 | 0.734128 | 0.292003 | 400.183 |
| OSEDiff packed_int8 | Tesla T4 / FP16 | 100 | 25.15893 | 0.735058 | 0.291943 | 426.189 |
| OSEDiff pruned5 | Tesla T4 / FP16 | 100 | 24.88334 | 0.726645 | 0.288898 | 399.634 |
| OSEDiff pruned10 | Tesla T4 / FP16 | 100 | 24.50303 | 0.717628 | 0.288616 | 406.202 |
| OSEDiff pruned20 | Tesla T4 / FP16 | 100 | 24.25232 | 0.698285 | 0.308738 | 395.075 |
| OSEDiff combined5 | Tesla T4 / FP16 | 100 | 24.88660 | 0.727406 | 0.288668 | 424.049 |
| OSEDiff combined10 | Tesla T4 / FP16 | 100 | 24.50733 | 0.718452 | 0.288468 | 423.671 |
| OSEDiff combined20 | Tesla T4 / FP16 | 100 | 24.26278 | 0.699273 | 0.308623 | 417.411 |
| PIL bicubic | Apple M4 / RGB uint8 PIL | 100 | 27.11275 | 0.755504 | 0.456380 | N/A |
| SPAN | Apple M4 / FP32 | 100 | 27.54183 | 0.773604 | 0.391458 | 10.169 |
| SPAN | Tesla T4 / FP32 | 100 | 27.54183 | 0.773604 | 0.391458 | 14.742 |
| SPAN | Tesla T4 / FP16 | 100 | 27.54061 | 0.773602 | 0.391667 | 14.810 |

| Method / hardware | Logical tensors (MiB) | Peak allocated (MiB) | Peak reserved (MiB) |
|---|---:|---:|---:|
| OSEDiff original / Tesla T4 FP16 | 2460.390 | 4052.178 | 4316.000 |
| OSEDiff packed_int8 / Tesla T4 FP16 | 2174.115 | 3759.735 | 4026.000 |
| OSEDiff pruned5 / Tesla T4 FP16 | 2446.200 | 4032.360 | 4310.000 |
| OSEDiff pruned10 / Tesla T4 FP16 | 2432.011 | 4016.779 | 4298.000 |
| OSEDiff pruned20 / Tesla T4 FP16 | 2403.633 | 3986.620 | 4264.000 |
| OSEDiff combined5 / Tesla T4 FP16 | 2166.997 | 3752.203 | 4036.000 |
| OSEDiff combined10 / Tesla T4 FP16 | 2159.878 | 3741.650 | 4010.000 |
| OSEDiff combined20 / Tesla T4 FP16 | 2145.642 | 3730.682 | 4006.000 |
| PIL bicubic / Apple M4 RGB uint8 PIL | N/A | N/A | N/A |
| SPAN / Apple M4 FP32 | 8.532 | N/A | N/A |
| SPAN / Tesla T4 FP32 | 8.532 | 69.063 | 86.000 |
| SPAN / Tesla T4 FP16 | 4.266 | 35.198 | 48.000 |

[Consolidated CSV](results/consolidated_quality_efficiency.csv) and
[readable table](results/consolidated_quality_efficiency.md) retain exact values,
source summaries, memory scopes and timing definitions. Original/packed OSEDiff
latency is 400.183/426.189 ms: packing reduces model tensor storage by 11.64%
while increasing latency about 6.5%, with nearly unchanged HR scores. Pruning
reduces storage by 0.58–2.31%; combined compression by 11.92–12.79%. Both lower
PSNR-Y/SSIM-Y; LPIPS changes little at 5–10% and is higher at 20%.

T4 SPAN and OSEDiff latencies compare these measured implementations. SPAN times
its network (including repeated weight fusion every forward); OSEDiff times text
encoding, VAE and U-Net. OSEDiff allocator peaks include resident RAM caption-model
weights; standalone SPAN peaks exclude OSEDiff/RAM. These pipeline and memory scopes
prevent attributing the entire difference to architecture. SPAN FP32 versus
OSEDiff FP16 is not matched precision; M4/T4 is not a controlled hardware comparison.
SPAN FP32/FP16 use the same original 18,029,841-byte checkpoint; logical tensors
are distinct from checkpoint size. SPAN M4 peak GPU memory is unavailable.

All 800 full100 OSEDiff and 200 SPAN T4 predictions, 5,000 associated raw timings,
configurations, compression metadata and saved-output metrics were audited.
The separate M4 full100 evidence retains 3,000 SPAN timings. The earlier temporary
Colab run was lost before scoring/export; its printed summaries are historical,
not the final paired evidence. Completed reruns supply the tables above.

### Historical single-image quantization: controlled comparison (Tesla T4)

This historical demo has no paired HR and is not a full100 result.

Recorded experimental results are available in
[`results/quantization-metrics/`](results/quantization-metrics/).

| Metric | Matched FP16 | INT8 storage / FP16 compute |
|---|---:|---:|
| Model tensor footprint (MiB) | 2460.39 | 2174.12 |
| U-Net tensor footprint (MiB) | 1651.59 | 1365.32 |
| Peak allocated GPU memory (MiB) | 4065.70 | 3773.70 |
| Peak reserved GPU memory (MiB) | 4680.00 | 4302.00 |
| Median forward latency (ms) | 363.80 | 403.76 |
| Total process wall time (s) | 95.96 | 87.04 |

For these two rows in the shared efficiency table, memory means peak
allocated GPU memory and size means logical parameter/buffer tensor
footprint, excluding the separate RAM caption model. Peak GPU memory
includes resident RAM model weights. Forward latency excludes model
initialization, caption generation, preprocessing and output I/O.
Total process time is not inference latency.

INT8 storage reduces the overall model tensor footprint by 11.64%
and peak allocated GPU memory by 7.18%, but increases median forward
latency by 10.98%. Baseline-relative PSNR (44.19 dB) and SSIM (0.9949)
measure agreement with FP16, not HR reconstruction accuracy.
Do not directly compare these scores with ground-truth-relative scores,
or infer controlled cross-model speedups from different hardware.

### Aisha: paired pilot10 versus final100

These **HR-referenced** means are separate from historical single-demo,
baseline-agreement rows above. Pilot10 validates a filename-selected subset;
final100 covers all distributed pairs. Do not pool these runs.

| Split | Method | PSNR-Y (dB) | SSIM-Y | LPIPS ↓ |
|---|---|---:|---:|---:|
| Pilot10 | Bicubic | 25.57997055 | 0.78444486 | 0.38835431 |
| Pilot10 | SPAN | 26.11372051 | 0.80712143 | 0.31923433 |
| Final100 | Bicubic | 27.11275034 | 0.75550437 | 0.45637962 |
| Final100 | SPAN | 27.54182777 | 0.77360427 | 0.39145795 |

Final100 SPAN latency is **10.168625 ms** on M4. Registered parameter count:
2,236,728; logical tensor bytes: 8,946,912 (8.532440 MiB), including frozen
evaluation convolutions; registered buffers: zero bytes. Original checkpoint:
18,029,841 bytes (17.194596 MiB). Peak GPU memory is N/A. SPAN's size in the shared
table means logical tensors, not a minimal deployment checkpoint. No optimized
deployment is claimed. PSNR improves on 95/100 and SSIM on 98/100 scenes, not universally.

- [Final100 summary](results/realsr_final100/audited_summary.json), per-image
  quality, raw timings, environment and audit evidence remain in Git; PNGs are
  preserved in the private local archive described in [evidence storage](docs/evidence_storage.md).
- [Separate LPIPS evidence](results/realsr_final100_lpips/).
- [Pilot10 evidence](results/realsr_pilot10/) and OSEDiff/pruning pilot archives
  are kept separately.
- [Audited full100 OSEDiff and combined results](results/osediff_audited_quality_efficiency.csv)
  are separate from pilot10. Both SPAN T4 FP32 and FP16 were imported and audited;
  see [SPAN T4 evidence](results/span_t4_final100/). Combined pilot10 results remain
  under `results/osediff_combined_pilot10`, distinct from all full100 means.

## 8. Final Report and Source Code

The approved report is included below. LaTeX and private report drafts are kept
outside this repository. The source ZIP link tracks **published main**, not
uncommitted local changes. To build a ZIP of the reviewed local publication set,
see [reproduction and source packaging](docs/reproduction.md).

- [Download Final Project Report (PDF)](Final_Report.pdf)
- [Download Source Code (ZIP)](https://github.com/mary26pz/CAP6411-Team19-FinalProject/archive/refs/heads/main.zip)
- [Evaluation branch source ZIP](https://github.com/mary26pz/CAP6411-Team19-FinalProject/archive/refs/heads/aisha/evaluation.zip) — includes this checkpoint after publication; main remains separate.

## 9. References and Acknowledgments

### OSEDiff and quantization (Mary)

- [OSEDiff: One-Step Effective Diffusion Network for Real-World Image Super-Resolution](https://arxiv.org/abs/2406.08177).
- [Jacob et al., Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference](https://arxiv.org/abs/1712.05877).
- [PassionSR](https://arxiv.org/abs/2411.17106) (related work; its full method is not reproduced).
- [Upstream OSEDiff code](https://github.com/cswry/OSEDiff).
- [Stable Diffusion 2.1 base mirror used by the notebooks](https://huggingface.co/Manojb/stable-diffusion-2-1-base).
- [Recognize Anything model source](https://huggingface.co/spaces/xinyu1205/recognize-anything).

### Structured pruning and combined compression (Farhan)

- [Team pruning and combined implementation](https://github.com/mary26pz/CAP6411-Team19-FinalProject/tree/1768444c245a969334c80ff981fba32cc2a0b525), with pinned source snapshots and licenses in `docs/persistent_sources/`.

### SPAN baseline and evaluation (Aisha)

- Wan et al., [Swift Parameter-free Attention Network for Efficient Super-Resolution](https://openaccess.thecvf.com/content/CVPR2024W/NTIRE/html/Wan_Swift_Parameter-free_Attention_Network_for_Efficient_Super-Resolution_CVPRW_2024_paper.html), CVPR **Workshops**, 2024; [official SPAN](https://github.com/hongyuanyu/SPAN).
- Cai et al., [Toward Real-World Single Image Super-Resolution: A New Benchmark and A New Model](https://arxiv.org/abs/1904.00523), ICCV 2019; [official RealSR](https://github.com/csjcai/RealSR).
- Wang et al., [Image Quality Assessment: From Error Visibility to Structural Similarity](https://ece.uwaterloo.ca/~z70wang/publications/ssim.html), IEEE TIP 2004.
- Zhang et al., [The Unreasonable Effectiveness of Deep Features as a Perceptual Metric](https://arxiv.org/abs/1801.03924), CVPR 2018; [official LPIPS](https://github.com/richzhang/PerceptualSimilarity).
- [Pinned OSEDiff metric entry point](https://github.com/cswry/OSEDiff/blob/cdd3b7b04850fa9bb7faf8f2187edd279cc96507/test_metrics.py) and [PyIQA v0.1.10](https://github.com/chaofengc/IQA-PyTorch/tree/3041923434fa170eac0ba4182e6584dcb7a9fefc). Metric adaptations retain attribution and CC BY-NC-SA 4.0 licensing; archived OSEDiff sources retain Apache licensing.

Reference metadata was checked against these primary sources. Independent report
drafts are maintained outside this repository and are not part of this PR.

External code and model checkpoints remain subject to their respective
licenses. Verify the upstream licenses and the provenance of the
third-party SD 2.1 mirror before redistributing model assets.
