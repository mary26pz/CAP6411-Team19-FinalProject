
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

## 2. Repository Structure

| Path | Description |
|---|---|
| `notebooks/` | Experimental and reproduction notebooks |
| `pruning/` | Structured pruning and benchmarking scripts |
| `scripts/` | Reserved for additional implementation scripts |
| `results/` | Experimental results |
| `results/quantization-metrics/` | FP16 baseline and INT8 quantization measurements |
| `results/pruning-metrics/` | Structured pruning measurements |
| `figures/` | Output images and visual comparisons |
| `updated_osediff.py` | Modified OSEDiff implementation |
| `updated_test_osediff.py` | Modified inference script |
| `upgraded-requirements.txt` | Updated environment dependencies |
| `README.md` | Setup and reproduction instructions |
| `Final_Report.pdf` | Final project report (pending) |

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

> [!NOTE]
> TODO — Farhan: Document hardware, operating system,
> Python version, PyTorch version, available memory,
> and required dependencies.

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
Weights/data are not redistributed in Git. OSEDiff asset setup remains in Mary's
instructions below; the full100 continuation reuses already-present assets.

## 5. Implementation and Reproduction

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

> [!NOTE]
> TODO — Farhan

- Notebook/script:
- Compression configuration:
- Execution instructions:
- Expected output:
- Implementation status:

### 5.5 SPAN Baseline

**Owner: Aisha.** [`scripts/evaluate_span_full100.py`](scripts/evaluate_span_full100.py)
loads the official architecture, removing only its registry import/decorator in
memory. Architecture forward and repeated weight fusion are unchanged. Use
48 feature channels, upscale 4, `img_range=255`, default RGB mean
`(0.4488,0.4371,0.4040)`, strict `params_ema` loading and RGB float32 NCHW `[0,1]`.

From the external PROJECT directory containing `team19`, `SPAN`, data, weights
and both environments, choose a fresh output path for every repeat:

```sh
RUN="$PWD/team19/results/realsr_final100_repeat"
.venv/bin/python -B team19/scripts/evaluate_span_full100.py --device mps --output "$RUN"
.venv-metrics/bin/python -B team19/scripts/score_predictions.py   --manifest team19/manifests/realsr_full100.json --data data/realsr_osediff   --prediction "bicubic=$RUN/bicubic" --prediction "span=$RUN/span"   --lpips-only --torch-cache "$PWD/.venv-metrics/torch-cache" --output "${RUN}_lpips"
```

Existing output directories cause failure rather than overwrite. The successful
recorded run used `results/realsr_final100` and separate `results/realsr_final100_lpips`.
Outputs include RGB PNGs, per-image quality, all raw timings, aggregates and
source/checkpoint/environment hashes. See [exact commands](docs/full100_reproduction.md)
and [metric protocol](docs/evaluation_protocol.md). Pilot scripts/results remain separate.

[`notebooks/osediff_full100_continuation.ipynb`](notebooks/osediff_full100_continuation.ipynb)
is the independent Colab continuation. From TEAM, rebuild a matching notebook/input ZIP into fresh external paths:

```sh
../.venv/bin/python -B scripts/build_full100_colab.py --notebook ../osediff_full100_generated.ipynb --zip ../osediff_full100_input.zip --report ../osediff_full100_build.json
```

The generated notebook contains the regenerated ZIP's checksum; use that matching
pair. Existing outputs are never replaced. Run its five code cells
on the existing runtime: upload/preflight → smoke → variants → shared scoring →
export. No model assets are downloaded again. Final100 OSEDiff and combined
results are pending; syntax/configuration checks are not execution validation.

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

SPAN uses batch 1, FP32, `inference_mode`, 5 warm-ups and 30 measured forwards per
image with MPS synchronization before/after each timing. Include existing
repeated fusion; exclude loading, preprocessing, transfers, metrics and saving.
Retain every timing and report median per image, then median of image medians.
Full100 audit checked 200 PNGs, 3,000 timings and recomputed saved-output metrics.

Logical tensor bytes count unique registered parameter/buffer objects
(`numel*element_size`), separately from checkpoint file size. SPAN peak GPU memory
is unavailable; current allocation/RSS are not substitutes. T4 OSEDiff uses its
documented FP16, 2-warm-up/5-forward protocol. Cross-device absolute latencies
are descriptive, not controlled speedups.

## 7. Experimental Results

> [!NOTE]
> TODO — Everyone: Populate your respective measurements.
> Report unavailable results as N/A and identify the
> hardware used for each experiment.

| Model | Hardware | PSNR | SSIM | LPIPS |
|---|---|---|---|---|
| OSEDiff (matched FP16) | Tesla T4 | N/A | N/A | N/A |
| Quantized OSEDiff | Tesla T4 | 44.19 (vs. FP16) | 0.9949 (vs. FP16) | N/A |
| Pruned OSEDiff | TBD | — | — | — |
| Combined Compression | TBD | — | — | — |
| SPAN (final100, HR) | Apple M4 | 27.54182777 | 0.77360427 | 0.39145795 |

| Model | Latency (ms) | Memory (MiB) | Size (MiB) |
|---|---|---|---|
| OSEDiff (matched FP16) | 363.80 | 4065.70 | 2460.39 |
| Quantized OSEDiff | 403.76 | 3773.70 | 2174.12 |
| Pruned OSEDiff | — | — | — |
| Combined Compression | — | — | — |
| SPAN (final100, M4 FP32) | 10.168625 | N/A | 8.532440 |

### OSEDiff quantization: controlled comparison (Tesla T4)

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
  quality, PNGs, raw timings, environment and audit evidence remain together.
- [Separate LPIPS evidence](results/realsr_final100_lpips/).
- [Pilot10 evidence](results/realsr_pilot10/) and OSEDiff/pruning pilot archives
  are kept separately.
- **Final100 OSEDiff and combined results are pending**; pilot values and
  preparation checks are not substitutes.

## 8. Final Report and Source Code

- [Download Final Project Report (PDF)](Final_Report.pdf)
- [Download Source Code (ZIP)](https://github.com/mary26pz/CAP6411-Team19-FinalProject/archive/refs/heads/main.zip)

## 9. References and Acknowledgments

### OSEDiff and quantization (Mary)

- [OSEDiff: One-Step Effective Diffusion Network for Real-World Image Super-Resolution](https://arxiv.org/abs/2406.08177).
- [Jacob et al., Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference](https://arxiv.org/abs/1712.05877).
- [PassionSR](https://arxiv.org/abs/2411.17106) (related work; its full method is not reproduced).
- [Upstream OSEDiff code](https://github.com/cswry/OSEDiff).
- [Stable Diffusion 2.1 base mirror used by the notebooks](https://huggingface.co/Manojb/stable-diffusion-2-1-base).
- [Recognize Anything model source](https://huggingface.co/spaces/xinyu1205/recognize-anything).

### Structured pruning and combined compression (Farhan)

> [!NOTE]
> TODO — Farhan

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
