
# Efficient One-Step Diffusion Super-Resolution on a Laptop

CAP 6411 – Computer Vision Systems  
University of Central Florida | Fall 2026  
Team 19 | Topic 28

## Team Members

- Mary-Elena Perez
- Farhan Mahbub
- Aisha Fathalla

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

> [!NOTE]
> TODO — Aisha: Document hardware, operating system,
> Python version, PyTorch version, available memory,
> and required dependencies.

## 4. Dataset and Model Preparation

> [!NOTE]
> TODO — Aisha: Document dataset preparation, test images,
> preprocessing, and evaluation settings.

Include dataset download instructions and any required
pretrained model checkpoints.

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

> [!NOTE]
> TODO — Aisha

- Notebook/script:
- Original repository:
- Model checkpoint:
- Setup instructions:
- Execution instructions:
- Expected output:

## 6. Evaluation and Benchmarking

> [!NOTE]
> TODO — Aisha: Document the evaluation procedure,
> measurement methodology, and reproduction instructions.

### Image Quality

- PSNR
- SSIM
- LPIPS
- Qualitative visual comparisons

### Computational Efficiency

- Inference latency
- Peak memory usage
- Model size

Document the hardware, precision, input resolution,
warmup iterations, and number of runs for each experiment.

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
| SPAN | TBD | — | — | — |

| Model | Latency (ms) | Memory (MiB) | Size (MiB) |
|---|---|---|---|
| OSEDiff (matched FP16) | 363.80 | 4065.70 | 2460.39 |
| Quantized OSEDiff | 403.76 | 3773.70 | 2174.12 |
| Pruned OSEDiff | — | — | — |
| Combined Compression | — | — | — |
| SPAN | — | — | — |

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

## 8. Final Report

The final CVPR-formatted project report will be uploaded
to this repository upon completion.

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

> [!NOTE]
> TODO — Aisha

External code and model checkpoints remain subject to their respective
licenses. Verify the upstream licenses and the provenance of the
third-party SD 2.1 mirror before redistributing model assets.
