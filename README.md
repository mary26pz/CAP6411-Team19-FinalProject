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
| `notebooks/` | Google Colab notebooks |
| `scripts/` | Python implementation and evaluation scripts |
| `results/` | Experimental measurements and benchmarking data |
| `figures/` | Output images and visual comparisons |
| `README.md` | Setup and reproduction instructions |
| `Final_Report.pdf` | Final project report (pending) |

## 3. Environment and Dependencies

> [!IMPORTANT]
> TODO — Everyone: Document the environment required to
> reproduce your respective experiments.

- Operating system:
- Python version:
- PyTorch version:
- CPU/GPU:
- Available memory:
- Additional dependencies:

## 4. Dataset and Model Preparation

> [!IMPORTANT]
> TODO — Aisha: Document dataset preparation, test images,
> preprocessing, and evaluation settings.

Include dataset download instructions and any required
pretrained model checkpoints.

## 5. Implementation and Reproduction

### 5.1 OSEDiff Baseline

> [!NOTE]
> TODO — Mary

- Notebook/script:
- Original repository:
- Model checkpoint:
- Setup instructions:
- Execution instructions:
- Expected output:

### 5.2 Post-Training Quantization

> [!NOTE]
> TODO — Mary

- Notebook/script:
- Quantization configuration:
- Required dependencies:
- Execution instructions:
- Expected output:

### 5.3 Structured Pruning

> [!WARNING]
> TODO — Farhan

- Notebook/script:
- Pruning configuration:
- Sensitivity analysis:
- Execution instructions:
- Expected output:

### 5.4 Combined Compression

> [!WARNING]
> TODO — Farhan

- Notebook/script:
- Compression configuration:
- Execution instructions:
- Expected output:
- Implementation status:

### 5.5 SPAN Baseline

> [!TIP]
> TODO — Aisha

- Notebook/script:
- Original repository:
- Model checkpoint:
- Setup instructions:
- Execution instructions:
- Expected output:

## 6. Evaluation and Benchmarking

> [!TIP]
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

> [!IMPORTANT]
> TODO — Everyone: Populate your respective measurements.
> Report unavailable results as N/A and identify the
> hardware used for each experiment.

| Model | Hardware | PSNR | SSIM | LPIPS |
|---|---|---|---|---|
| OSEDiff | TBD | — | — | — |
| Quantized OSEDiff | TBD | — | — | — |
| Pruned OSEDiff | TBD | — | — | — |
| Combined Compression | TBD | — | — | — |
| SPAN | TBD | — | — | — |

| Model | Latency (ms) | Memory (MiB) | Size (MiB) |
|---|---|---|---|
| OSEDiff | — | — | — |
| Quantized OSEDiff | — | — | — |
| Pruned OSEDiff | — | — | — |
| Combined Compression | — | — | — |
| SPAN | — | — | — |

## 8. Final Report

The final CVPR-formatted project report will be uploaded
to this repository upon completion.

## 9. References and Acknowledgments

> [!IMPORTANT]
> TODO — Everyone: Add original research papers,
> external code repositories, pretrained model sources,
> and applicable licensing information.
