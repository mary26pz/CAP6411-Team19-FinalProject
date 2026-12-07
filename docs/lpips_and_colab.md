# Isolated LPIPS and prepared paired Colab run

## Completed LPIPS evaluation

Python 3.11.18 in PROJECT/.venv-metrics, include-system-site-packages=false. Resolution was inspected before installation; the exact proposed list, freeze and pip JSON resolution report are archived under docs/metric_sources/lpips_isolated_*. The original SPAN environment remains torch 2.15.0 / numpy 2.4.6 / Pillow 13.0.0. No packages were added to it.

New metrics environment: torch 2.5.1, torchvision 0.20.1, LPIPS 0.1.4, numpy 1.26.4, Pillow 10.4.0, scipy 1.17.1. pip check reported no broken requirements.

Explicit protocol: CPU FP32 pretrained AlexNet (ImageNet1K V1 trunk), learned LPIPS v0.1 calibration weights, eval mode, spatial=False. Saved RGB uint8 PNGs are converted to float32 NCHW /255*2-1, passed with normalize=False; no crop/resize. LPIPS v0.1 internally applies its fixed shift/scale normalization, channel-normalizes backbone features, squares feature differences, applies learned linear layers, spatially averages each layer and sums layer scores. Arithmetic mean over ten scenes. This is our explicit LPIPS protocol; no exact PyIQA equivalence claim. All manifest LR/HR hashes and native dimensions were verified; prediction hashes are recorded per image.

Bicubic mean LPIPS: **0.3883543134**. SPAN mean LPIPS: **0.3192343265**. Lower is better. All 20 scores are finite; all ten HR identity distances are exactly 0.0 (tolerance 1e-6). Existing PSNR/SSIM files and predictions were not modified.

Successful command, from PROJECT:

```sh
.venv-metrics/bin/python -B team19/scripts/score_predictions.py --manifest team19/manifests/realsr_pilot10.json --data data/realsr_osediff --prediction bicubic=team19/results/realsr_pilot10/bicubic --prediction span=team19/results/realsr_pilot10/span --lpips-only --torch-cache /Users/aishafathalla/Desktop/Fall26_classes/cv_systems/project/.venv-metrics/torch-cache --output team19/results/realsr_pilot10_lpips
```

Weight SHA256 values:

- `alex.pth`: `df73285e35b22355a2df87cdb6b70b343713b667eddbda73e1977e0c860835c0`
- `alexnet-owt-7be5be79.pth`: `7be5be791159472b1fbf3c69796f7cb30dca7ad8466c2df70058c37116cdee02`

Weights remain outside Git inside .venv-metrics. Actual package versions, identity distances and full cache paths are in results/realsr_pilot10_lpips/environment.json; per_image.json and summary.json are separate from the original evaluation. Upstream deprecation/torch.load warnings occurred; scoring completed without failures.

## Colab: minimal steps

1. Open https://colab.research.google.com/ and upload `notebooks/osediff_paired_evaluation.ipynb` via File → Upload notebook.
2. Choose Runtime → Change runtime type → a CUDA GPU runtime. Use a fresh runtime.
3. Run cells in order. The first code cell prompts for **PROJECT/osediff_paired_input.zip** (not the old review ZIP). Upload that one file. It checks the pinned archive SHA256, all bundled code checksums, all ten LR/HR image hashes and exact original names/dimensions.
4. Continue executing the setup/download cells. They pin OSEDiff commit cdd3b7b04850fa9bb7faf8f2187edd279cc96507 and create Mary's separate Python 3.10 CUDA environment. Allow the required Stable Diffusion/RAM/model/tokenizer downloads in Colab; working network access and sufficient GPU memory/disk are required.
5. Continue through matched original and packed-INT8 inference, shared scoring and export. The final cell downloads `osediff_paired_<timestamp>_<uuid>.zip`, containing all 20 predictions, raw timing/memory measurements, config, environment, model hashes/file bytes, package freeze and shared metric results/code. Keep that ZIP for review.

No Colab/OSEDiff cells were executed locally. GPU capacity, downloads and runtime dependency behavior remain unverified until the Colab run. No local model checkpoints were downloaded for OSEDiff.

## Definitions and safeguards

Derived from Mary's notebooks/osediff_quantization.ipynb; both existing notebooks remain byte-identical. Seed 42, FP16, merged LoRA, x4, process_size 512, AdaIN, two warmups and five measured CUDA-synchronized model forwards per image. Packed INT8 is symmetric per-output-channel U-Net linear weight storage with FP16 linear compute/dequantization per forward, not an INT8 compute kernel. No speed/quality advantage is presumed.

Timing preserves Mary's model-forward scope; RAM captioning, preprocessing, image transfer, loading, saving and metrics are excluded. CUDA peak allocated/reserved are process allocator measurements during each measured call, including resident models; they are not total hardware memory. Logical model/U-Net bytes count unique parameter/buffer objects; the separately held RAM caption model is excluded from model_tensor_bytes. Disk checkpoint bytes are recorded separately in environment.json. Timing on Colab CUDA is not directly comparable to SPAN MPS.

Fresh UUID output roots; variant directories use exist_ok=False. No old directory is deleted. Original names and exact x4 dimensions are verified before export. The shared module scores rounded/clamped saved PNGs using the established Y PSNR/SSIM protocol; no old RGB metric cell is retained. LPIPS is not run by this Colab notebook.

For later pruning predictions, use the arbitrary-directory scorer with the manifest, external data root and `--prediction pruning=/path/to/predictions --output /fresh/output`. It rejects missing/extra PNGs, bad hashes or mismatched dimensions. Omit --lpips-only for shared PSNR/SSIM; use the isolated metrics environment and explicit cache if computing separate LPIPS. Local scorer validation exactly reproduced the existing PSNR/SSIM means.

## Artifacts

- scripts/score_predictions.py: reusable arbitrary-directory manifest scorer (PSNR/SSIM or explicit isolated LPIPS).
- scripts/build_paired_colab.py: reproducible notebook/input ZIP builder; refuses to overwrite its targets.
- notebooks/osediff_paired_evaluation.ipynb: separate, unexecuted paired notebook.
- PROJECT/osediff_paired_input.zip: 3,451,669-byte data/code bundle outside Git, exactly ten LR/HR pairs.
- manifests/pre_lpips_preservation.json: original file hashes captured before new work.
- results/realsr_pilot10_lpips/: new per-image/summary/environment files.
- results/prediction_scorer_validation/: independent shared-scorer reproduction.
- results/osediff_paired_preparation.json: notebook/ZIP hashes and syntax/identity checks.
- results/lpips_and_colab_preservation_audit.json: all original results/notebooks/shared metric hashes unchanged, core versions and preparation checks.

The earlier aisha_evaluation_review.zip was preserved unchanged; it predates this LPIPS/Colab work. No commits, pushes or Overleaf edits.
