# RealSR pilot evaluation protocol

## Provenance and selection

The frozen manifest is `manifests/realsr_pilot10.json`. Select exactly Canon
001–005 and Nikon 001–005 by filename, with no visual selection, extra crops,
or resizing of the distributed inputs/references. Paths are relative to the
external data root `../data/realsr_osediff`. SHA256 and native dimensions are
recorded for every image. The OSEDiff source commit is
`cdd3b7b04850fa9bb7faf8f2187edd279cc96507`:
https://github.com/cswry/OSEDiff/tree/cdd3b7b04850fa9bb7faf8f2187edd279cc96507/preset/datasets/benchmark_realsr

This is the OSEDiff-distributed, StableSR-derived paired benchmark (100 scenes,
128×128 LR and 512×512 HR), not an unpaired real-image collection. The original
RealSR documentation distinguishes same-resolution versions 1/2 from
different-resolution version 3: https://github.com/csjcai/RealSR . We do not
infer or reconstruct the upstream patch-extraction coordinates: the distributed
benchmark is used unchanged.

## Metric sources and exact conventions

OSEDiff's pinned `test_metrics.py` requests PyIQA PSNR and SSIM with
`test_y_channel=True, color_space='ycbcr'`; its pinned requirements specify
`pyiqa==0.1.10`. Thus definitions were inspected at PyIQA tag v0.1.10,
commit `3041923434fa170eac0ba4182e6584dcb7a9fefc`, rather than today's main:
https://github.com/chaofengc/IQA-PyTorch/tree/3041923434fa170eac0ba4182e6584dcb7a9fefc

Pinned source copies and licenses are in `docs/metric_sources/`. In particular:
`archs/psnr_arch.py`, `archs/ssim_arch.py`, `archs/func_util.py`,
`utils/color_util.py`, `matlab_utils/functions.py`, and
`default_model_configs.py` resolve all defaults used here. The shared module
is a changed, RGB/YCbCr-only specialization with no framework imports.
It preserves upstream float32 color conversion and float64 SSIM statistics.

- Representation: both methods are evaluated from reloaded lossless 8-bit RGB
  PNG predictions. SPAN output is clamped to [0,1], multiplied by 255, rounded
  with NumPy `rint` (ties to even), and cast to uint8. Bicubic is PIL's explicit
  `Image.Resampling.BICUBIC` enlargement to the exact HR dimensions, already
  uint8. HR is loaded without modification. CPU tensors are float32 RGB NCHW,
  divided by 255. No metric uses raw network outputs.
- YCbCr conversion: for RGB in [0,1],
  `Y=(65.481*R + 128.553*G + 24.966*B + 16)/255`.
  The full upstream matrix multiplication and operation order are retained.
  This is BT.601 studio-range Y, not plain grayscale RGB weighting.
- PSNR: zero explicit border crop; **unrounded** Y in normalized range;
  `10*log10(1/(mean((Ypred-Yref)^2)+1e-8))`. All pixels contribute.
  Per-image scalar is computed first; aggregate is arithmetic mean of the
  ten per-image dB scores, not PSNR from pooled MSE. Identity is capped at
  80 dB by the upstream epsilon.
- SSIM: zero explicit border crop; multiply Y by 255 and round to integral
  luminance (PyTorch ties-to-even), then cast to float64. The Gaussian is
  11×11, sigma 1.5, normalized in NumPy float64 then converted to float32
  before conversion to the image's float64 type, as in upstream `fspecial`.
  Convolution is valid, stride 1, no padding; a 512×512 image produces a
  502×502 SSIM map. No size-dependent downsampling (`downsample=False`).
  Local variance/covariance are population weighted moments, no unbiased
  correction. C1=(0.01*255)^2, C2=(0.03*255)^2. Contrast-structure response
  `(2*cov+C2)/(var_pred+var_ref+C2)` is clamped nonnegative with ReLU before
  multiplication by luminance response. Mean over the valid spatial map
  and luminance channel gives one score; arithmetic mean across scenes.
- OSEDiff does not request extra border cropping; no 4-pixel crop is added.
  The SSIM window's valid support is distinct from an explicit border crop.
- LPIPS: unavailable, stored as JSON null, never zero. The pip dry-run proposed
  lpips 0.1.4, torchvision 0.29.2, scipy 1.17.1 and tqdm 4.70.1. Automatic
  approval review rejected installation because torchvision 0.29.2 with torch
  2.15.0 may be incompatible. No packages changed. No backbone weights were
  downloaded and no LPIPS score was computed; normalization/aggregation are
  therefore not claimed for this run. Upstream config requests AlexNet,
  LPIPS version 0.1, but this run does not implement it.

`scripts/validate_evaluation_metrics.py` compares the lightweight definitions
against AST-selected original pinned function/class bodies without importing
PyIQA. It tests random images, identity, black/white, and an actual bicubic/HR
pair, saving numeric evidence in results. This does not assert equivalence
to the full OSEDiff environment or to an unknown preprocessing pipeline.

## SPAN and timing

Architecture: external unchanged SPAN commit
`c77a5917759f09e66fbc7124220c5afc5ee221e5`,
`basicsr/archs/span_arch.py`. Only registry import/decorator are removed in
memory, following the existing `run_span.py`; no forward edits. RGB [0,1]
input, feature_channels=48, upscale=4, img_range=255, mean
(0.4488,0.4371,0.4040). Load `params_ema` with strict=True and weights_only=True.
No output normalization beyond the existing loader's clamp/round PNG step.
Architecture hash, checkpoint hash/file bytes and environment are recorded.

MPS is explicitly required and unavailability is fatal. Batch 1, FP32,
`torch.inference_mode()`. After the validation prediction, each image gets
exactly 5 warm-up forwards followed by 30 measured forwards. Each warm-up and
measured forward is synchronized before and after with `torch.mps.synchronize`.
`time.perf_counter` measures forward plus the completion synchronization;
loading, preprocessing, host/device transfer, metrics and saving are outside
the interval. The architecture's repeated weight fusion remains included.
Every measured sample is stored in milliseconds. Report each image's median
and the median of the ten image medians. This is a local-device pilot timing,
not directly comparable to teammates' CUDA timings.

Footprint: unique registered parameter/buffer tensor objects, logical
`numel()*element_size()` bytes, including frozen eval-convolution parameters.
Parameter count includes all registered parameters, not just trainable ones.
Unregistered mean/fusion tensor attributes, activations, storage capacity,
allocator overhead and checkpoint duplication are excluded. Original checkpoint
file bytes (including its containers) are reported separately. Peak GPU memory
is unavailable; neither MPS current allocation nor process RSS is called peak.

## Attribution and licensing

PyIQA / IQA-Toolbox-Python is copyright Chaofeng Chen, CC BY-NC-SA 4.0.
PSNR/SSIM modifications credit Jiadi Mo; source headers credit PIQ and
IQA-optimization authors and original SSIM/BasicSR references. Retained headers
and full upstream license are distributed in `metric_sources`. The adapted
`scripts/evaluation_metrics.py` is also CC BY-NC-SA 4.0 and marks its changes.
OSEDiff's archived sources retain its Apache 2.0 `LICENCE`. The SPAN source
and checkpoint are referenced externally and are not redistributed here.

No datasets, pretrained weights, full training framework or new packages are
added to this repository/environment. No commits or pushes are made.
