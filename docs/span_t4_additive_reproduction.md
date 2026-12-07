> Current status: the user completed the exported runs and all associated
> full100 results are imported and locally audited. Earlier preparation-only
> checks below retain their original scope; they do not claim GPU execution.
> Fresh matching bundle commands: [current reproduction](reproduction.md).

# Standalone SPAN T4 add-on — use the CURRENT working Colab runtime

Artifacts: `notebooks/span_t4_additive.ipynb`, `PROJECT/span_t4_addon.zip` (~17MB; exact existing checkpoint included). Append these cells to your working notebook (or attach to the SAME runtime). No installation/upgrade, OSEDiff/RAM reload, dataset/model download or old experiment rerun.

Run code cells1–8:
1. Upload ONLY span_t4_addon.zip; reuse PYTHON/BUNDLE/DRIVE globals, or the matching existing paths. Validate100native pairs and all hashes, copy inputs to temporary /content working space. New additive Drive directory: `<current DRIVE>/span_t4/span_t4_20261207_v1`. Use SPAN_MODE=resume with the SAME SPAN_RUN to resume verified completed images.
2. GPU isolation preflight/helpers. No model is automatically killed or deleted. Other GPU processes block launch; an empty host Torch CUDA context can remain only when allocated model/tensor bytes are0. Finish/release any live old model explicitly before proceeding.
3. FP32 only, in its own subprocess: finite-output preflight per image, then2warmups/5measured synchronized forwards per image.
4. FP32 shared saved-PNG HR PSNR-Y/SSIM-Y, separate from timing.
5. FP32 independent ZIP/export/download (already verified on Drive before download).
6–8. FP16 benchmark → scoring → export in a new subprocess. Nonfinite FP16 fails and records the failure; never silently falls back to FP32/CPU.

## Exact model and timing
Architecture commit c77a5917759f09e66fbc7124220c5afc5ee221e5; source SHA2569ff5a8d5b570877a5cdb09e0ca31c9313b2a07177fb63d91d1c02d05c3118cd1.
Checkpoint SHA25628fef8c6c845a0169afed9f9f566679990ef4c03fef9885298655fb5e4036402,18,029,841bytes (same file as verified M4 evaluation).
Official x4,48features,img_range255,default mean(0.4488,0.4371,0.4040),params_ema strict. Only BasicSR registry import/decorator removed IN MEMORY. Repeated weight fusion remains unchanged and timed. No cached/frozen fusion optimization.

Native RGB128×128 inputs, FP32[0,1] then requested precision; no OSEDiff-style pre-upscaling. Outputs512×512; same CPU float32 clamp/np.rint/uint8RGB PNG representation as M4. HR unchanged. Batch1,inference_mode,seed42 reset before each forward,2warmups/5synchronized measured forwards. An extra finite preflight is explicitly unmeasured. Loading/preprocessing/transfers/preflight/metrics/saving/Drive excluded from latency. Raw500timings per precision retained, image medians and median-of-image-medians reported.

No autocast. CUDA matmul/cudnn TF32 disabled and recorded; cudnn benchmark=False. FP32 SPAN versus FP16 OSEDiff is **NOT an exactly precision-matched comparison**. FP16 labels likewise do not prove identical internal arithmetic/mixed-precision behavior. SPAN inputs128×128 and OSEDiff pipeline inputs512×512 also reflect different model/preprocessing designs.

## Memory and footprint
Fresh SPAN process allocator must begin with allocated/reserved0, imports no OSEDiff/RAM/diffusers and loads only SPAN. Every measured forward resets CUDA peak stats; saves allocated/reserved arrays and maxima. Peaks include standalone SPAN/input/activations/repeated-fusion temporaries. They do NOT include OSEDiff text encoder/VAE/UNet or separate RAM model. OSEDiff's recorded CUDA peaks are broader pipeline scope; neither is total physical GPU memory. Empty external CUDA context overhead is recorded separately and not labeled model peak memory.

Unique registered parameter/buffer logical tensor bytes/parameter count retain the exact M4 definition (unregistered mean/fusion aliases and activations excluded). Original checkpoint file bytes are separate. No RSS/current allocation is substituted for peak. FP32 and FP16 metadata/source/config/footprint/environment are saved independently.

All model/code computation and checkpoint upload remain temporary under /content. After EVERY image, locally saved PNG/raw timings/memory and completion record are copied to Drive and hashed. Config/input/source/weight identity and files are checked before skips; unsealed partials are preserved. Checkpoint is NOT copied to Drive/export/Git. Exports include source/license/config/environment/PNG/raw timing/memory/quality evidence. LPIPS stays null/pending established local CPU scoring after import, never0.

Fresh builder preparation reports verify source/checkpoint/M4 correspondence, all addon hashes, 100 pair identities and notebook/runner syntax. Historical preparation reports are archived externally. Completed FP32/FP16 exports are locally audited under `results/span_t4_final100/`; a new runtime must still pass finite preflight. Syntax validation alone is not execution evidence.


## Local evidence cleanup
See [evidence storage](evidence_storage.md). Expanded PNGs/exports and obsolete
recovery materials are preserved outside Git; compact tables and source identities
remain here. The private registry is not a public download location. Active runtime
notebooks and existing upload bundles were preserved.
