> Pruning reproduction instructions below describe the earlier preparation. Use [pruning_reproduction.md](pruning_reproduction.md) for the cleaned workflow and completed pilot audit. Original evidence is retained.

# Paired OSEDiff import, audit, pruning preparation and full100 staging

## Imported evidence

Source: PROJECT/osediff_paired_20261207_010354_aa353c41.zip. Imported additively into TEAM/results/osediff_paired10. All archive entries were checked for absolute/traversal/backslash paths, duplicate members and symlinks before extraction; CRC checked; __pycache__ excluded. Original ZIP and all exported evidence files remain unchanged. Extracted-file SHA256 values are in audit/import_audit.json.

Both baseline/ and int8/ contain the exact ten manifest filenames as RGB 512x512 PNGs. Exported prediction hashes, manifest, shared scoring code, upstream commit, model-asset provenance, input ZIP hash, seed42/FP16/merged-LoRA/x4/process_size512/AdaIN configuration and prompts match. Each variant has ten image records, each with five positive finite raw latencies and the correct median (100 timings total). Warmups are recorded as two; the source synchronizes CUDA before/after measurement. No runtime execution can be proven solely from exported metadata. Raw image records have indices rather than names, so identity is reconstructed from sorted upstream input order and corroborated against every caption file.

## Audited HR quality

| Variant | PSNR-Y dB | SSIM-Y | CPU AlexNet LPIPS v0.1 |
|---|---:|---:|---:|
| Original | 24.7343244553 | 0.8173547871 | 0.1925928138 |
| Packed INT8 storage / FP16 compute | 24.7342342377 | 0.8175561765 | 0.1928394377 |

PSNR/SSIM were recomputed locally against manifest-verified HR using scripts/score_predictions.py and the unchanged shared definitions. All PSNR values and aggregate means match exactly. Two packed-INT8 SSIM values (Canon_001 and Canon_004) differ by -1.1102230246251565e-16 locally; this is negligible floating-point reduction variation, not a substantive discrepancy. audit/score_discrepancies.json records both. Prediction hashes all match.

LPIPS uses the unchanged .venv-metrics CPU protocol and exact backbone/calibration weight hashes from the bicubic/SPAN run; all ten HR identity distances are zero. Per-image/summary/environment files are separate under audit/local_lpips; original exported shared_quality/ remains untouched. audit/audited_per_image.json and audited_summary.json combine the locally audited quality.

Original versus packed-INT8 median of image medians: 367.178085 ms versus 404.624700 ms on Tesla T4. Logical model tensor bytes: 2,579,905,470 versus 2,279,724,990. Packed storage is smaller but slower in this run. CUDA timings are not directly comparable to local SPAN MPS timings.

## Refreshed Git and PR review

Two git fetch --prune origin operations were completed during this review, including after the latest group update. No merge, checkout, main modification, teammate edit or push occurred.

- main: 97fe0979801e2fc919a269e29db73f7a6a9a4e79
- pruning: 0b587cb456caea4afd5b6eef19e7e61e8d4628b7
- pruning-2 / PR #1 head: 39dc0715b260a748f0c7bde7289a3a95776cb6e4

PR #1 is open and **not merged**: https://github.com/mary26pz/CAP6411-Team19-FinalProject/pull/1 . Latest commits after eb9809d: ec7eca5 adds LPIPS, ccbc3a0 updates documentation, 39dc071 removes the HR option. API PR metadata, commits, reviews, line comments and discussion are archived in docs/pruning_pr1_latest_review.json. A prior merge_commit_sha field is a proposed/test merge and does not mean the PR merged.

Since eb9809d, updated_osediff.py, updated_test_osediff.py and pruning/feed_forward_pruning.py are byte-identical. Benchmarking now adds PyIQA LPIPS versus the 0% output, removes hr_dir support, and updates one-demo-image results/timings plus author/hardware documentation. Model sizes and demo baseline-agreement PSNR/SSIM remain unchanged; fresh timings differ. For example demo baseline median changed 275.84→256.34 ms. These RTX5060 demo timings are separate from our T4 paired results.

Mary's review asks that report metrics be identified as comparing to unpruned output, and asks for T4 matching or documented hardware differences. Farhan acknowledges this and says he removed the HR flag to use only the unpruned baseline. No approval/merge was inferred from COMMENTED reviews.

### Farhan LPIPS details and actual results

- Reference: saved 0% output, not ground-truth HR. Single demo image 0801_pch_00001.png.
- Input loader: RGB float32 /255, NCHW [0,1].
- pyiqa.create_metric('lpips', CUDA) with pinned pyiqa==0.1.10; config defaults AlexNet, version0.1, pretrained backbone/calibration, eval=True, spatial=False.
- PyIQA LPIPS forward defaults normalize=True and converts [0,1]→[-1,1] internally, then applies v0.1 shift/scale. No missing or double range conversion was found by source inspection. Learned channel weighting, per-layer spatial averaging, then layer summation.
- Actual exported LPIPS-vs-baseline values exist in per-variant JSON and quality CSV: 0%=0; 5%=0.1084766462; 10%=0.1567768157; 20%=0.2588767111. Copies are archived under docs/pruning_sources/<commit>/results/pruning-metrics/.
- Weight SHA256 values are not recorded in his result evidence; exact equivalence to our LPIPS package/weights is not established. His GPU/PyIQA scores versus baseline must not be pooled with our CPU/LPIPS scores versus HR.
- His PSNR/SSIM aggregator uses RGB with a 7x7 box SSIM window/sample covariance, rather than our YCbCr luminance/11x11 Gaussian protocol. The prepared additive notebook keeps his pruning/model implementation unchanged but scores output PNGs against HR using our shared code.

## Compatibility and prepared notebook

Notebook: TEAM/notebooks/osediff_paired_pruning.ipynb. Add-on ZIP: PROJECT/osediff_pruning_addon.zip (47,135 bytes). Exact reviewed pin: 39dc0715b260a748f0c7bde7289a3a95776cb6e4, not floating origin/pruning-2. Sources, hashes and original peer files are archived. No combined compression is implemented.

Farhan's upgraded-requirements targets torch2.7.1/torchvision0.22.1/xformers0.0.31/transformers4.38.2; current paired runtime uses torch2.0.1+cu117/torchvision0.15.2/xformers0.0.20/transformers4.28.1. We do NOT install those upgraded requirements. Source comparison against pinned upstream OSEDiff shows the model adds only the pruning hook; the inference runner adds pruning arguments/import paths. The actual compatibility of his code with the reused environment must be established by the notebook's fail-closed preflight.

Local smoke test passed on synthetic CPU GEGLU using unchanged pinned pruning code under .venv-metrics torch2.5.1: control unchanged; 5/10/20% retained widths 608/576/512 from 640, finite outputs and reduced parameters. This is an operator smoke only, not OSEDiff checkpoint execution or proof of torch2.0.1 compatibility. Actual Colab model smoke remains pending; no pruning inference was launched.

### Minimal Colab steps

1. Use the SAME running Colab session that produced the paired archive; keep /content/OSEDiff, /content/osediff-venv and /content/paired_input_6768afd2 intact. Open the prepared notebook on that runtime. If Colab opens an empty runtime, STOP; copy its cells into a separate copy of the current connected notebook instead of rerunning setup or installing anything.
2. Run the upload/preflight cell and upload only PROJECT/osediff_pruning_addon.zip. It checks archive/source hashes, exact existing environment/package versions, OSEDiff HEAD, known tokenizer patch, model/config/tokenizer hashes, ten pair hashes, GPU and pinned import/operator compatibility. Any mismatch is fatal; save the error and report it rather than switching environments.
3. Run the one-pair 0%/5% smoke cell. It uses the SAME first manifest scene and matching 42/FP16/merged-LoRA/x4/AdaIN/2-warmup/5-measured settings; fresh 0% must match the previous original PNG hash and caption, and 5% must be finite/smaller. Stop on any control mismatch.
4. Only after that passes, run the ten-pair 0/5/10/20% cell, shared HR scoring cell and export cell. All paths use fresh UUID directories, never delete previous results. Output includes all 40 predictions plus smoke predictions, names/prompts/hashes, every latency and per-forward CUDA allocator peak, model/U-Net logical bytes/counts, source/config/environment/asset provenance and shared HR scores. Download the final ZIP. LPIPS can be computed locally using the existing metrics environment after import.

Timing remains OSEDiff model-forward only, including text encoding/VAE/UNet but excluding RAM captions, preprocessing/transfers/loading/saving/quality. CUDA peaks are process allocator values including resident models; logical model bytes exclude the separate caption model. No universal hardware-peak claim. Checkpoint asset bytes remain separate from logical tensor size.

## Full100 expansion — staged, not launched

Separate manifest: manifests/realsr_full100.json. Exactly Canon001–050 and Nikon001–050, all distinct original filename identities. All 200 PNGs were opened/verified, SHA256-frozen, and checked RGB with native LR128x128/HR512x512 and exact4x relationship. The pilot's ten identities/hashes are unchanged. Evidence: results/realsr_full100_manifest_validation.json. Source is the same pinned OSEDiff distribution; no new data download, crop or resize.

Do not reuse results/realsr_pilot10, results/osediff_paired10 or pilot manifests for expanded output. The arbitrary prediction scorer already supports manifests of any size. Before full100 model execution, finish current audit (done), pass the actual current-runtime pruning smoke/control (pending), then explicitly prepare full100 input/export plumbing and new *_full100 output roots. The SPAN pilot evaluator and paired notebooks currently have ten-scene guards and are intentionally not silently repurposed. For full100, update separate runner copies to 100 images and expected timing counts (SPAN3000, OSEDiff500 per variant), keep matched method settings, and archive separate environments/hashes/results. No full100 inference has run.
