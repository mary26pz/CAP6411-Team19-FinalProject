# Full100 integration, local results and Colab continuation

## Git integration

Fetched origin, checkpointed318 reviewed evaluation artifacts as a97603b, then merged origin/main (e812ac0) into aisha/evaluation with merge abe11d6. Both merges completed without conflict. Main then advanced through PR#3; a second local merge4c423f0 included origin/main6fd717a. No push. The checkpoint excludes data, pretrained weights, environments, caches and debugging notebooks; local superseded backups remain ignored under docs/pruning_cleanup_previous.

PR#1(pruning), PR#2(README/result reorganization) and PR#3(reusable INT8 module) are merged. origin/combine=306d66d contains the pruning merge but no combined-method implementation. origin/mary-quantization-module=75d9eb2 adds a reusable quantization module; its function/class AST bodies match our archived Mary's packed method. It was inspected and then included through the authorized latest-main merge; it was not used to implement combined compression. New origin/combine-3 equals current main6fd717a with no extra commits or combined code. No combined-method PR was returned at inspection. Exact hashes are in results/git_integration_full100.json.

Mary historical metrics are now under results/quantization-metrics. Active README/script/notebook references to the moved root-level files were checked; none require repair. Existing historical exported config/path strings are preserved as evidence rather than rewritten. Our per-experiment result subdirectories are unaffected.

## Local full100 completed

Frozen manifest manifests/realsr_full100.json:100 distinct original-named pairs (50Canon/50Nikon), each RGB128x128 LR and512x512 HR, exact4x. No additional resizing/cropping except explicit PIL bicubic baseline enlargement. Original SPAN architecture/loading and shared PSNR/SSIM module unchanged. New script evaluate_span_full100.py preserves the original pilot script and expands only count/manifest/progress/metadata.

Successful command from PROJECT (working MPS outside execution sandbox):

```sh
.venv/bin/python -B team19/scripts/evaluate_span_full100.py --device mps --manifest /Users/aishafathalla/Desktop/Fall26_classes/cv_systems/project/team19/manifests/realsr_full100.json --output /Users/aishafathalla/Desktop/Fall26_classes/cv_systems/project/team19/results/realsr_final100
```

LPIPS command:

```sh
.venv-metrics/bin/python -B team19/scripts/score_predictions.py --manifest team19/manifests/realsr_full100.json --data data/realsr_osediff --prediction bicubic=team19/results/realsr_final100/bicubic --prediction span=team19/results/realsr_final100/span --lpips-only --torch-cache /Users/aishafathalla/Desktop/Fall26_classes/cv_systems/project/.venv-metrics/torch-cache --output team19/results/realsr_final100_lpips
```

|Method|PSNR-Y dB|SSIM-Y|LPIPS ↓|
|---|---:|---:|---:|
|PIL bicubic|27.11275034|0.75550437|0.45637962|
|SPAN|27.54182777|0.77360427|0.39145795|

SPAN median of image medians10.168625ms, batch1 FP32 MPS on AppleM4,5warmups/30measured synchronized forwards per image, existing repeated fusion included. All3000 raw timings retained. 2,236,728 parameters;8,946,912 logical registered parameter/buffer bytes;18,029,841 checkpoint file bytes. Peak GPU memory unavailable.

200 RGB PNGs and all metrics/hashes/dimensions/bicubic calculations/aggregates/timing records were independently audited from saved outputs without a second model run. SPAN PSNR is higher on95/100 and SSIM on98/100 scenes; improvements are not universal. LPIPS uses the same CPU AlexNetv0.1 package/normalization/weights as the pilot, with100identity distances0. No exact PyIQA LPIPS equivalence claim. All pilot evidence remains unchanged and separate.

Original full100 inference records: results/realsr_final100/{environment,per_image,summary}.json and bicubic/span PNG directories. Additive combined quality: audited_per_image.json and audited_summary.json; audit.json. Separate LPIPS evidence: results/realsr_final100_lpips.

## Colab files and exact cells

Notebook: TEAM/notebooks/osediff_full100_continuation.ipynb.
Input ZIP: PROJECT/osediff_full100_input.zip (38,934,556bytes; contains exactly100LR+100HR pairs, source/manifest/shared scoring code/licenses, no pretrained models/environment). Dataset ZIP stays outside Git.

Use the SAME existing paired Colab runtime with /content/OSEDiff and /content/osediff-venv intact. Open the continuation notebook attached to it; if opening a new notebook gives an empty runtime, copy these five code cells into a separate notebook copy on the connected runtime instead. Do not repeat setup or model downloads.

Run five CODE cells in order:
1. **Upload/preflight**: leave MODE='new', RUN_ROOT='' for fresh UUID output. Upload ONLY osediff_full100_input.zip. Bundle/image/source checksums and current existing environment/model-asset compatibility are checked. No installs, checkout changes or environment substitutions.
2. **Smoke**: separately labeled1-scene0%/5% checks with the verified merged-scale compatibility fix. Historical PNG equality remains diagnostic.
3. **Full100 variants**: five main measured runs in fresh subdirectories: pruned_0(original_control0), packed_int8, pruned_5, pruned_10, pruned_20. The original/control alias is one run, not two independent measurements. It establishes all100RAM prompts; packed/pruned runs must match that fresh control. Known10pilot prompts are also checked. Per-image progress streams to notebook and full subprocess logs are retained.
4. **HR scoring**: shared saved-PNG PSNR/SSIM on all100verified HR pairs for all five runs. No old RGB score cell.
5. **Export**: downloads new uniquely named ZIP including500main predictions, separately labeled smoke predictions, every latency/per-forward memory sample, actual executed runner/source snapshots, config/output path, environment/assets, prompt map, logs and scored results. No data/model assets are copied into the output code snapshot.

All main methods use seed42, FP16, mergedLoRA, x4,process_size512,AdaIN,2warmups/5measured synchronized CUDA forwards per image (500timings per main variant). Timing/memory/tensor-byte meanings remain those documented for the pilots. Original/control and pruned methods use pinned Farhan sources at39dc0715b260a748f0c7bde7289a3a95776cb6e4 with pruning0for the original; packed uses Mary's unchanged packing algorithm at pruning0only. No combined compression. CUDA timings are not directly comparable with local MPS latency.

Colab scores PSNR/SSIM. LPIPS for its exported PNGs should be calculated locally with the existing .venv-metrics after import, retaining the established protocol.

## Resume and preservation

For resume set MODE='resume' and the exact previous full100RUN_ROOT in Cell1. Keep its original input extraction; its path is recorded in config. Upload the same verified full100ZIP. Config/schema, code/source snapshots, dataset/assets, completed predictions/hashes/prompts and every raw timing/memory record are validated before reuse. Completed stages are skipped only in explicit resume. Interrupted variants preserve partial-progress JSON/logs/output and stop rather than overwriting; retry with a fresh new run. Prior pilot and Colab output roots are never deleted.

## Validation boundary

results/full100_colab_preparation.json records inputZIP/notebookSHA256. results/full100_configuration_validation.json checks all100pair identities/dimensions, bundle checksums, syntax, all five variant configurations and explicit rejection of partial-stage reuse. Mary's packed-function bodies match both archived executed code and her module branch. A small CPU packed-linear test passed. Configuration probes stopped BEFORE subprocess/model execution.

**The full100 Colab notebook has not been launched or execution-validated.** Syntax, bundle identity checks and CPU/configuration tests do not establish full-model compatibility or successful CUDA execution. The runtime preflight and smoke remain mandatory. No model assets were downloaded again.

This publication checkpoint includes completed full100 local evidence and continuation code. Report drafts remain local-only outside TEAM. Final100 OSEDiff/combined results are pending; no Overleaf edit.
