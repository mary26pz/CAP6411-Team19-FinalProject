# Cleaned paired pruning reproduction

## Evidence and current state

The ten-pair 0/5/10/20% pruning pilot completed successfully in the executed history, after documented failed attempts and retries. The cleaned notebook has **not been rerun end-to-end**; cleanup validation did not rerun GPU inference.

Original records remain untouched in PROJECT:
- `osediff_paired_pruning_debug_history.ipynb.ipynb` (actual filename has doubled extension). Markdown cell18 `separator` starts pruning; cells0–17 belong to the earlier original/packed-INT8 experiment.
- `osediff_pruning_paired_20261207_014229_e8b2ba88_retry_2d4700b5.zip`.

The complete archive is safely imported under `results/osediff_pruning_paired10`, excluding __pycache__. Failures/debug logs and successful fixed5 evidence are preserved alongside final outputs; only `audit/` contains additive local analyses. Original export-file SHA256s and both root-record hashes are in `audit/import_record.json`. The archived config has a stale pre-retry output path and inherited INT8 description. These remain unchanged as evidence; `audit/structural_audit.json` records the actual retry root and limitations.

## One execution path

`notebooks/osediff_paired_pruning.ipynb` contains five code cells:
1. Explicit new/resume configuration, upload/checksums, immutable executed-source snapshot and runtime preflight.
2. One-pair0%/5% smoke.
3. Ten-pair0/5/10/20% evaluation.
4. Shared saved-PNG PSNR/SSIM against manifest-verified HR.
5. Export actual runner/source snapshot, config, logs, all predictions/raw measurements.

Use the rebuilt PROJECT/osediff_pruning_addon.zip. Its SHA256 is embedded in the notebook; notebook and bundle checksums are in `results/pruning_paired_preparation_cleaned.json`. The previous add-on/notebook/scripts were preserved under `docs/pruning_cleanup_previous`. No debugging/retry cells are carried into the cleaned notebook.

### New run

Use the existing Colab runtime with `/content/OSEDiff`, `/content/osediff-venv/bin/python` and the existing paired input bundle intact. Open the cleaned notebook attached to that runtime (or copy its cells into a separate notebook copy on the currently connected runtime). If the runtime was reset, stop; this workflow never installs, switches environments or recreates model assets.

Set `MODE='new'`, leave `RUN_ROOT=''`, run the first cell and upload the rebuilt add-on ZIP. A fresh timestamp/UUID root is created. Run smoke → evaluation → scoring → export in order. If a subprocess fails, the actual last60 log lines, including the error traceback, are shown, and the full log remains under the output root. Do not add retry cells or overwrite a partial stage.

### Resume

Set `MODE='resume'` and `RUN_ROOT` to the exact existing **cleaned-format** root printed by its first cell. Use the same rebuilt add-on and unchanged dataset/model assets/environment. Run the cells in order. Preflight runs again under the same existing model Python. Completed stages are reused only when config/protocol, actual root path, immutable source/code snapshots, runner/compatibility hashes, manifest, model assets, exact output names, RGB dimensions, PNG hashes, captions and all raw timing/memory records validate. Completion receipts seal the generated files and associated config/source hashes.

A missing receipt, partial output directory, failed log, mismatched config/source or altered measurement causes a stop. Evidence is left untouched. Start a NEW run to retry; no silent overwrite, automatic deletion, source replacement or legacy-result adoption occurs. The existing historical retry archive predates the cleaned receipt/config format and is audited evidence, not automatically resumable.

Completed scoring is also hash-checked before reuse. Exports use fresh names, never replace an existing archive, omit __pycache__, and contain file inventories for independent checks. New config records both actual_output_path and fresh_output correctly. The runner invoked is the immutable `ROOT/executed/scripts/pruning_paired_runner.py`; the same bytes are saved as `ROOT/pruning_paired_runner_used.py`. Config and metrics record actual code/source hashes rather than relying on the earlier unpatched add-on.

## Successful scale fix and controls

Farhan's source files remain unchanged at commit39dc0715b260a748f0c7bde7289a3a95776cb6e4. The successful executed runner's fix is now in `scripts/merged_scale_compat.py`, applied by the benchmark wrapper only after LoRA merging. Exact plain Linear FFN modules are reclassified in place to accept positional/keyword `scale`, using unchanged F.linear computation. No parameters, storage or logical tensor bytes are replaced. The CPU validation checks numerical equality with ordinary linear and the archived fix for FP32/FP64 and scale0/0.3/1/2, plus parameter identities/pointers/values/bytes. Unmerged use is rejected. Farhan's pruning sources are never patched.

Historical PNG equality is diagnostic only. In the executed record, repeated Canon001 controls were nonidentical: repeat-vs-fresh maximum channel difference5/255, mean absolute difference0.0934423/255, RGB agreement PSNR58.365153dB. Repeat-vs-previous maximum4/255 and agreement58.902781dB. The repeat PNG/metrics are not present in this ZIP, so those repeat statistics are reported from preserved notebook/archive diagnostics, not independently recomputed. Fresh ten-pair0% versus historical original and smoke0% comparisons ARE recomputed from available PNGs in the structural audit. Precise causation is unproven. No claim that a particular GPU algorithm/seed/precision step is the established cause.

Strict input/model/config/prompt checks remain mandatory; use the fresh0% from the same experiment when judging pruning variants. There is no arbitrary historical-image quality threshold.

Protocol stays seed42/FP16/merged-LoRA/x4/process_size512/AdaIN, two warmups/five measured synchronized model forwards per image. Timing includes text encoding/VAE/UNet, excludes RAM captions/preprocessing/transfers/loading/saving/metrics. Raw per-forward allocated/reserved CUDA peaks and latencies are retained. Allocator peaks are not total GPU hardware usage; logical model/U-Net tensor bytes exclude the separate RAM caption model and are distinct from original checkpoint disk bytes. No combined compression.

## Audited completed pilot quality

| Variant | PSNR-Y dB | SSIM-Y | LPIPS ↓ |
|---|---:|---:|---:|
|0%|24.73416710|0.81739641|0.19251663|
|5%|24.56341267|0.81109347|0.18930541|
|10%|24.27350636|0.80330709|0.19021849|
|20%|23.78498096|0.78577237|0.20449556|

Forty manifest-matched RGB512x512 PNG predictions, captions/hashes, source provenance and200 raw measured timings passed audit. Shared PSNR/SSIM was recomputed from saved PNGs locally. Four per-image SSIM values differ from export by at most2.22e-16; PSNR values match. No substantive metric discrepancy. Lower LPIPS at5/10% does not establish general visual superiority; these ten filename-selected scenes are a pilot and PSNR/SSIM also change.

LPIPS was scored separately on CPU in the unchanged `.venv-metrics`, pretrained AlexNet/LPIPSv0.1 eval/spatialFalse, RGB[-1,1], no resize/crop. Actual package versions and calibration/trunk weight SHA256s are recorded under audit/local_lpips/environment.json and exactly match the previous bicubic/SPAN protocol. All ten HR identity distances are0 and all forty scores finite. No exact PyIQA equivalence claim. Results remain additive; original exported shared_quality files are unchanged.

## Validation evidence

- `scripts/validate_pruning_cleanup.py`: scale compatibility plus copied-evidence explicit resume; rejects config/source/prediction/measurement mutation and partial stages; checks actual failure log tail, safe log preservation and export contents.
- `scripts/validate_pruning_variant_returns.py`: new-stage control flow for all four percentages, using an explicit fake subprocess that copies archived evidence; all return dictionaries outside the zero-percent branch and then pass sealed resume checks.
- Results: `results/pruning_cleanup_validation_final.json`, `results/pruning_cleanup_variant_return_validation_final.json`, `results/pruning_paired_preparation_cleaned.json`.
- Copied-evidence fixtures backfill new-schema provenance only in temporary test copies. They do NOT claim the cleaned runner generated those real timings or establish new GPU performance. The actual pilot used the separately archived successful runner.
- Local syntax/ZIP/source/record checks; original execution records and imported evidence hashes unchanged.

No full100 inference, commits, pushes or Overleaf edits. The full100 manifest remains staged separately; rerun the cleaned pilot workflow end-to-end and review it before expanded experiments.

Final source/archive/preservation verification: `results/pruning_cleanup_final_audit.json`.
