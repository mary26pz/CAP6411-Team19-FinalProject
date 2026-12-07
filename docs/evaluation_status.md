# Evaluation standing checklist

Working branch: aisha/evaluation. No commits, pushes or Overleaf edits. Full100 inference has not started.

## Completed evidence
- Separate PROJECT/TEAM/SPAN Git boundaries and existing environment inspected; SPAN checkout and teammates original files preserved.
- OSEDiff-distributed RealSR100 pairs verified, native LR128x128/HR512x512. Frozen pilot selects Canon001–005/Nikon001–005 by filename. Separate full100 manifest/hash/dimension validation exists; pilot evidence remains separate.
- Paired SPAN/bicubic ten-scene evaluation and unchanged lightweight pinned PSNR/SSIM definitions, all predictions/raw timings/audits preserved.
- Isolated .venv-metrics LPIPS CPU AlexNetv0.1 protocol completed for bicubic/SPAN, original/packed OSEDiff and pruning0/5/10/20%. Original SPAN environment unchanged.
- Original/packed OSEDiff external ten-pair evidence imported/audited under results/osediff_paired10.
- Pruning pilot successfully completed in executed history after documented failed attempts/retries. Original root history filename is osediff_paired_pruning_debug_history.ipynb.ipynb; root ZIP preserved. Safely imported results/osediff_pruning_paired10 includes failures and successful outputs;40 predictions/200 raw timings audited.
- Actual archived patched runner and Farhan source hashes checked; stale historical config path/method description flagged without modifying the evidence.
- Cleaned notebook is one path: preflight→smoke→ten-pair evaluation→shared scoring→export. Wrapper-only merged-scale fix preserves numerical linear behavior, parameter identities/storage/bytes; Farhan sources unchanged.
- Explicit new/resume supports only sealed validated completed stages. Partial/failed runs/logs preserved; no silent retry/overwrite. Subprocess failures show actual error tail. Exports snapshot actual executed code and actual output path.
- Historical/repeated-control hashes are diagnostics; observed variability documented without claiming precise cause.
- Syntax, numerical compatibility, resume/corruption tests on copied evidence, unconditional return behavior, subprocess-error logging and ZIP inventories validated without GPU inference. Rebuilt add-on checksum embedded in notebook.

## Current pruning quality (HR references, ten-scene means)
|Variant|PSNR-Y dB|SSIM-Y|LPIPS|
|---|---:|---:|---:|
|0%|24.73416710|0.81739641|0.19251663|
|5%|24.56341267|0.81109347|0.18930541|
|10%|24.27350636|0.80330709|0.19021849|
|20%|23.78498096|0.78577237|0.20449556|

## Pending work
- Rerun the CLEANED notebook end-to-end in the existing Colab runtime. The pilot ran successfully, but cleanup itself has not received a fresh GPU end-to-end run.
- Inspect new fresh-control diagnostics and audited pilot before further experiments.
- Full100 runner/bundle expansion and model runs remain pending; no expanded inference authorized in this task.
- Combined compression remains unimplemented.
- Commit/push or report/Overleaf integration only upon later authorization.

## Limitations
- Ten-scene pilot only; do not infer full-benchmark superiority from one metric. LPIPS exact PyIQA equivalence is not established.
- Repeated control variability exists; its precise cause is unproven. Some repeat evidence exists only as reported diagnostics/history outputs.
- Historical retry config was stale; preserve it, use audit's effective provenance. Legacy archives are not automatically adopted as cleaned resumable runs.
- Local resume tests use explicit test-only new-schema metadata on TEMPORARY copies; no cleaned GPU execution claim.
- CUDA allocator peaks and logical tensor footprint are separate; SPAN peak GPU memory remains unavailable. Cross-hardware latency comparisons require care.

Reproduction: docs/pruning_reproduction.md. Current preparation/checksums: results/pruning_paired_preparation_cleaned.json. Quality: results/osediff_pruning_paired10/audit/audited_summary.json. Original protocol/history documents remain available.
