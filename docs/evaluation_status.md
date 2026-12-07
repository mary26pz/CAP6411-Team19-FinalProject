# Evaluation standing checklist

Working branch: aisha/evaluation. Local checkpoint a97603b and merges abe11d6 and4c423f0 completed; no push or Overleaf edit. Full100 SPAN/bicubic MPS + LPIPS evaluation and audit completed; Colab has not been launched.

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
- Full100 local SPAN/bicubic/LPIPS is complete. Full100 Colab execution remains pending; its notebook/input bundle are ready.
- Combined compression remains unimplemented.
- Commit/push or report/Overleaf integration only upon later authorization.

## Limitations
- Ten-scene pilot only; do not infer full-benchmark superiority from one metric. LPIPS exact PyIQA equivalence is not established.
- Repeated control variability exists; its precise cause is unproven. Some repeat evidence exists only as reported diagnostics/history outputs.
- Historical retry config was stale; preserve it, use audit's effective provenance. Legacy archives are not automatically adopted as cleaned resumable runs.
- Local resume tests use explicit test-only new-schema metadata on TEMPORARY copies; no cleaned GPU execution claim.
- CUDA allocator peaks and logical tensor footprint are separate; SPAN peak GPU memory remains unavailable. Cross-hardware latency comparisons require care.

Reproduction: docs/pruning_reproduction.md. Current preparation/checksums: results/pruning_paired_preparation_cleaned.json. Quality: results/osediff_pruning_paired10/audit/audited_summary.json. Original protocol/history documents remain available.

## Full100 integration and continuation
- [complete] Fetched origin; PR#1(pruning), PR#2(README/result organization) and PR#3(INT8module) merged. Checkpointed318 reviewed files excluding datasets/weights/environments/caches/debug notebooks, then merged origin/main without conflict.
- [complete] Mary historical quantization results now reside in results/quantization-metrics; active code/notebook references checked, no broken old-root result reference found.
- [complete] origin/combine has no combined implementation beyond pruning merge; no combined PR exists. No combined compression implemented.
- [complete] Full100 continuation notebook/input ZIP prepared and checked for200 image hashes/dimensions, source/bundle checksums and syntax. Five labeled main runs; original_control0 aliases pruned_0 once.
- [complete] SPAN+bicubic100-pair MPS run, separate CPU LPIPS and audit:200PNGs,3000raw timings. Results/realsr_final100 and realsr_final100_lpips remain separate from pilot evidence.
- [pending] Execute Colab continuation on existing assets/environment; preparation/syntax are not execution validation.

## Full100 local final results
- Bicubic27.11275034dB PSNR-Y /0.75550437SSIM-Y /0.45637962LPIPS.
- SPAN27.54182777dB /0.77360427 /0.39145795LPIPS; median of image medians10.168625ms.
- All100pair identities/dimensions and200output hashes/metrics verified;100LPIPSidentity distances0. Pilot artifacts unchanged.
- Full100 continuation available: notebooks/osediff_full100_continuation.ipynb and PROJECT/osediff_full100_input.zip. Run codecells1→5 on existing runtime. Original_control0 is one measured run shared with pruning0baseline; packed/pruned variants separate. No combined method.
- Bundle/variant configuration/syntax checked; Colab execution NOT validated or launched. Follow docs/full100_reproduction.md. New full100 work remains uncommitted after the initial local checkpoint/merge; no push.

- Latest-main follow-up: local merge4c423f0 includes origin/main6fd717a and Mary reusable INT8module. Newly observed origin/combine-3 is identical to main, no combined implementation/PR. New full100 results remain uncommitted and unpushed.

## Narrowed publication checkpoint
- Assigned README environment/data/shared-evaluation/reproduction/references and verified final100SPAN/bicubic results completed; named teammate sections preserved.
- Publication scope: reviewed code, measured results, manifests and reproducibility docs only.
- Independent report drafts, bibliography, contribution statement and GenAI disclosure are kept locally under PROJECT/report_drafts/aisha, outside TEAM, and excluded from all commits/pushes.
- Unpushed history inspected: no report/LaTeX/contribution/disclosure files. Remote aisha/evaluation did not exist before publishing; nothing had been pushed.
- Dataset verification, script/notebook syntax, scale/resume/configuration checks and saved-result audits passed. No repository CI/check command is defined.
- Final100 OSEDiff/combined results remain pending; no waiting on those runs. PR is for teammate review only, with no merge or force-push.
