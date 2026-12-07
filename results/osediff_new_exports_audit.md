# Audited completed OSEDiff exports

Original ZIPs preserved in PROJECT. Results are independent saved-PNG paired-HR evaluations; no SR inference/benchmarks rerun.

|Cohort|Variant|Pairs|PSNR-Y dB|SSIM-Y|LPIPS|Latency ms|
|---|---|---:|---:|---:|---:|---:|
|full100|original|100|25.152093|0.734128|0.292003|400.183|
|full100|packed_int8|100|25.158935|0.735058|0.291943|426.189|
|full100|pruned5|100|24.883339|0.726645|0.288898|399.634|
|full100|pruned10|100|24.503027|0.717628|0.288616|406.202|
|full100|pruned20|100|24.252318|0.698285|0.308738|395.075|
|full100|combined5|100|24.886605|0.727406|0.288668|424.049|
|full100|combined10|100|24.507327|0.718452|0.288468|423.671|
|full100|combined20|100|24.262784|0.699273|0.308623|417.411|
|pilot10|combined5|10|24.571347|0.811121|0.189129|397.446|
|pilot10|combined10|10|24.271046|0.803830|0.189783|394.957|
|pilot10|combined20|10|23.794032|0.786191|0.204158|390.624|

All800full100PNG identities/compression metadata/prompts/4000raw timings and30combined-pilotPNGs/150raw timings passed structural audit. All exports have the same experiment configuration; combined pilot/full variants record equal initial model-state hashes. No raw prediction/timing/memory record is missing. Model-state hashes were not independently reconstructed, because OSEDiff was not rerun.

Local recomputation uses unchanged shared PSNR-Y/SSIM-Y source and isolated .venv-metrics torch2.5.1/torchvision0.20.1/lpips0.1.4 CPU AlexNet-v0.1, spatial=False, eval mode, RGB[-1,1], no crop/resize. Calibration and trunk SHA256 equal the established SPAN/bicubic protocol; identity distances max0. Original exported LPIPS nulls remain untouched; audited values are separate.

Discrepancy: pruned20 Canon_045_LR4.png local PSNR differs from export by+3.814697265625e-06dB; corresponding full100 mean delta is+3.8146973e-08dB. Other per-image score differences are at floating-point roundoff scale (SSIM at most2.22e-16). Exact cause is not proven; no prediction/hash mismatch was found. Full per-image/aggregate discrepancies are saved beside each original export.

Repeat diagnostic: all30 overlapping combined pilot/full100PNG hashes differ. Mean absolute RGB differences across the ten overlapping scenes are0.085136/0.112535/0.107172uint8 levels for combined5/10/20; maxima5/6/7. Mean overlapping PSNR deltas(full−pilot) are−0.000311/+0.000549/+0.000834dB. Config/prompts/model-state hashes match; exact cause is unproven. No bitwise reproducibility claim or pilot→full substitution. See osediff_pilot_full_pixel_diagnostic.json.

Unavailable: serialized compressed checkpoint disk bytes; total-device peak memory; explicit OSEDiff backend/TF32 flags. Logical tensor footprint and process CUDA allocated/reserved peaks ARE recorded. SPAN standalone memory scope differs from OSEDiff+RAM pipeline scope. These timing/memory comparisons must retain their definitions.

Paths: results/osediff_final100/<variant>/original_export (immutable imported evidence), sibling audit/ (recomputed PSNR/SSIM/LPIPS), results/osediff_combined_pilot10/<variant>/... (separate cohort). Aggregate machine-readable data: osediff_audited_quality_efficiency.csv and osediff_new_exports_final_audit.json. Actual executed local audit/scoring sources are archived in each cohort audit/executed_sources/.

No report changes, commits/pushes, dataset/weight Git additions or cleanup deletions.
