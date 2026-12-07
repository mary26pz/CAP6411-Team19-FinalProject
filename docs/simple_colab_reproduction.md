> Current status: the user completed the exported runs and all associated
> full100 results are imported and locally audited. Earlier preparation-only
> checks below retain their original scope; they do not claim GPU execution.
> Fresh matching bundle commands: [current reproduction](reproduction.md).

# NEW simple notebook: combined pilot10, then full100

Notebook: `notebooks/osediff_simple_pilot10_full100.ipynb`
Input: `PROJECT/osediff_simple_input.zip` (~39MB).
Default NEW Drive directory:
`/content/drive/MyDrive/CAP6411_Team19/simple_experiments/simple_20261207_v1`

Open the NEW notebook in Colab, select T4, and run Setup A–D. Upload only the new simple input ZIP when Setup B prompts. Compatible existing Python/checkouts/assets under /content are inspected/reused; no old environment is upgraded and no old experiment is migrated. Otherwise a new isolated environment is created from the proven full dependency lock using uv0.13.13/exact Python3.10.22. No fragile catalog URL string check. Model hashes/revisions and complete tokenizer/config files (merges.txt included) are checked; actual selected model Python must load tokenizer/component configs offline before setup is ready.

## Phase1
- Combined5 one-image smoke (Canon001); score against HR, optionally export immediately.
- Combined5 pilot10: inference → its scoring cell → its optional ZIP/download cell.
- Combined10 pilot10: same independent three cells.
- Combined20 pilot10: same independent three cells.

Smoke and pilot cohorts stay separate. Smoke verifies structural FFN widths are reduced, Mary's packing includes all216 expected linears (all32 FFN projections), bytes decrease, finite512×512RGB output, pair identity and HR metric ranges. Packing happens BEFORE applying the scale-accepting subclass, so exact-type eligibility cannot skip pruned layers. All actual widths/packed names/bytes/state hashes are recorded. Sources are Farhan/Mary's unchanged reviewed commit1768444c245a969334c80ff981fba32cc2a0b525 and upstream cdd3b7b04850fa9bb7faf8f2187edd279cc96507. No new compression algorithm.

## Phase2
After all three pilots and their scoring complete: original/fresh0% control, quantization-only, pruning5, pruning10, pruning20, combined5, combined10, combined20. Each inference is ONE cell launching ONE variant. Each has its own scoring cell and independent ZIP/download cell; no waiting for other variants to export. Original establishes full100 prompts/control before other full100 variants. The gates only inspect saved evidence; they do not launch other variants in a loop.

## Protocol and saving
- Same frozen original-named RealSR100 pairs and separate pilot10 manifest; native LR128/HR512 RGB. HR images never resized/cropped. Every hash/dimension verified. Official SD2.1 mirror revision0094d483a120f3f33dafbd187ea4aa60d10de75c and checkpoint SHA256s unchanged.
- FP16, merged LoRA, seed42 reset before captions and every warmup/measured forward, upscale4/process512/AdaIN. PIL LR resize/default and ToPIL/AdaIN output conversion match the working pinned inference code.
- Batch1;2warmups/5measured synchronized CUDA forwards/image. Loading, preprocessing/transfers, RAM captioning, output saving, Drive copying and metrics are excluded. Text encoding/VAE/UNet are included. CUDA allocator peaks include resident OSEDiff/RAM; not total GPU memory. Logical model bytes exclude RAM/activations; checkpoint file bytes are separate original files, not a serialized compressed-model size.
- PNG and all5raw timings/allocator records are saved locally, copied to Drive and rehashed after EACH image. Completion JSON is written last. A completed image is skipped only after config/model/pair identity, filenames/dimensions and file hashes validate. Unsealed partial files are retained under partials and only that image is recomputed. Changed sealed evidence blocks rather than overwriting. One writer per experiment.
- Drive: one experiment.json, code/ and data/ snapshots, per-runtime environment/runtime-source snapshots, then smoke/, pilot10/<variant>/, full100/<variant>/. Each variant has model.json, predictions/, measurements/, complete/, quality/. Models/caches/environments/computation remain temporary under /content.
- Logs are saved locally and copied on process completion/error. Runtime loss can lose an unfinished stdout log; already verified per-image predictions/measurements/completion records remain on Drive.
- Scoring is a SEPARATE cell using unchanged shared saved-PNG HR PSNR-Y/SSIM-Y. LPIPS remains null/pending established local CPU AlexNet-v0.1 scoring. Export includes predictions/raw timings/metrics/receipts, config, environment, actual runtime/code snapshots and completed subprocess logs; excludes weights/environments/caches and image datasets. ZIP is created locally, then hash-verified on Drive before browser download.
- Audited SPAN/bicubic pilot/full100 summaries are included as static references. Never rerun them or relabel pilot results as full100. No cross-hardware speedup claim.
- Conservative storage:831PNGs including smoke+30pilot+800full100 at800KiB each~681MB, plus their independent ZIP copies,41MBinputs, code/snapshots/records/logs and512MiB reserve; plan roughly2GB–2.4GB against the user's5.2GB free. Extra exports/partial attempts add storage; no automatic deletion. Export checks the experiment footprint plus next ZIP against that declared budget.

To resume this SAME notebook's experiment after disconnect, keep the exact experiment name and set MODE=resume in Setup A. Code/data are copied back from Drive to /content and revalidated; compatible environment/weights are reused or recreated with the same pins. There are no config/source migrations; changed identities stop and require an explicitly new experiment name. Old persistent/recovery notebooks/results are never loaded or altered.

## Validation and macOS crash disclosure
- `results/simple_colab_validation_failure.json`: the native subprocess scorer/export check FAILED. Both local attempts aborted in libomp startup with OMP Error179 (shared-memory initialization) / macOS SIGABRT. Exact system/sandbox cause is unproven. No success report was created for that check. Original crash reports remain untouched.
- `results/simple_colab_inprocess_release_validation.json`: separate limited CPU/in-process checks (toy pruning+packing/scale, local-to-Drive-like file copies, new-process completion-only skip, config/corrupt-file rejection, partial preservation, HR identity metrics and independent variant ZIP). Synthetic timing records are explicitly TEST ONLY. This does NOT mark the failed native child-process check as passed.
- Fresh builder preparation reports verify frozen input hashes/dimensions, source/ZIP checksums, syntax and one-variant-per-cell configuration. Historical preparation reports are archived externally. Completed actual exports are audited under `results/osediff_final100/`; any new experiment still requires its smoke test.

No cloud inference, package installation locally, Git push or report changes were performed. Report sources remain private outside TEAM.


## Local evidence cleanup
See [evidence storage](evidence_storage.md). Expanded PNGs/exports and obsolete
recovery materials are preserved outside Git; compact tables and source identities
remain here. The private registry is not a public download location. Active runtime
notebooks and existing upload bundles were preserved.
