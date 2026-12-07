# Independent review package and follow-up feasibility

## Scope
Only newly created evaluation scripts, manifest, documentation/source archives/licenses, metric-validation evidence, the full ten-pair run, and one-pair validation are included. Paths are relative to TEAM. `docs/git_status_short.txt` is an exact `git status --short` snapshot taken before packaging. No environment, dataset, model checkpoint, unrelated teammate file or notebook is included. The original datasets and checkpoint remain external and are needed to rerun inference or the data-dependent audit. Prediction-only inspection is possible from the ZIP.

## Isolated LPIPS environment (inspection only)
A separate Python 3.11 environment without system-site-packages can use a mutually compatible stable pair: torch 2.5.1 and torchvision 0.20.1, with lpips 0.1.4. The official PyTorch previous-versions page explicitly pairs these versions for macOS. PyPI metadata confirms torchvision requires torch==2.5.1; LPIPS requires torch>=0.4.0 and torchvision>=0.2.1, plus numpy/scipy/tqdm. Both torch and torchvision have CPython 3.11 macOS ARM64 wheels; LPIPS is a universal Python wheel. A conservative separate stack can pin numpy 1.26.4 and Pillow 10.4.0, with compatible scipy/tqdm resolved and reviewed in that environment. These are candidate pins, not an executed or fully resolved environment.

Sources:
- https://pytorch.org/get-started/previous-versions/#v251
- https://pypi.org/pypi/torch/2.5.1/json
- https://pypi.org/pypi/torchvision/0.20.1/json
- https://pypi.org/pypi/lpips/0.1.4/json
- https://github.com/richzhang/PerceptualSimilarity

Use saved RGB PNG predictions and the exact manifest HR files; do not rerun SPAN. AlexNet LPIPS version 0.1 with pretrained trunk/calibration weights, eval mode, spatial=False, RGB input scaled to [-1,1], one scalar per pair followed by arithmetic mean, is a suitable explicit candidate protocol. Record actual installed versions and weight hashes and validate identity/self-distance before use. CPU scoring is sufficient and avoids requiring MPS. This is not yet a demonstrated numerical reproduction of PyIQA LPIPS; verify normalization/weights/aggregation against its pinned implementation if claiming exact OSEDiff equivalence. Pretrained AlexNet weights will be required unless already cached. No environment was created, no install or weight download was performed, and existing SPAN packages were not changed.

## OSEDiff Colab readiness (read-only notebook inspection)
Inspected `notebooks/osediff_baseline.ipynb` and `notebooks/osediff_quantization.ipynb` on aisha/evaluation, plus the pruning notebook via `git show origin/pruning-2:notebooks/osediff_pruning.ipynb` without checkout or modification.

Baseline notebook:
- Cell 10 passes a directory to upstream test_osediff.py (-i/-o); the runner supports sorted PNG directory input and keeps basenames. A dedicated directory containing only the ten manifest LR files can be used.
- It currently clones unpinned upstream main; pin cdd3b7b04850fa9bb7faf8f2187edd279cc96507 for the evaluated source. Record model hashes, resolved environment, seed, precision, upscale, process_size and alignment choice.
- Our LR 128x128 inputs satisfy upstream process_size=512 / upscale=4. Outputs should be 512x512, with no extra tiny-input enlargement or multiple-of-eight loss. The upstream model path still includes its documented x4 interpolation and default AdaIN color correction; record these rather than silently matching SPAN preprocessing.
- Cell 12 previews only 0801_pch_00001.png; cell 13 archives only that one input and one output renamed original.png/osediff_enhanced.png. As written it does NOT export ten identity-preserving predictions. Change those cells in a separately authorized copy to export all ten RGB PNGs under their original manifest names, with metadata, and assert exact filenames/dimensions/hashes.

Quantization notebook:
- Cell 12 INPUT_PATH accepts a directory; set it to the ten-file manifest LR directory and HR_DIR to paired references. Verify hashes before inference.
- Cell 16 checks exact output name set and x4 dimensions; cell 24 archives all result files. It can export predictions for shared scoring. Avoid its existing overwrite/delete behavior by using a fresh ROOT for each review run.
- Cell 21 uses RGB scikit-image PSNR/SSIM, which differs from our pinned luminance protocol. Do not mix those scores with this evaluation. Import `scripts/evaluation_metrics.py` to score saved predictions against matching HR, or export and score locally. The current evaluate_span.py CLI runs SPAN/bicubic, not arbitrary OSEDiff predictions; a small manifest-driven adapter is still needed around the shared metric function.

Pruning-2 notebook:
- Input/output paths are directory-based, but previews hardcode one demo filename and HR_DIR is None by default. It similarly needs manifest-only inputs, paired HR configuration and full prediction export for comparison. No merge or teammate file edit was performed.

Colab still requires a functioning CUDA runtime, checkpoints/tokenizer and dependency/model setup. Static inspection establishes feasibility, not a completed ten-pair OSEDiff run. No notebook cells or OSEDiff models were launched.
