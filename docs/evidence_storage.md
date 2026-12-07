# Evidence available in this repository and private archives

The repository retains frozen pilot10/full100 manifests, saved-prediction SHA256,
per-image audited PSNR-Y/SSIM-Y/LPIPS, all raw forward timings, completion/config
identities, environments, compression metadata, discrepancy diagnostics and distinct
executed-source/license snapshots. Consolidated CSV/JSON/Markdown offer exact,
machine-readable and readable views of the same comparison; they are intentional.

`results/artifact_index.json` maps compact cases and historical paths to private
archive IDs. The local registry at `../evidence_archive/local_registry.json` maps
IDs to owner-provided copies. Alternatively set `TEAM19_EVIDENCE_REGISTRY` to your
local registry. No resolver downloads anything or implies public archive access.

Repository-only inspection can verify arithmetic aggregates, timing medians,
model-byte reductions, metadata and source identities. Independent pixel rescoring
also needs the original exported predictions (private owner-provided archives),
public frozen dataset and recorded LPIPS weights. Full archive verification:

```sh
# From TEAM, after obtaining private archives and the local registry:
../.venv/bin/python -B scripts/verify_compact_evidence.py
../.venv/bin/python -B scripts/import_simple_exports.py --report-root ../evaluation_runs/fresh_import_audit
../.venv/bin/python -B scripts/audit_span_full100.py
../.venv-metrics/bin/python -B scripts/score_imported_osediff.py --output ../evaluation_runs/fresh_quality_audit
```

Fresh output paths are required. `scripts/evidence_paths.py --case full100/original`
resolves a private export; `--path results/realsr_final100/span` resolves an archived
prediction directory. Generic scoring commands are in [reproduction.md](reproduction.md).

Preserved external archives include `cleanup_20261207_v1`,
`span_t4_import_20261207_v1`, `publication_cleanup_20261207_v1` and
`final_housekeeping_20261207_v1`. Original export ZIPs remain outside TEAM. Moves
are SHA256-verified with local manifests; historical preparation/housekeeping
reports and previous edited-file versions remain externally preserved. Private
report sources are outside Git. Tracked cleanup removals require explicit review;
`.gitignore` does not remove already-tracked files or old Git history.

The current workflow keeps only datasets/code/config/predictions/timings/logs/metrics
and receipts on Drive, with model assets/caches/environment temporary under `/content`.
Working instructions: [reproduction.md](reproduction.md). Teammate files and active
source snapshots, including `docs/persistent_sources`, are retained unchanged.
