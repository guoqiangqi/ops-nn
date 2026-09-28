# v5 950PR recovery evidence

Read REPORT.md for measured results, limits, and the DT replay command.

- Accepted production variant: `single_row_service` (M=1, NZ, no bias).
- Rejected experiments: `cache_service` (all partially cached streams), `row_service` (all M=1, including bias).
- `accepted_validation/`: final package, 20 cases, five bracketed processes; Task CSV and independent audit.
- `rejected_general_credit/`, `rejected_bias_credit/`: complete 57-case measurements for each rejected extension.
- `exploratory_focus/`: initial 7-case repeated package comparison; its candidate was `cache_service`, not the final package.
- `static/`: baseline and solver variants; `DT.jsonl.gz` is DT_9583, `DT9582.jsonl.gz` is the user's DT SKU. All are CPU simulations, not DT timings.
- `direct_sweeps/`: same-input, same-v5-ELF manual tiling experiments; these timings use a different harness from torch_npu.
- `source_snapshots/`, `experiment_scripts/`: original local experiment records. These build scripts reference paths in this PR workspace; they are provenance, not a standalone installer. Portable device replay uses `reproduce.py`, the full repository's frozen benchmark, and matched custom packages.
- `cases20.json`: final acceptance set; `cases57.json`: broader exploratory set for optional replay.
- `fresh_cases.json`: 40 predetermined neighboring cases. Reproduce with `generate_fresh.py /new/path.json`.

CMCT/v5 baselines, older reports and packages are not overwritten. Complete profiler directories and saved reference arrays remain in `/home/s00940320/mxa8w4_pr_recovery_20260919`; the repository retains compact raw Tasks and per-run results. The final package location and its SHA256 are in REPORT.md.
