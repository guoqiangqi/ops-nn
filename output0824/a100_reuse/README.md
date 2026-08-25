# ApplyCamePart3 A100 reusable baseline

This directory stores the seeded inputs and strict A100 outputs for the 108
ApplyCamePart3 third-party precision cases captured on 2026-08-24.

## Contents

- `cases/<testcase_name>/inputs/`: the generated inputs used for the capture.
- `cases/<testcase_name>/outputs/`: four outputs returned by the A100 plugin.
- `cases/<testcase_name>/meta.json`: dtype, shape, byte count, provider timing,
  raw tensor SHA-256, and `.npy` file SHA-256.
- `index.csv`: one row per reusable case.
- `frozen_108.csv`: TTK case file wired to the archived input `.npy` files.
- `archive_manifest.json`: archive-wide completeness and integrity audit.
- `a100_capture_result.csv`: TTK result from the A100-only capture pass.

The capture uses case file
`../harness/ttk_apply_came_part3_precision_108.csv`, provider `torch`, seed
`20260821`, and the strict plugin in
`../harness/apply_came_part3_xpu_plugin.py`. The strict path requires
`torch.compile(fullgraph=True, dynamic=True, backend="inductor")` and does not
allow eager fallback.

## Offline reuse

From the repository root, run:

```bash
bash output0824/harness/run_precision_108_replay.sh
```

This loads the archived inputs directly, performs the NPU release-binary
comparison against the stored A100 outputs, and does not connect to the A100
service or regenerate random inputs. By default it uses the
isolated vendor package under `output0824/vendor_iso/vendors/custom_nn`. To
test a different installed package, override it explicitly:

```bash
VENDOR_ROOT=/absolute/path/to/vendors/custom_nn \
  bash output0824/harness/run_precision_108_replay.sh /tmp/replay_result.csv
```

Replay is fail-closed: every loaded non-optional input must match the recorded
dtype, shape, and raw-data SHA-256. If an input hash drifts, recapture the
baseline instead of bypassing the check.

## Integrity audit

To recheck every archived file:

```bash
python3 output0824/harness/audit_a100_archive.py \
  --archive output0824/a100_reuse \
  --cases output0824/harness/ttk_apply_came_part3_precision_108.csv \
  --plugin output0824/harness/apply_came_part3_xpu_plugin.py \
  --expected 108 \
  --json-output output0824/a100_reuse/archive_manifest.json \
  --index-output output0824/a100_reuse/index.csv
```

An archive is reusable only when `archive_manifest.json` contains
`"audit_pass": true` and reports 108 unique cases with no missing, extra, or
corrupt files.
