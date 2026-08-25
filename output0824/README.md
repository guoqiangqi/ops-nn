# ApplyCamePart3 third-party precision validation (2026-08-24)

## Formal result

- Cases: 108/108 exact match, 108 unique cases.
- Release binary match: 108/108.
- Strict A100 cross-check: four real third-party outputs and L1 criteria on all
  108 cases.
- Precision: 97 PASS, 11 FAIL, 0 skipped; pass rate 89.81%.
- Result audit is intentionally `audit_pass: false` because 11 precision cases
  failed; there was no infrastructure failure.
- The tested package was rebuilt from the current source and installed into the
  isolated vendor directory `vendor_iso/vendors/custom_nn`.

See `precision_108_result.csv`, `precision_108_audit.json`, and
`02_precision/failed_cases.csv` for the complete result and per-output failure
metrics.

## Reusable A100 baseline

- Capture: 108 PASS, 0 FAIL.
- Hardware: NVIDIA A100-PCIE-40GB through `gpu-20102`.
- Strict implementation: `torch.compile(fullgraph=True, dynamic=True,
  backend="inductor")`, with eager fallback disabled.
- Saved tensor data: 1,299,626,360 input bytes and 549,070,352 A100 output
  bytes, plus `.npy` headers and metadata (about 1.8 GiB on disk).
- Archive audit: 108/108 unique cases, no missing, extra, duplicate, or corrupt
  files.
- Inputs are frozen in `a100_reuse/frozen_108.csv`; offline replay loads these
  files directly instead of regenerating random data.
- A BF16 offline replay smoke passed all four outputs after the A100 SSH tunnel
  was closed.

The archive manifest binds the original cases, strict plugin, frozen case file,
and replay hook by SHA-256. See `a100_reuse/README.md` for reuse and integrity
audit commands.

From the repository root, rerun the complete comparison without A100 access:

```bash
bash output0824/harness/run_precision_108_replay.sh
```
