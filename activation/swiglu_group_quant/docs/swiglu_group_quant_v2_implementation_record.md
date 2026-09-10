# SwigluGroupQuantV2 implementation record

## M0 baseline

- Repository: `D:\Code\ops-nn`
- Branch: `swiglu-group-quant-v2`
- Commit: `7a9a76f61d71d27de1a2895178b24ac20bd896c0`
- Implementation root: `activation/swiglu_group_quant/`
- Handoff: r2, checked by `tools/check_handoff.py` (14 manifest entries matched).
- The three pre-existing untracked V2 test files below
  `activation/swiglu_group/tests/` were inspected read-only during M0 and later
  deleted at the user's explicit request. No content was moved from them. Tests
  created by this implementation remain under `activation/swiglu_group_quant/tests/`.
- Local Python does not provide PyTorch. The handoff's nine pure design checks passed;
  `swiglu_group_quant_v2_reference_stage1.py` was not run because importing `torch`
  failed. This is not an operator validation result.

### Source and build facts

- V1 Host registration is generated from `swiglu_group_quant_def.cpp` with
  `ACLNNTYPE aclnn`.
- `add_modules_sources` accepts parallel `OPTYPE` / `ACLNNTYPE` lists and scans
  both infer-shape and tiling sources once.
- `add_kernel_sources` derives one OpType from the directory binary JSON and caches
  it by directory and compute unit. A second call in this directory would therefore
  still bind to `SwigluGroupQuant`, even if its `KERNEL_SRC` named the V2 file.
- V2 instead relies on its OpDef `opFile.value=swiglu_group_quant_v2`, whose stem
  matches the kernel source. The generated op info therefore binds the V2 source by
  its existing default rule. Only the non-default compile settings are appended in
  the operator-local `op_kernel/CMakeLists.txt`; shared `cmake/func.cmake` is unchanged.
- The binary build loop accepts only the canonical
  `swiglu_group_quant_binary.json` for this directory. An independently named V2
  binary JSON would be ignored, so no such misleading file is retained.
- V1 MX scheduling is implemented by `SwigluMxQuantPerf`; its baseline SHA-256 is
  `3fad258b10c0000dbf378d248df7d322c87823b094c9059b7da564929d6cbca9`.
- V1 numerical helpers remain in `swiglu_group_quant_base.h`; baseline SHA-256 is
  `bcebe6e6b9a6d194813e881c3358d7f4c3a71b6a03e8253aba03879e2abbd80a`.
- V1 `SwigluGroupQuantTilingData`, three-output kernel ABI, public schema and
  defaults are protected and are not extended for V2.

## R0 evidence

- Baseline Git blob for `swiglu_mx_quant_perf.h`:
  `16da1c42021973ad4e943491e6844609bc159c24`.
- Current shared source SHA-256:
  `e419fec1466ef98357c533ff4e2aa4bc187d59acca13e18c21a7ab820bff120f`.
- `swiglu_group_quant_base.h` remains byte-for-byte unchanged in the working tree;
  its local SHA-256 is
  `bcebe6e6b9a6d194813e881c3358d7f4c3a71b6a03e8253aba03879e2abbd80a`.
- The default fifth template parameter is `LegacyMxPolicy`; the old four-parameter
  V1 instantiations therefore remain valid. Legacy preserves the original A/B queue
  allocation order and calls the old prepare/quant helpers with the old arguments.
- R0 compilation and NPU V1 output/scale/performance regression are **not run**;
  local Windows has no CANN toolchain. This source evidence must not be read as an
  NPU regression pass.

## P01-P09 status

The items below are implementation decisions from the r2 detailed design, not
requirements confirmed by the original author.

All nine entries remain **unconfirmed** author requirements. The table records only
the r2 construction choice implemented here.

| Item | Construction choice (status: unconfirmed / pending validation) |
|---|---|
| P01 | V2 exposes quant modes 1 and 4 only. |
| P02 | Canonical view is `[T, 2H]`; output is `[keep, H]`. |
| P03 | B16 activation boundaries and FP32 weighted U are retained. |
| P04 | Grouped physical scale2 layout includes the documented holes. |
| P05 | `output_origin=True` is rejected; the fifth output is `[0]`. |
| P06 | No-group static graph shape is supported; dynamic keep remains unverified. |
| P07 | Initial kernel registration is FP16/BF16 to E4M3FN only. |
| P08 | Public `dst_type=36` is explicitly mapped to E4M3FN. |
| P09 | Attributes must be finite; the core consumes contiguous canonical tensors. |

## Interface and parameter mapping

The independent `SwigluGroupQuantV2` contract is
`x, weight?, group_index?, scale? -> y1, mx_scale1, y2, mx_scale2, y_origin`.
The eleven attributes retain the documented order. `dst_type=36` is explicitly
mapped to E4M3FN; `dst_type_max` is validated finite but does not replace the
E4M3 maximum 448. `scale` must be absent. `output_origin=true` is rejected and the
fifth output is a typed `[0]` placeholder. Mode 1 does not allocate or execute any
second-path resource. Mode 4 shares `PrepareUAndScale1` and the old candidate FP8
conversion helper with mode 1, then runs the new group-local 32-row column path.

Grouped eager execution synchronously validates counts and allocates exact `keep`.
Grouped Meta/Fake raises an explicit error because output shape depends on device
data; no fake `keep=T` fallback is used. No V1 backward registration is attached.

## Actual V2 UB plan

The functional tile is 64 rows by 128 columns. Tail columns are zero padded in UB.
The mode-1 shared scheduler keeps the inherited depth-2 A/B/Y queues. The mode-4
task uses depth 1: with simultaneous raw interleaved staging, A/B, two FP8 outputs,
and FP32 U, depth 2 would not fit the worst-case budget. Every value below includes
the 32-byte alignments mirrored by the pure CPU contract test.

| Buffer | mode 1 worst case (interleaved + weight) | mode 4 worst case (interleaved + weight) |
|---|---:|---:|
| A/B input queues | 65,536 | 32,768 |
| interleaved raw queue | 65,536 | 32,768 |
| FP32 U | 32,768 | 32,768 |
| FP8 output queues | 16,384 | 16,384 |
| scale1 queue | 640 | 320 |
| reciprocal1 | 4,096 | 4,096 |
| scale2 queue | 0 | 256 |
| reciprocal2 | 0 | 1,024 |
| FP32 weight queue | 512 | 256 |
| safety guard | 8,192 | 8,192 |
| **total** | **193,664** | **128,832** |

The Host compares this total with the UB size returned by the platform. Mode 1's
scale2/reciprocal2 entries are exactly zero. There is no group UB queue in the V2
kernel: group counts are read from GM during the preflight/task loop, so none is
claimed in the budget.

## Files and registration

- Thin independent contract: `op_host/swiglu_group_quant_v2_def.cpp`,
  `op_graph/swiglu_group_quant_v2_proto.h`, contract, infer-shape, and V2 tiling.
- Shared single-axis: `swiglu_mx_quant_perf.h` plus default Legacy and explicit V2
  policies; only one outer `Process` loop exists.
- New dual-axis template and thin five-output kernel entry under `op_kernel/`.
- One Host `add_modules_sources` call contains both OpTypes. V2's OpDef explicitly
  binds `opFile.value=swiglu_group_quant_v2`; the operator-local CMake adds its
  `auto_sync=false`, simplified-key, implementation-mode, and warning options.
  The V1 `add_kernel_sources` call and all shared CMake helpers remain unchanged.
- Automatic ACLNN generation is selected. No hand-written same-name L2 symbol was
  added. Torch eager/schema/Meta, public export, and GE converter were added.
- Original §1.2.1.3 Golden is preserved verbatim in
  `tests/assets/swiglu_group_quant_v2_golden_original.md`; its extracted code block
  SHA-256 is `919a9a348186b068a9a416c9241694fe8382378d4da8e34600726bc6dc384adb`.

## Commands actually executed

```text
python tools/check_handoff.py ...                         # 14 entries passed
python swiglu_group_quant_v2_design_checks.py             # 9 passed
python tests/assets/test_swiglu_group_quant_v2_contract.py # 8 passed
python -m compileall -q ...                               # passed
clang-format --dry-run --Werror ...                       # passed
pre-commit run <non-OAT hooks individually>               # passed
python -m oat ...                                         # 18 source files, 0 issues
git diff --check                                          # passed (line-ending warnings only)
```

The Torch-backed stage-1 reference was attempted but not run because `torch` is not
installed. A5-234 connectivity and an exact-match clean source baseline were found,
but uploading this change set for an isolated `/dev/shm` build was denied pending
explicit user authorization; no source was uploaded and no build ran.

## Validation status

### M0-M6 delivery state

| Milestone | Implemented state | Verification state |
|---|---|---|
| M0 | Local commit/files/build route audited; read-only JSON report was generated and inspected | Complete; extracted handoff directory subsequently removed per user request |
| M1 | Canonical geometry, count validation, physical scale layouts, original Golden archive, CPU model | CPU checks passed; torch reference unavailable |
| M2 | Independent OpDef/REG_OP/infer/tiling/kernel ABI, explicit `opFile.value` kernel binding, generated ACLNN route, Torch and GE skeleton | Source checks passed; CANN build pending |
| M3 | Legacy-first policy extraction and V2 mode-1 policy on the same `SwigluMxQuantPerf` loop | Source reuse proven; V1/NPU and fixed-U checks pending |
| M4 | One 64x128 dual-axis task template, common stage-1/route-1 helper, group-hole ownership | CPU address/UB checks passed; NPU precision pending |
| M5 | FP16/BF16, arbitrary supported dim canonicalization, interleaved/front-back, eager exact keep, explicit grouped-Meta rejection | Host/Torch/graph execution pending |
| M6 | No performance tuning attempted before correctness evidence | Performance not run |

- Pure CPU contract/address/UB checks: **8 passed**.
- Handoff design checks: **9 passed**.
- Formatting, JSON, Python lint/format, secret, spelling, and OAT checks: **passed**.
- CANN Host build: **not run**.
- AscendC build: **not run**.
- Generated ACLNN symbol inspection: **not run** (source scan finds no handwritten
  duplicate; generated artifact does not yet exist).
- V1 NPU regression: **not run**.
- Fixed-U V2 quant-helper comparison: **not run**; direct helper reuse remains
  conditional on this device result.
- V2 NPU precision: **not run**.
- Torch eager/Meta import: **not run** (`torch` unavailable locally).
- Graph execution: **not run**.
- Performance: **not run**.
- Static binary packaging: **not configured or run**; the current per-directory
  build loop cannot consume a second independently named binary JSON. Dynamic
  source packaging remains the selected route unless that shared mechanism is
  explicitly extended in a later change.
