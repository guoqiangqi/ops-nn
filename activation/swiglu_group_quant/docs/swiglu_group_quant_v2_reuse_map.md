# SwigluGroupQuantV2 reuse map

| Shared source / function | V1 caller | V2 caller | Reuse form | Evidence |
|---|---|---|---|---|
| `SwigluMxQuantPerf::Process` | `swiglu_group_quant` MX keys | `swiglu_group_quant_v2` mode 1 | One class-template scheduling body with default `LegacyMxPolicy` and explicit `V2MxPolicy` | Source call graph; build/NPU pending |
| `CopyIn` / `CopyOut` helpers | Legacy policy | V2 front/back policy | Same byte-stride helpers when layout and dtype match | Source inspection; build pending |
| FP32 U buffer and inv-scale staging | Legacy policy | V2 policy | Same buffer lifecycle, independently sized by each tiling contract | Host UB record; build pending |
| `VFProcessSwigluMxFp8Quant` | Legacy policy | V2 policy | Candidate shared quant conversion after V2 prepares U/inv-scale | Fixed-U NPU comparison pending |
| V2 activation/U helper | none | mode 1 and mode 4 | One V2 numerical module, used by both V2 task templates | Source call graph; NPU precision pending |
| V2 scale1 helper | none | mode 1 and mode 4 | One V2 scale/Cast policy | Source call graph; fixed-U NPU comparison pending |

The Legacy policy continues to call the original V1 activation/scale helper with
the original arguments. The V1 helper's `1e-4` amax floor and intermediate Cast
behavior are not changed.

## Required answers

- There is one shared single-axis class and one outer `Process` body. V1 uses the
  default `LegacyMxPolicy`; V2 mode 1 explicitly supplies `V2MxPolicy`.
- V2 does not call the public V1 operator. The policy replaces input layout,
  activation/scale preparation, keep/group validation, and tail/padded stores.
- Mode 4 calls the same `PrepareUAndScale1` function and the same candidate
  `VFProcessSwigluMxFp8Quant` function as mode 1. It adds only the 64-row grouped
  column-scale task and its second output stores.
- Mode 1 has no y2/scale2 GM binding and no y2/scale2/reciprocal2 buffer.

## R0 record

The baseline `swiglu_mx_quant_perf.h` Git blob is
`16da1c42021973ad4e943491e6844609bc159c24`. The current shared file SHA-256 is
`e419fec1466ef98357c533ff4e2aa4bc187d59acca13e18c21a7ab820bff120f`.
The protected numerical base remains unchanged with SHA-256
`bcebe6e6b9a6d194813e881c3358d7f4c3a71b6a03e8253aba03879e2abbd80a`.
Source inspection and CPU contract tests are complete. R0 compilation, V1 data/
scale byte comparison, and V1 performance regression are not run because the
local machine has no CANN toolchain and remote source upload is awaiting explicit
authorization.
