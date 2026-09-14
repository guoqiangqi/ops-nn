# SwiGLU grouped quant reuse map

| Component | Legacy single axis | Single V2 | Dual axis |
|---|---|---|---|
| Public OpType | `SwigluGroupQuant` | same `SwigluGroupQuant`, Version(2) attrs | `SwigluGroupQuantWithDualAxis` |
| ACLNN | `aclnnSwigluGroupQuant` | `aclnnSwigluGroupQuantV2` | `aclnnSwigluGroupQuantWithDualAxis` |
| Scheduler | frozen `SwigluMxQuantPerf` | `SwigluMxQuantV2Perf` | dual task |
| Stage-1 activation/weight | frozen V1 helpers | `PrepareUAndScale1` | same `PrepareUAndScale1` |
| Route-1 quant | frozen V1 path | V2 FP8/FP4 policy | same V2 route-1 policy |
| Route-2 quant | none | none | grouped column task; short/full rows use compile-time VF policies |
| Tiling data | unchanged V1 layout | key 5000, new V2 layout | independent dual layout |

## Guarantees

- Neither new interface calls the public V1 operator.
- `swiglu_group_quant_base.h` and `swiglu_mx_quant_perf.h` remain byte-identical
  to their baseline Git blobs.
- Calls through the old Torch schema and old ACLNN never receive `alpha`, `bias`,
  `dim` or `interleaved`; their defaults and numerical path remain unchanged.
- Host dispatch uses an internal `dim=-2` schema sentinel for legacy calls. V2
  frontends explicitly pass the only public supported value `dim=-1`.
- Single V2 and dual route 1 use the same V2 preparation and conversion code;
  their exercised outputs are byte-identical for equal inputs.
- Single V2 allocates no `y2`, `mx_scale2` or route-2 reciprocal resources.
- Dual route 2 reuses V2 stage 1. `group_index` is a cumsum vector used only for
  its group boundaries; SwiGLU and route 1 always cover all `T` rows. Its scale
  layout is `[floor(T/64)+G,H,2]` with groups and `[ceil(T/64),H,2]` without.
- Runtime task shape selection is performed in the AICore wrapper; VF mode
  selection uses `if constexpr` and contains no runtime short-row branch.
- FP4 weighted quantization is isolated in `swiglu_group_quant_v2_fp4.h`; it
  preserves FP32 weighted U and does not alter the legacy FP4 helper.
- FP16/BF16 weights are widened to FP32 in new-path VF registers; FP32 weights
  retain the original no-cast path. Legacy weight handling is unchanged.
- Weight dtype is carried in V2-only tiling data and decoded by one universal
  kernel because optional-input dtype is not part of the packaged simplified key.

## R0 evidence

`swiglu_mx_quant_perf.h` baseline/current blob:
`16da1c42021973ad4e943491e6844609bc159c24`.

`swiglu_group_quant_base.h` baseline/current blob:
`7db208c6d980b39f9eea742195250d274addcf83`.

The original r2 plan requested a compile-time LegacyPolicy/V2Policy in one
scheduler. The later explicit freeze requirement made editing that scheduler
impermissible, so the final design shares the numerical stage and route-1 modules
while keeping a separate V2 scheduler. This document does not claim same-source
scheduler reuse.
