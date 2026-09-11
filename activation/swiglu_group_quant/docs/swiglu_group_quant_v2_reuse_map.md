# SwigluGroupQuantV2 reuse map

| Shared source / function | V1 caller | V2 caller | Evidence |
|---|---|---|---|
| scheduler / row-column loop | unchanged `SwigluMxQuantPerf` | independent `SwigluMxQuantV2Perf` | V1 source is frozen byte-for-byte; V2 owns its contract-specific scheduler |
| V1 activation/scale helpers | unchanged V1 scheduler | none | V1 floor and Cast sequence remain isolated |
| `PrepareUAndScale1` | none | mode 1 and mode 5 | Same V2 stage-1 helper; cross-mode route-1 outputs are bit-exact |
| `VFProcessSwigluMxFp8Quant` | V1 scheduler | V2 mode 1 and mode 5 | Reused low-level conversion helper; generalized aligned/tail matrices are bit-exact |
| `CopyIn` / `CopyOut` helpers | Legacy scheduler | V2 policy/task | Same low-level byte-stride primitives; V2 adds explicit tail padding policy |
| V2 grouped scale2/quant VF | none | mode 5 only | New column-group task; valid values and padding write policy match the grouped NPU primitive |

## Structural guarantees

- V2 does not call the public V1 operator.
- Mode 1 uses the V2-owned `SwigluMxQuantV2Perf`. This intentionally gives up
  same-source scheduler reuse so that the two legacy files requested by the user
  remain exact copies of their pre-V2 blobs.
- V1 public API/defaults, scheduler source, numerical path, TilingData layout and
  kernel ABI are unchanged.
- Mode 5 calls the same V2 stage-1 and route-1 conversion used by mode 1, then adds
  only the grouped column route.
- Mode 1 has no y2/scale2 GM binding and no y2/scale2/reciprocal2 allocation.
- Route 2 retains reciprocal values in registers; the former reciprocal2 UB buffer
  was removed after A5 pipeline debugging.
- V2 clears the bytes that an unpadded tail DMA may write past `validCols` before
  either route reduces amax. A route-2 slab with at most 32 rows quantizes its
  real half immediately and writes zero to the absent scale-pair lane.

## R0 record

Baseline and current `swiglu_mx_quant_perf.h` blob:
`16da1c42021973ad4e943491e6844609bc159c24`.

Baseline and current `swiglu_group_quant_base.h` blob:
`7db208c6d980b39f9eea742195250d274addcf83`.

The V1-frozen package compiles on ascend950. A binary-to-binary V1 numerical and
performance comparison against the pre-R0 implementation has not been run and is
still tracked separately.
