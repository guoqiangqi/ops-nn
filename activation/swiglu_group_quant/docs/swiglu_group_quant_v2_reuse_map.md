# SwigluGroupQuantV2 reuse map

| Shared source / function | V1 caller | V2 caller | Evidence |
|---|---|---|---|
| `SwigluMxQuantPerf::Process` | MX keys through default `LegacyMxPolicy` | mode 1 through explicit `V2MxPolicy` | One scheduler/row-column loop in source; V1 and V2 packages compile |
| V1 activation/scale helpers | Legacy policy only | none | V1 floor and Cast sequence remain isolated |
| `PrepareUAndScale1` | none | mode 1 and mode 5 | Same V2 stage-1 helper; cross-mode route-1 outputs are bit-exact |
| `VFProcessSwigluMxFp8Quant` | Legacy policy | V2 mode 1 and mode 5 | Shared route-1 conversion; generalized aligned/tail matrices are bit-exact |
| `CopyIn` / `CopyOut` helpers | Legacy scheduler | V2 policy/task | Same byte-stride primitives; V2 adds explicit tail padding policy |
| FP32 U and reciprocal1 lifecycle | Legacy scheduler | V2 policy | Shared scheduler lifecycle, sized by each tiling contract |
| V2 grouped scale2/quant VF | none | mode 5 only | New column-group task; valid values and padding write policy match the grouped NPU primitive |

## Structural guarantees

- V2 does not call the public V1 operator.
- Mode 1 uses the same `SwigluMxQuantPerf` class and outer `Process` body as V1;
  it is not a renamed copy.
- V1's four-template-argument instantiations still select `LegacyMxPolicy` by
  default. V1 public API/defaults, numerical path, TilingData layout and kernel ABI
  are unchanged.
- Mode 5 calls the same V2 stage-1 and route-1 conversion used by mode 1, then adds
  only the grouped column route.
- Mode 1 has no y2/scale2 GM binding and no y2/scale2/reciprocal2 allocation.
- Route 2 retains reciprocal values in registers; the former reciprocal2 UB buffer
  was removed after A5 pipeline debugging.
- V2 clears the bytes that an unpadded tail DMA may write past `validCols` before
  either route reduces amax. A route-2 slab with at most 32 rows quantizes its
  real half immediately and writes zero to the absent scale-pair lane.

## R0 record

Baseline `swiglu_mx_quant_perf.h` blob:
`16da1c42021973ad4e943491e6844609bc159c24`.
Current blob: `a14e83d9cce0576b40cdf0e01de65c67b069eb6c`.

The current V1 package compiles on ascend950. A binary-to-binary V1 numerical and
performance comparison against the pre-R0 implementation has not been run and is
still tracked separately.
