# DynamicGRUV2HiddenV2 Design Notes

> Target platform: Atlas A2/A3 (`arch22`, DAV_2201, 192KB UB per core, AIC=24 / AIV=48)
> Operator: `DynamicGruV2HiddenV2` (open-source AscendC implementation of the legacy `DynamicGRUV2Hidden`,
> adding the FLOAT32 hidden path)
> Public aclnn API: `aclnnDynamicGRUV2HiddenV2`

## 1. Operator Classification

The operator is a "MatMul + element-wise gating" hybrid: each time step performs a small
`[B, H] × [H, 3H]` matmul, followed by sigmoid/tanh and the element-wise update
`h = n + z*(h_prev - n)`. Arithmetic intensity is low while memory traffic is high, and the time dimension (T)
is strictly sequential, so **batch is the only parallel dimension**.

## 2. Multi-core Partitioning

- Partition dimension: **batch (B)**. `T` has a cross-step dependency (`h_t` depends on `h_{t-1}`) and cannot be
  parallelized.
- Each AI Core handles `rowsPerCore = ceil(B / L)` rows, `L = min(B, AIV_num)` (AIV=48 on 910_93).
- Cores: `L` AIV blocks; kernel type is `KERNEL_TYPE_AIV_ONLY` with `SetBlockDim(usedCoreNum)`.
- Load balance: only the last block may have a tail (`curRows = B - rowStart`).
- Tiling key: a single kernel with no key branches, fixed to `0` (consistent with the compiled `..._0` binary).

## 3. UB Partitioning

Let `H` be the hidden size and `HP = AlignUp(H, 8)` (32B alignment for fp32). The tile row count per block is
`tr = tileRows`:

| Buffer | Elements | Bytes |
|---|---|---|
| xw (input gates of the 3 gates) | `tr * 3 * HP` | `tr*3*HP*4` |
| gates (hidden contribution) | `tr * 3 * HP` | same as above |
| tmp / nTmp | `tr * 3 * HP` / `tr * HP` | same / `tr*HP*4` |
| h0 / h1 (double buffer) | `2 * tr * HP` | `2*tr*HP*4` |
| r / z / n / hn | `4 * tr * HP` | `4*tr*HP*4` |
| wRow / bias | `3*HP` each | `6*HP*4` |
| halfTmp (fp16 cast staging) | `AlignUp(3H,16)` | 2B/elem |

`tr` is derived from the UB budget:

```
perRowBytes = (3*3*HP + 7*HP) * 4                      // xw/gates/tmp + h0/h1/r/z/n/mask/nTmp
fixedBytes  = 2*3*HP*4 + AlignUp(3*HP, 16) * 2          // wRow/bias + halfTmp
budget      = UB - UB_RESERVE - fixedBytes
tr          = min(rowsPerCore, budget / perRowBytes)    // error out when budget<=0 or tr<1
chunks      = ceil(rowsPerCore / tr)
```

The current implementation uses about 1.6KB of UB (H=8, tr=1) and about 20KB at H=128, well below 192KB.

## 4. Matmul Implementation Path

| Path | Mechanism | Status |
|---|---|---|
| A. Vector emulation | Accumulate with `Muls`+`Add` per `k`; `h` is read from UB with scalar reads | **Current delivered implementation**. Pure AIV, simple structure, accurate to 1e-7 on small shapes |
| B. KFC Matmul | `matmul::Matmul`: A=h(rows×H) in GM, B=W(H×3H) in GM, C=gates(rows×3H) fp32 in GM | Forked and validated against the `rnn/gru` structure; the workspace / block mapping did not converge after two rounds (cube output not visible), so it was rolled back; the code is archived outside the repo as a future optimization for large shapes |

Why path A: the operator performs only one small matmul per time step, and steps are serialized at `SyncAll`
granularity, so the cube gain is limited. The priority was to close the FP32 semantics and the interface first,
then switch to the cube path if needed.

## 5. Synchronization Design (Correctness-Critical)

Per-time-step pipeline:
`MTE2(xw/weight/init) -> V(gates/activations/state update) -> MTE3(outputs) -> next step`.

Every cross-pipe dependency that reuses the same UB buffer must be explicitly flagged:

| Dependency | Scenario | Sync |
|---|---|---|
| MTE2 → V | `xw_` / `wRow_` / `bias_` / `h0_` are consumed by vector ops right after the DMA | `SyncM2toV()` |
| MTE2 → S | on the first step `h0_` is DMA-loaded and then read by `GetValue` | `SyncM2toS()` |
| V → S | `curH` is written by vector ops on one step and scalar-read as `prevH` on the next | `SyncVtoS()` |
| V → MTE3 | write results back to GM after vector computation | `SyncVtoM3()` |
| MTE3 → V | the next time step overwrites a buffer still read by MTE3 | `SyncM3toV()` |
| **V → MTE2** | **`wRow_` is reused in the k loop, `xw_` every step, `h0_` every tile** | **`SyncVtoM2()`** |

`V→MTE2` is the easiest one to miss: `LoadWeightRow(k)` overwrites `wRow_` through MTE2 for every `k`, while the
previous `Muls` may still be reading the same buffer. Without this sync the DMA silently overwrites the data,
which shows up as "some `k` weights read as 0": errors of 0.1~1.0 with non-reproducible results for
non-8-aligned `H`, `H≥128`, and `B≥32` (measured: the same input produced different outputs across runs).

## 6. Branch Coverage and Verification Status

Device (910C, `ascend910_93`) compared with a CPU float64 reference. All 9 cases pass (threshold 5e-3,
measured ≤ 3e-7):

| Branch | Handling | Status |
|---|---|---|
| FP32 base (bias + init + training) | full gate outputs | ✅ y 6.6e-8 |
| FP16 hidden path (weight/bias/init/outputs FP16) | FP32 intermediate precision, rounded back to FP16 | ✅ 4 cases ≤2.5e-4 (within fp16 quantization error) |
| No bias / no init | defaults to all zeros | ✅ 9.7e-8 |
| `gate_order=rzh` | same order for xw/weight/bias | ✅ 1.1e-7 |
| `direction=REDIRECTIONAL` | reverse computation, written back to the original time slots | ✅ 1.0e-7 |
| `seq_length` int32 length table | freeze the hidden state for `t >= len[b]` | ✅ 1.2e-7 |
| `seq_length` fp16 element-wise mask | `h = prev + (h_new - prev) * mask` | ✅ 8.4e-8 |
| seq_length form × compute dtype | 4 instance combinations (FP32/FP16 × INT32/FLOAT16) | ✅ all covered |
| Multiple tiles (B=40, `tileChunks>1`) | multi-core + chunking | ✅ 9.6e-8 |
| `H=13` (not 8-aligned) | padded to `HP=16` | ✅ 1.4e-7 |
| `H=128` large hidden | tileRows/chunks vary | ✅ 2.3e-7 |

## 7. Future Work

1. Replace the vector path with KFC Matmul (path B) to remove `GetValue` scalar reads and the repeated MTE2
   traffic in the k loop. Focus areas: workspace size =
   `mCoreLoop*nCoreLoop*singleCoreM*singleCoreN`, bidirectional `DataCacheCleanAndInvalid`, `SetBlockDim` = AIC count.
2. Revisit tiling for very large `H` (current `tileRows` only respects the UB budget, not L2/bandwidth).

## 8. Interface Contract

- Inputs: `x_weight_input (T,B,3H) FP32`, `weight_hidden (H,3H) FP32/FLOAT16`; optional `bias_hidden (3H,)`,
  `seq_length (B,) INT32 or (T,B,H) FLOAT16`, `init_h (1,B,H) or (B,H)`.
- Outputs: `y`, `output_h`, `update`, `reset`, `new`, `hidden_new`, all `(T,B,H)` with the same dtype as
  `weight_hidden`.
- Instances: the op def declares 4 combinations — FLOAT32/FLOAT16 compute × INT32/FLOAT16 seq_length.
- Attributes: `direction`, `cell_depth=1`, `keep_prob=1.0`, `cell_clip=-1.0`, `num_proj=0`, `time_major=true`,
  `activation="tanh"`, `gate_order ∈ {zrh,rzh}`, `reset_after=true`, `is_training`.
- `direction=BIDIRECTIONAL` is not supported; the caller must split it into `UNIDIRECTIONAL` and `REDIRECTIONAL`.
