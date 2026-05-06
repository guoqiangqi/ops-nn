# MatMulV3 Single-Core Split-K with AL1-Style Load — Design

This document describes the **Single-Core Split-K + AL1-style** MatMulV3 template: goals, dispatch rules, host tiling, device kernel layout, and dataflow. It is derived from repository history (`init` / `modify tiling` on this feature), `AGENTS.md`, and the current sources under `op_kernel/` and `op_host/op_tiling/`.

**Session resume:** read `matmul/mat_mul_v3/AGENTS.md` (v1.3+ cheat sheet) first, then this doc. Chinese: `MatMulV3_SingleCoreSplitK_AL1FullLoad_Design_zh.md`.

---

## 1. Purpose and scope

### 1.1 Problem

For shapes with **small M**, **large K**, and **large N**, a naive block-tiled matmul repeats **A** (left matrix) traffic across many **N** tiles. The template targets **bandwidth-bound** cases by:

- Splitting **cores along N** only (each core owns a contiguous **N** slab of **C**).
- Splitting **K on the AIC** into slabs that fit **AL1** together with **BL1** under the 512 KB L1 budget.
- Loading **A** from GM with **ND→NZ** into **AL1** once per **K** slab, then reusing that **AL1** data while the cube consumes **B** slabs according to **TCubeTiling** (`depthB1`, `stepN`, `stepKb`, etc.).

### 1.2 Naming

The name mixes two ideas from the codebase:

| Phrase | Meaning here |
|--------|----------------|
| **Single-core split K** | `SPLITCOREMODE == MAT_MUL_V3_SINGLE_CORE_SPLIT_K`: **K** is split across iterations on a core; **M** is not split across cores the way multi-core-split-K templates do. |
| **AL1 full load (style)** | `LOADMODE == MAT_MUL_V3_AL1_FULLLOAD`: **A** is sourced from **L1** (`SetTensorA(al1Local, …)`), not streamed tile-by-tile from GM inside the same pattern as the legacy “base” path. |

It is **not** the standalone “full **M×K** of A in L1” AL1 template: **K** can exceed one **AL1** resident window, so **A** is reloaded per **K** outer iteration.

### 1.3 Target hardware and dtypes

- **Ascend 910B-class** paths that expose `supportL0c2out` (L0C→GM / atomic-friendly output path used with this tiling mode).
- Primary dtypes: **FP16 / BF16** in and out, with **FP32** partial sums in workspace where the output element type is narrower than FP32.

---

## 2. Repository history (what was planned in git)

Two commits define the feature line in this tree:

| Commit | Message | Intent |
|--------|---------|--------|
| `96a8909ef` | **init** | Introduce `mat_mul_sc_splitk_al1_fullload_{block,kernel}.h`, wire `mat_mul_v3.cpp` + `mat_mul_v3_tiling_key.h`, add `DoSingleCoreSplitKAL1FullLoadTiling` and `AGENTS.md`. |
| `4fa998794` | **modify tiling** | Simplify and refocus **host tiling**: always `baseM = CeilAlign(M, 16)`; **BL1** sizing uses `baseN × baseK × depthB1` (not a separate `innerBlockNAlign` × `stepKb` product); **`singleCoreN = baseN × ceil(nCnt / usedCoreNum)`**; fix **`stepKb = 2`**, derive **`stepN`** from `maxDepthB1 / stepKb` (even, ≥ 2); L1 overflow handled by bounded halving of `stepKa` / `stepN` instead of long adjustment loops. |

**Planned kernel-side themes** (from `AGENTS.md` and earlier bring-up notes, still relevant while the kernel is “on the move”):

1. **Nd2Nz** for **A**: `nValue` / `dValue` must describe the **actual** ND slab moved in one copy — for **A non-transposed**, `nValue = baseM × stepM`, **`dValue = currentKBlockSize`** (the K extent loaded this iteration; equals `stepKa × baseK` except on the last **K** tail slab). Not the full tensor **K**.
2. **Tail K slab**: when the last **K** slab is shorter than `baseK × stepKa`, **effective `depthA1` for that slab** can differ from the value baked into the main `TCubeTiling`. If the high-level API iterates using the nominal `depthA1`, **MTE2 / cube can overrun**; mitigation is to **branch tail slabs** and optionally **`mm_.Init` with a patched tiling** for that iteration only, then restore.
3. **Workspace semantics**: partial sums for split-**K** should land in **FP32 workspace** (`cTmpGlobal_`); **`IterateAll`** targets workspace; **AIV** casts down to **C**’s dtype (same pattern as classic single-core split-K).
4. **Atomic add**: first **K** slab for a given output region uses **non-atomic** write; later slabs use **atomic** accumulation into the same workspace addresses.

---

## 3. When this template is selected

### 3.1 Host guard — `IsSupportSingleCoreSplitKAL1FullLoad`

Roughly:

- `compileInfo_.supportL0c2out` is true.
- **A** is **not** transposed (`args_.isATrans == false`) for the current product phase.
- `M ≤ 256`, `K ≥ 4096`, `N ≥ 4096`.

If any check fails, tiling returns false and another template is used.

### 3.2 Tiling enable flags

On success, host sets:

- `tilingEnableFullLoad = AL1_FULL_LOAD`
- `tilingEnableSplitCore = SINGLE_CORE_SPLIT_K`

### 3.3 Kernel dispatch — `mat_mul_v3.cpp`

The instantiated class is:

`MatMulSingleCoreSplitKAL1FullLoadKernel<…, MatmulSingleCoreSplitKAL1FullLoadBlock, MM_CFG_NO_PRELOAD>`

when:

`LOADMODE == MAT_MUL_V3_AL1_FULLLOAD && SPLITCOREMODE == MAT_MUL_V3_SINGLE_CORE_SPLIT_K` (plus the usual `FIXOPTI` / `MIXND2NZ` guards in the same `if constexpr` chain).

### 3.4 Tiling key bit pattern

The key is assembled from **ordered** bit fields in `mat_mul_v3_tiling_key.h`. For this template the **decimal** value used in logs and docs is **65569** (`0x10021`), corresponding to **AL1_FULLLOAD (1)** + **SINGLE_CORE_SPLIT_K (2)** in the low fields with the other selectors at their default indices for this `ASCENDC_TPL_ARGS_SEL` row.

---

## 4. Algorithm shape (math + parallelism)

### 4.1 Partitioning

- **Global problem**: `C[M,N] += A[M,K] @ B[K,N]` (bias optional).
- **Core grid (host tiling)**: `nCnt = ceil(N / baseN)`, `usedCoreNum = min(nCnt, aicNum)`. Host still writes **`singleCoreN = baseN × ceil(nCnt / usedCoreNum)`** for `TCubeTiling` / org shape metadata.
- **Device (this kernel)**: multicore work is scheduled in **`nCnt` baseN strips** along **N**, using the same **head / tail** rule as `mat_mul_sc_splitk_block`: the first **`preCoreNum`** cores run **`nBaseTileCeilPerCore = ceil(nCnt / usedCoreNum)`** strips each; the others run one fewer. Each strip has width **`curCoreN = baseN`** except the **global last strip**, which may be narrower (`N − (nCnt−1)×baseN`).
- **Per strip, per core**: full **M** rows; **K** is accumulated by an outer loop of **`kAL1LoopNum`** slabs with sizes **`currentKBlockSize`** (`kAL1FullLoadSize` or **`kAL1LoopTail`**).

### 4.2 Intra-core loop (conceptual)

```text
InitBlockIndex()  // sets nBaseTileGlobalIdx, nBaseTileItersThisCore, coreOffsetN for first strip
for j in [0 .. nBaseTileItersThisCore)
  UpdateBlockCnt()   // curCoreN, coreOffsetN from nBaseTileGlobalIdx
  for kIndex in [0 .. kAL1LoopNum)
    UpdateBlockParamsK(kIndex)   // currentKBlockStart, currentKBlockSize
    CopyInAL1()      // ND2NZ: dValue == currentKBlockSize (A not transposed)
    SetSingleShape(M, curCoreN, currentKBlockSize)
    IterateAll → FP32 workspace (atomic when kIndex > 0)
  AdvanceNBaseTileGlobalIdx()
end
AIV: cast workspace → C GM
```

The **Block** computes `kAL1FullLoadSize = stepKa * baseK`, `kAL1LoopNum = ceil(Ka, kAL1FullLoadSize)`, and **`kAL1LoopTail`** for the last **K** slab.

---

## 5. Host tiling (`DoSingleCoreSplitKAL1FullLoadTiling`)

Current logic (post-`modify tiling`) is summarized below; see `matmul_v3_base_tiling.cpp` for the exact source.

### 5.1 Base micro-tiles

- `baseK = 64`.
- `baseN = 128` if bias, else `256`.
- `baseM = CeilAlign(M, 16)`.

### 5.2 L1 budget split

- `totalL1Size = compileInfo_.l1Size + 256` (small RPC reservation in this path).
- `biasL1Size = baseN * sizeof(fp32)` when bias is present, else 0.
- `availableL1Size = totalL1Size - biasL1Size`.
- **Half** of `availableL1Size` is used to bound **A** micro-stack volume, **half** for **B** (hence divisions by `2 * baseBlockA` / `2 * baseBlockB`).

### 5.3 Depth and steps

- `maxDepthA1`, `maxDepthB1`: floored to **even** values, minimum **2**.
- `stepM = ceil(M / baseM)`.
- `stepKa = floor_align(maxDepthA1 / stepM, 2)`, at least **2**.
- `depthA1 = stepM * stepKa`.
- `stepKb = 2` (fixed in the revised tiling).
- `stepN = floor_align(maxDepthB1 / stepKb, 2)`, at least **2**.
- `depthB1 = stepN * stepKb`.

### 5.4 Core count and per-core N

- `nCnt = ceil(N / baseN)`.
- `usedCoreNum = min(nCnt, aicNum)`.
- `singleCoreN = baseN * ceil(nCnt / usedCoreNum)` — host metadata (ceil per core if one slab per core); **kernel** still walks **one baseN strip per outer iteration** using **`nBaseTileGlobalIdx`** / **`curCoreN`** (see §4.1).

### 5.5 Semantic of `singleCoreK`

**`singleCoreK` is set to the full `K`** (`args_.kValue`). It describes the **mathematical** depth of the multiply for the op, **not** the size of one **AL1** resident window. The **physical** **K** slab per outer iteration is `kAL1FullLoadSize = stepKa * baseK` (with a shorter tail on the last iteration). This separation avoids confusing the cube “org shape” with the **MTE** copy granularity.

### 5.6 L1 overflow repair

If `actualAL1Size + actualBL1Size + biasL1Size > totalL1Size`, the code halves **`stepKa`** (up to three times), then halves **`stepN`** (up to three times). If still overflowing, the template **aborts** (`return false`) so another tiling path can run.

### 5.7 Validation — `CheckSingleCoreSplitKAL1FullLoadTilingOk`

A **dedicated** check replaces `CheckSingleTilingOk` for this path so generic single-core-split-K assumptions do not overwrite fields (historical issue: wrong `singleCoreK`, `dbL0c`, or full-load enum). The dedicated check enforces minimal sanity: `usedCoreNum`, `singleCoreK ≥ baseK`, `singleCoreN`, and positive `depthA1` / `depthB1`.

---

## 6. Device software architecture

### 6.1 File roles

| File | Role |
|------|------|
| `mat_mul_sc_splitk_al1_fullload_block.h` | **N** strip scheduler: `nBaseTileGlobalIdx`, `nBaseTileCeilPerCore`, `nBaseTileItersThisCore`, `coreOffsetN`, `curCoreN`; **K** slab fields; `CalcGMOffset` / `AdvanceNBaseTileGlobalIdx`; alignment helpers for `SetOrgShape`. |
| `mat_mul_sc_splitk_al1_fullload_kernel.h` | **MatMulBaseKernelSCSplitKAL1FullLoad**: AIC path — pipe, **AL1** queue, `MatmulImpl`, copy-in, `ProcessKBlock`. **MatMulSingleCoreSplitKAL1FullLoadKernel**: AIC orchestration + **AIV** cast from workspace to **C**. |
| `mat_mul_v3.cpp` | Template selection / `MMV3_IMPL_CLASS` binding. |

### 6.2 Class layering

1. **`MatMulSingleCoreSplitKAL1FullLoadKernel`**  
   - Aligns workspace base (`alignedworkspaceGM`), sets up **AIV** striping (`coreSizeNum`, `offset`) for cast kernels.  
   - **AIC** delegates to `mmcBaseKernel_.Process()`; **AIV** waits on `AIC_SYNC_AIV_FLAG`, then runs `UnAlignedCast32to16V220` or `RemovePaddingImpl` depending on **N** alignment.

2. **`MatMulBaseKernelSCSplitKAL1FullLoad`**  
   - `Init`: `MatmulImpl::Init` with host-produced `TCubeTiling`, `SetOrgShape`, **`InitBuffer(inQueueAL1_, 1, mAligned * kAL1Aligned * sizeof(A_T))`** where `kAL1Aligned` is derived from **`baseK * stepKa`** (size of one **A** resident window in **K**, not full tensor **K**).  
   - `Process`: outer **`nBaseTileItersThisCore`** (N strips for this block), inner **`kAL1LoopNum`**; after each strip, **`AdvanceNBaseTileGlobalIdx()`**.  
   - `ProcessKBlock`: `UpdateBlockParamsK`, `CopyInAL1`, `DeQue` **AL1**, **`SetSingleShape(M, curCoreN, currentKBlockSize)`** (third dim is **actual** K in L1 this slab, not host `singleCoreK`), `SetTensorA` / `SetTensorB`, bias on first **K** index, **`IterateAll(cTmpGlobal_, atomicAddFlag)`**, `ClearBias`, sync to **AIV** on 220.

### 6.3 `CopyInAL1` and Nd2Nz

For **A** in **ND**, non-transposed:

- GM offset follows `currentKBlockStart` along **K**.
- `Nd2NzParams`: `nValue = baseM * stepM`, **`dValue = currentKBlockSize`** (matches **`SetSingleShape`** K and the physical copy), `dstNzC0Stride` from `nValue` (per `MMV3DivCeil` and `BLOCK_SIZE`).

Transposed **A** uses swapped `nValue`/`dValue` roles and different stride; product focus has been **non-transpose** first.

### 6.4 Bias

- If `matmulTiling.isBias`, **`SetBias`** on **`kIndex == 0`** only; **`ClearBias`** after each slab.

### 6.5 Atomic policy

- `atomicAddFlag = false` on first **K** slab contributing to a given partial-sum region; **true** afterward so split-**K** partials accumulate in **FP32 workspace**.

---

## 7. Dataflow diagram

```mermaid
flowchart LR
  subgraph GM["Global Memory"]
    A[A M×K]
    B[B K×N]
    C[C M×N out]
    W[Workspace FP32]
    bias[Bias 1×N]
  end
  subgraph AIC["AIC"]
    AL1[AL1 A window]
    Cube[MatmulImpl IterateAll]
  end
  subgraph AIV["AIV"]
    Cast[Cast FP32 to C dtype]
  end
  A -->|ND2NZ per K slab| AL1
  B -->|GM offset by K,N core| Cube
  AL1 --> Cube
  bias -->|first K only| Cube
  Cube -->|partial / final FP32| W
  W --> Cast
  Cast --> C
```

---

## 8. Relation to other MatMulV3 templates

| Template idea | Relation |
|----------------|----------|
| **Classic single-core split-K** | Same **split-core enum**; this path adds **A from L1** + **AL1_FULLLOAD** load mode and custom tiling / validation. |
| **MDL / generic AL1 full load** | Different **K** residency model; this template is a **specialized** small-**M** path and **does not** claim full MDL **Ka** “full load” in one slab. |
| **BL1 full load** | Orthogonal which side is resident in **L1**; selection order on host keeps this template in the policy slot agreed for “after AL1 full load, before plain single-core split-K” when shapes overlap. |

---

## 9. Testing and verification pointers

- Functional: shapes in `AGENTS.md` table (e.g. **128×4096×4096**, **256×8192×4096** with bias, **64×16384×4096** for multi-**K** slabs); add cases where **N is not a multiple of baseN** and **multi-core strip scheduling** (`nBaseTileGlobalIdx`, tail **`curCoreN`**).
- Confirm **tiling key** `65569` / `0x10021` in profiling or op logs when this path wins.
- Performance: compare against the template that would run if `DoSingleCoreSplitKAL1FullLoadTiling` returns false; original target band was **~20%+** in the intended regime.

---

## 10. Document maintenance

| Item | Location |
|------|----------|
| Agent-oriented checklist | `matmul/mat_mul_v3/AGENTS.md` |
| Host implementation | `op_host/op_tiling/matmul_v3_base_tiling.cpp` (`DoSingleCoreSplitKAL1FullLoadTiling`, `IsSupport…`, `Check…`) |
| Device implementation | `op_kernel/mat_mul_sc_splitk_al1_fullload_{kernel,block}.h` |

**Version:** 1.1  
**Last updated:** 2026-04-30  
**Basis:** `git log` on `matmul/mat_mul_v3/`, commits `96a8909ef`, `4fa998794`, and current sources; Block/kernel loop and naming aligned with `AGENTS.md` v1.3.
