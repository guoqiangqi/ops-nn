# MatMulV3：单核切 K + AL1 风格模板 — Agent 速查

新会话恢复：读 **本文件** + `docs/MatMulV3_SingleCoreSplitK_AL1FullLoad_Design.md`（或 `_zh.md`）。源码入口：`op_kernel/mat_mul_sc_splitk_al1_fullload_{block,kernel}.h`，Host：`DoSingleCoreSplitKAL1FullLoadTiling` 于 `op_host/op_tiling/matmul_v3_base_tiling.cpp`。

---

## 一句话

**910B、小 M、大 K/N、A 非转置**：多核只切 **N**（按 **baseN** 条带分配）；每核内 **K** 外层循环，**A** 按条带 **ND→NZ→AL1**，`SetSingleShape(M, curCoreN, currentKBlockSize)` 与 **`IterateAll→workspace(FP32)`**，AIV **cast** 到 **C**。

---

## Tiling Key 与入口

| 项 | 值 |
|----|-----|
| Decimal | `65569` |
| Hex | `0x10021` |
| 含义 | `LOADMODE=AL1_FULLLOAD(1)` + `SPLITCOREMODE=SINGLE_CORE_SPLIT_K(2)` + 同条 `TPL_SEL` 上默认 FIXOPTI/MIXND2NZ 等 |
| Kernel 绑定 | `mat_mul_v3.cpp`：`MatMulSingleCoreSplitKAL1FullLoadKernel` + `MatmulSingleCoreSplitKAL1FullLoadBlock` + `MM_CFG_NO_PRELOAD` |
| TPL 选择 | `mat_mul_v3_tiling_key.h` 中 `MAT_MUL_V3_AL1_FULLLOAD` + `MAT_MUL_V3_SINGLE_CORE_SPLIT_K` 的 `ASCENDC_TPL_ARGS_SEL` |

---

## Host（`DoSingleCoreSplitKAL1FullLoadTiling`）

- **进入条件**：`supportL0c2out`、A 非转置、`M≤256`、`K≥4096`、`N≥4096`（`IsSupportSingleCoreSplitKAL1FullLoad`）。
- **base**：`baseM=CeilAlign(M,16)`，`baseK=64`，`baseN=128`(bias)/`256`(无 bias)。
- **L1**：`available = l1+256 - biasL1`；`maxDepthA1/B1` 各取半预算；**偶数**、`stepKa≥2`、`stepKb=2`、`stepN=floor_align(maxDepthB1/stepKb,2)≥2`。
- **`singleCoreK = K`**：表示算子数学 K；**单次 L1/Cube 的 K** 由 device 的 `currentKBlockSize`（≈`stepKa*baseK`，尾块为 `kAL1LoopTail`）。
- **`singleCoreN = baseN * ceil(nCnt/usedCoreNum)`**：tiling 字段；**device 侧**按 **baseN 条带**循环，**不必**把整块 `singleCoreN` 当作一次 `curCoreN`。
- **校验**：`CheckSingleCoreSplitKAL1FullLoadTilingOk`（**不要**用 `CheckSingleTilingOk`）。

---

## Device — Block（`mat_mul_sc_splitk_al1_fullload_block.h`）

**N 向**：`nCnt = ceil(N/baseN)`；与 `mat_mul_sc_splitk_block` 相同的前 `preCoreNum` 个核多处理 **1 条** baseN 条带。

| 字段 | 含义 |
|------|------|
| `nBaseTileGlobalIdx` | 当前全局 baseN 条带下标 `[0,nCnt)` |
| `nBaseTileCeilPerCore` | `ceil(nCnt/usedCoreNum)` |
| `nBaseTileItersThisCore` | 本核要跑的 N 条带轮数（头核 = ceil，尾核可少 1） |
| `coreOffsetN` | `nBaseTileGlobalIdx * baseN`（列起点） |
| `curCoreN` | 本条带宽：`baseN` 或最后一条 `N-(nCnt-1)*baseN` |
| `kAL1FullLoadSize` | `stepKa*baseK`；`kAL1LoopNum` / `kAL1LoopTail` | K 外层条带 |
| `currentKBlockStart` / `currentKBlockSize` | 当前 K 条带；**与 `SetSingleShape` 第三维、`CopyInAL1` 的 dValue（非转 A）一致** |

**`CalcGMOffset`**：ND 非转 B：`currentKBlockStart * N + coreOffsetN`；转 B：`currentKBlockStart + coreOffsetN*Kb`（与 sc_splitk 同一套思路）。

**`AdvanceNBaseTileGlobalIdx`**：每条 N 带做完所有 K 后 `nBaseTileGlobalIdx++`。

---

## Device — Kernel（`mat_mul_sc_splitk_al1_fullload_kernel.h`）

- **Process**：`for j in [0, nBaseTileItersThisCore)` → `UpdateBlockCnt` → `for kIndex in [0, kAL1LoopNum)` → `ProcessKBlock` → **`AdvanceNBaseTileGlobalIdx`**。
- **ProcessKBlock**：`UpdateBlockParamsK` → **`CopyInAL1`** → `SetSingleShape(M, curCoreN, currentKBlockSize)` → `IterateAll(cTmpGlobal_, atomic)`；`kIndex==0` 时 **Bias**。
- **Nd2Nz（A 非转）**：`nValue=baseM*stepM`，**`dValue=currentKBlockSize`**（满载条带时等于 `kAL1FullLoadSize`）。
- **AL1 buffer**：按 **`baseK*stepKa`**（与 Init 中 `depthA1` 名义窗口）申请，不是整条 K。
- **Workspace**：`IterateAll` 写 **FP32 workspace**；外层 `MatMulSingleCoreSplitKAL1FullLoadKernel` 里 AIV **cast** 到 C。

**待办 / 风险**：K **尾块**若 `currentKBlockSize < stepKa*baseK`，`mm_.Init` 仍用 Host 的 `depthA1` 时可能需 **尾块单独 `Init` 补丁 tiling**（见设计文档 §2 / 历史讨论）。

---

## 编译与测试

```bash
bash build.sh --ophost -j8
bash build.sh --opkernel --soc=ascend910b --ops=mat_mul_v3 --no_force -j8
```

推荐用例：128×4096×4096；256×8192×4096+bias；64×16384×4096；大 N 多核 + **N 非整除 baseN** 的尾条带。确认日志中 **65569 / 0x10021**。

---

## 过时项（勿照抄）

- ~~`stepN` 固定为 1~~：当前 tiling 为 **`stepKb=2`** 与 **`stepN` 由 maxDepthB1 推导**。
- ~~Nd2Nz `dValue` 恒为 `baseK*stepKa`~~：非转 A 的 **尾 K** 用 **`currentKBlockSize`**。
- ~~`params_.index` / `realRound`~~：已改为 **`nBaseTileGlobalIdx`**、**`nBaseTileItersThisCore`** 等（见上表）。

---

**版本**：v1.3  
**更新**：2026-04-30
