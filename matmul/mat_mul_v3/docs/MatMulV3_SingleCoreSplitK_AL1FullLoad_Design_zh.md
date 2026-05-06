# MatMulV3 单核切 K + AL1 风格装载 — 设计说明

本文档说明 MatMulV3 **单核切 K + AL1 风格装载**模板的设计目标、调度规则、Host 侧 tiling、Device 侧 kernel 结构与数据流。内容依据仓库历史（本特性的 `init` / `modify tiling` 提交）、`AGENTS.md`，以及 `op_kernel/`、`op_host/op_tiling/` 下当前源码整理。

对应英文版：`MatMulV3_SingleCoreSplitK_AL1FullLoad_Design.md`。  
**会话恢复**：优先读 `matmul/mat_mul_v3/AGENTS.md`（v1.3+ 速查），再读本设计文档。

---

## 1. 目标与范围

### 1.1 问题背景

在 **M 较小**、**K 与 N 较大** 时，朴素分块矩阵乘会在多个 **N** 分块上反复搬运 **A（左矩阵）**。本模板面向 **带宽受限** 场景，通过以下方式缓解：

- **仅沿 N 方向切分多核**：每个核负责 **C** 上连续的一段 **N** 条带。
- **在 AIC 上沿 K 切分**：使每个 K 条带下的 **AL1** 与 **BL1** 在约 **512 KB** L1 预算内共存。
- **每个 K 条带**将 **A** 从 GM 经 **ND→NZ** 装入 **AL1** 一次，随后在 Cube 按 **TCubeTiling**（`depthB1`、`stepN`、`stepKb` 等）消费 **B** 分块时复用 **AL1** 中的 **A**。

### 1.2 命名含义

名称对应代码中两类策略的组合：

| 用语 | 本文档中的含义 |
|------|----------------|
| **单核切 K（Single-core split K）** | `SPLITCOREMODE == MAT_MUL_V3_SINGLE_CORE_SPLIT_K`：在单核上对 **K** 分多次迭代；**M** 不会像多核切 K 模板那样在核间再切。 |
| **AL1 全载（风格）** | `LOADMODE == MAT_MUL_V3_AL1_FULLLOAD`：**A** 从 **L1** 喂给 Cube（`SetTensorA(al1Local, …)`），而不是沿用旧「base」路径中逐小块从 GM 流式搬运的同一套模式。 |

**注意**：本模板**不是**「整块 **M×K** 的 A 一次性驻留 L1」的独立 AL1 全载模板：**K** 可能大于单次 **AL1** 驻留窗口，因此 **A** 在每个 **K** 外层循环会重新装载。

### 1.3 目标硬件与数据类型

- **Ascend 910B 类**且 `supportL0c2out` 为真的路径（与本 tiling 模式配套的 L0C→GM / 原子写回能力）。
- 主数据类型：**FP16 / BF16** 输入输出；当输出元素类型窄于 FP32 时，在 **workspace** 中用 **FP32** 做中间累加。

---

## 2. 仓库历史（git 中的规划意图）

本特性在本仓库中主要由两次提交界定：

| 提交 | 说明 | 意图 |
|------|------|------|
| `96a8909ef` | **init** | 引入 `mat_mul_sc_splitk_al1_fullload_{block,kernel}.h`，接线 `mat_mul_v3.cpp`、`mat_mul_v3_tiling_key.h`，增加 `DoSingleCoreSplitKAL1FullLoadTiling` 与 `AGENTS.md`。 |
| `4fa998794` | **modify tiling** | 简化并重写 **Host tiling**：统一 `baseM = CeilAlign(M, 16)`；**BL1** 体量按 `baseN × baseK × depthB1`（不再用单独的 `innerBlockNAlign × stepKb` 乘积）；**`singleCoreN = baseN × ceil(nCnt / usedCoreNum)`**；**`stepKb` 固定为 2**，由 `maxDepthB1 / stepKb` 推导 **`stepN`**（向下偶对齐，且 ≥ 2）；L1 溢出时通过对 **`stepKa` / `stepN`** 的有界折半处理，替代冗长调整循环。 |

**Kernel 侧规划要点**（来自 `AGENTS.md` 与前期联调记录，在 kernel 仍在演进时仍适用）：

1. **A 的 Nd2Nz**：`nValue` / `dValue` 必须描述**单次搬运的真实 ND 子块**；**A 非转置**时，`nValue = baseM × stepM`，**`dValue = currentKBlockSize`**（本圈实际载入的 K 长度，满载时为 `stepKa×baseK`，尾 K 为 `kAL1LoopTail`），**不能**写成整条 **K**。
2. **K 尾块**：最后一个 **K** 条带短于 `baseK × stepKa` 时，该条带对应的**有效 `depthA1`** 可能与主 `TCubeTiling` 中写死的值不一致；若高阶 API 仍按名义 `depthA1` 迭代，**MTE2 / Cube 可能越界**；缓解方式为**尾块分支**，必要时仅在该次迭代 **`mm_.Init` 打补丁后的 tiling**，结束后恢复。
3. **Workspace 语义**：切 **K** 的部分和应落在 **FP32 workspace**（`cTmpGlobal_`）；**`IterateAll`** 写 workspace；**AIV** 再 cast 到 **C** 的元素类型（与经典单核切 K 一致）。
4. **原子加**：对同一输出区域，第一个 **K** 条带用**非原子**写；后续条带对同一 workspace 地址做**原子**累加。

---

## 3. 模板何时被选中

### 3.1 Host 条件 — `IsSupportSingleCoreSplitKAL1FullLoad`

大致需同时满足：

- `compileInfo_.supportL0c2out` 为真。
- **A** 不转置（当前阶段：`args_.isATrans == false`）。
- `M ≤ 256`，`K ≥ 4096`，`N ≥ 4096`。

任一不满足则 tiling 返回 false，改走其他模板。

### 3.2 Tiling 使能标志

成功后 Host 设置：

- `tilingEnableFullLoad = AL1_FULL_LOAD`
- `tilingEnableSplitCore = SINGLE_CORE_SPLIT_K`

### 3.3 Kernel 分发 — `mat_mul_v3.cpp`

当满足：

`LOADMODE == MAT_MUL_V3_AL1_FULLLOAD && SPLITCOREMODE == MAT_MUL_V3_SINGLE_CORE_SPLIT_K`

（以及同一 `if constexpr` 链上的 `FIXOPTI` / `MIXND2NZ` 等守卫条件）

时，实例化：

`MatMulSingleCoreSplitKAL1FullLoadKernel<…, MatmulSingleCoreSplitKAL1FullLoadBlock, MM_CFG_NO_PRELOAD>`。

### 3.4 Tiling Key 位域

Key 由 `mat_mul_v3_tiling_key.h` 中**按声明顺序**的位域拼接。本模板在日志与文档中常用的十进制值为 **65569**（`0x10021`），对应低位上的 **AL1_FULLLOAD (1)** + **SINGLE_CORE_SPLIT_K (2)**，以及该 `ASCENDC_TPL_ARGS_SEL` 行上其余选择子的默认取值。

---

## 4. 算法形态（数学与并行）

### 4.1 划分

- **全局问题**：`C[M,N] += A[M,K] @ B[K,N]`（可选 bias）。
- **Host tiling**：`nCnt = ceil(N/baseN)`，`usedCoreNum = min(nCnt, aicNum)`；仍写入 **`singleCoreN = baseN × ceil(nCnt/usedCoreNum)`** 供 `TCubeTiling` / org shape。
- **Device（本 kernel）**：多核工作按 **`nCnt` 条 baseN 条带**沿 **N** 分配，头/尾核规则与 `mat_mul_sc_splitk_block` 一致：前 **`preCoreNum`** 个核各处理 **`nBaseTileCeilPerCore = ceil(nCnt/usedCoreNum)`** 条；其余核少 1 条。每条带宽 **`curCoreN = baseN`**，**全局最后一条**可能更窄：`N − (nCnt−1)×baseN`。
- **每条 N 带、每核**：**M** 行全量；**K** 由外层 **`kAL1LoopNum`** 次、`**currentKBlockSize**` 条带累加完成。

### 4.2 核内循环（概念）

```text
InitBlockIndex()   // 设置首条带的 nBaseTileGlobalIdx、nBaseTileItersThisCore、coreOffsetN
for j in [0 .. nBaseTileItersThisCore)
  UpdateBlockCnt()   // 由 nBaseTileGlobalIdx 得到 curCoreN、coreOffsetN
  for kIndex in [0 .. kAL1LoopNum)
    UpdateBlockParamsK(kIndex)
    CopyInAL1()      // 非转 A：dValue == currentKBlockSize
    SetSingleShape(M, curCoreN, currentKBlockSize)
    IterateAll → workspace（kIndex>0 时 atomic）
  AdvanceNBaseTileGlobalIdx()
end
AIV：cast workspace → C 的 GM
```

**Block** 计算 `kAL1FullLoadSize = stepKa×baseK`、`kAL1LoopNum`、`kAL1LoopTail`。

---

## 5. Host tiling（`DoSingleCoreSplitKAL1FullLoadTiling`）

以下为 **`modify tiling` 之后** 的当前逻辑摘要；精确代码见 `matmul_v3_base_tiling.cpp`。

### 5.1 基础微块

- `baseK = 64`。
- 有 bias 时 `baseN = 128`，否则 `256`。
- `baseM = CeilAlign(M, 16)`。

### 5.2 L1 预算划分

- `totalL1Size = compileInfo_.l1Size + 256`（本路径下为 RPC 等预留的 256B）。
- 有 bias 时 `biasL1Size = baseN * sizeof(fp32)`，否则为 0。
- `availableL1Size = totalL1Size - biasL1Size`。
- **`availableL1Size` 的一半**用于约束 **A** 微块栈体积，**另一半**用于 **B**（因此出现除以 `2 * baseBlockA` / `2 * baseBlockB`）。

### 5.3 depth 与 step

- `maxDepthA1`、`maxDepthB1`：向下取偶，且至少为 **2**。
- `stepM = ceil(M / baseM)`。
- `stepKa = floor_align(maxDepthA1 / stepM, 2)`，至少 **2**。
- `depthA1 = stepM * stepKa`。
- `stepKb = 2`（修订后 tiling 中固定）。
- `stepN = floor_align(maxDepthB1 / stepKb, 2)`，至少 **2**。
- `depthB1 = stepN * stepKb`。

### 5.4 核数与每核 N

- `nCnt = ceil(N / baseN)`。
- `usedCoreNum = min(nCnt, aicNum)`。
- `singleCoreN = baseN * ceil(nCnt / usedCoreNum)` — Host 元数据；**kernel** 仍按 **单条 baseN 条带**推进（**`nBaseTileGlobalIdx`** / **`curCoreN`**），见 §4.1。

### 5.5 `singleCoreK` 的语义

**`singleCoreK` 取整条 `K`**（`args_.kValue`）。它表示算子数学上的 **K** 深度，**不是**单次 **AL1** 驻留窗口长度。**物理**上每个外层迭代的 **K** 条带大小为 `kAL1FullLoadSize = stepKa * baseK`（最后一圈为较短尾块）。这样区分可避免把 Cube 的 org shape 与 **MTE** 拷贝粒度混为一谈。

### 5.6 L1 溢出修复

若 `actualAL1Size + actualBL1Size + biasL1Size > totalL1Size`，先最多三次将 **`stepKa`** 折半，再最多三次将 **`stepN`** 折半。若仍溢出，本模板 **放弃**（`return false`），由其他 tiling 路径接管。

### 5.7 校验 — `CheckSingleCoreSplitKAL1FullLoadTilingOk`

本路径使用**专用**校验替代 `CheckSingleTilingOk`，避免通用单核切 K 逻辑覆盖本模板字段（历史问题包括错误的 `singleCoreK`、`dbL0c`、full-load 枚举等）。专用校验检查：`usedCoreNum`、`singleCoreK ≥ baseK`、`singleCoreN`，以及 `depthA1` / `depthB1` 为正。

---

## 6. Device 软件架构

### 6.1 文件职责

| 文件 | 职责 |
|------|------|
| `mat_mul_sc_splitk_al1_fullload_block.h` | **N** 向条带调度：`nBaseTileGlobalIdx`、`nBaseTileCeilPerCore`、`nBaseTileItersThisCore`、`coreOffsetN`、`curCoreN`；**K** 条带；`CalcGMOffset`、`AdvanceNBaseTileGlobalIdx`；`SetOrgShape` 对齐量。 |
| `mat_mul_sc_splitk_al1_fullload_kernel.h` | **MatMulBaseKernelSCSplitKAL1FullLoad**：AIC 路径 — pipe、**AL1** 队列、`MatmulImpl`、搬入、`ProcessKBlock`。**MatMulSingleCoreSplitKAL1FullLoadKernel**：AIC 编排 + **AIV** 自 workspace cast 到 **C**。 |
| `mat_mul_v3.cpp` | 模板选择与 `MMV3_IMPL_CLASS` 绑定。 |

### 6.2 类层次

1. **`MatMulSingleCoreSplitKAL1FullLoadKernel`**  
   - 对齐 workspace 基址（`alignedworkspaceGM`），配置 **AIV** 分条（`coreSizeNum`、`offset`）以执行 cast。  
   - **AIC** 调用 `mmcBaseKernel_.Process()`；**AIV** 在 `AIC_SYNC_AIV_FLAG` 上等待后执行 `UnAlignedCast32to16V220` 或依 **N** 对齐情况执行 `RemovePaddingImpl`。

2. **`MatMulBaseKernelSCSplitKAL1FullLoad`**  
   - `Init`：以 Host 下发的 `TCubeTiling` 调用 `MatmulImpl::Init`、`SetOrgShape`，**`InitBuffer(inQueueAL1_, 1, mAligned * kAL1Aligned * sizeof(A_T))`**，其中 `kAL1Aligned` 来自 **`baseK * stepKa`**（单窗口在 **K** 向驻留长度，**不是** 张量全长 **K**）。  
   - `Process`：外层 **`nBaseTileItersThisCore`**（本核的 N 条带轮数），内层 **`kAL1LoopNum`**；每条 N 带结束后 **`AdvanceNBaseTileGlobalIdx()`**。  
   - `ProcessKBlock`：`UpdateBlockParamsK`、`CopyInAL1`、`DeQue` **AL1**、**`SetSingleShape(M, curCoreN, currentKBlockSize)`**（第三维为**本圈实际 K**，非 Host `singleCoreK`）、`SetTensorA` / `SetTensorB`、首个 **K** 上 bias、**`IterateAll(cTmpGlobal_, atomicAddFlag)`**、`ClearBias`、220 上同步 **AIV**。

### 6.3 `CopyInAL1` 与 Nd2Nz

**A** 为 **ND** 且不转置时：

- GM 偏移沿 **K** 随 `currentKBlockStart` 推进。
- `Nd2NzParams`：`nValue = baseM * stepM`，**`dValue = currentKBlockSize`**（与 **`SetSingleShape`** 的 K 及本次搬运一致），`dstNzC0Stride` 由 `nValue` 按 `MMV3DivCeil` 与 `BLOCK_SIZE` 等规则得到。

**A** 转置时交换 `nValue`/`dValue` 角色并调整步幅；当前产品阶段优先 **非转置**。

### 6.4 Bias

- 若 `matmulTiling.isBias`，仅在 **`kIndex == 0`** 时 **`SetBias`**；每个条带后 **`ClearBias`**。

### 6.5 原子策略

- 对同一部分和区域，第一个 **K** 条带 `atomicAddFlag = false`；之后为 **true**，使切 **K** 部分和在 **FP32 workspace** 中原子累加。

---

## 7. 数据流示意图

```mermaid
flowchart LR
  subgraph GM["全局内存 GM"]
    A[A M×K]
    B[B K×N]
    C[C M×N 输出]
    W[Workspace FP32]
    bias[Bias 1×N]
  end
  subgraph AIC["AIC"]
    AL1[AL1 A 窗口]
    Cube[MatmulImpl IterateAll]
  end
  subgraph AIV["AIV"]
    Cast[FP32 cast 到 C 类型]
  end
  A -->|按 K 条带 ND2NZ| AL1
  B -->|按 K、本核 N 偏移| Cube
  AL1 --> Cube
  bias -->|仅首条 K| Cube
  Cube -->|部分和/最终 FP32| W
  W --> Cast
  Cast --> C
```

---

## 8. 与其他 MatMulV3 模板的关系

| 模板概念 | 关系 |
|----------|------|
| **经典单核切 K** | 相同的 **split-core 枚举**；本路径增加 **A 从 L1 来** + **AL1_FULLLOAD** 装载模式及专用 tiling / 校验。 |
| **MDL / 通用 AL1 全载** | **K** 驻留模型不同；本模板是 **小 M 特化**，**不**声称单 slab 内完成 MDL 意义下 **Ka** 的「全载」。 |
| **BL1 全载** | **L1** 驻留侧不同；Host 选择顺序将本模板放在已约定的策略槽位：**在 AL1 全载之后、朴素单核切 K 之前**（当形状同时命中多策略时）。 |

---

## 9. 测试与验证要点

- 功能：参考 `AGENTS.md` 中表格形状（如 **128×4096×4096**、**256×8192×4096**（含 bias）、**64×16384×4096**（多 **K** 条带）；并覆盖 **N 非整除 baseN**、**多核条带分配**（`nBaseTileGlobalIdx` / 尾条 `curCoreN`）。
- 本路径获胜时，在 profiling 或算子日志中确认 **tiling key** 为 **65569** / **0x10021**。
- 性能：与 `DoSingleCoreSplitKAL1FullLoadTiling` 返回 false 时落到的模板对比；原目标在适用形态下约 **20%+** 量级的提升带。

---

## 10. 文档维护

| 项目 | 位置 |
|------|------|
| Agent 向清单 | `matmul/mat_mul_v3/AGENTS.md` |
| Host 实现 | `op_host/op_tiling/matmul_v3_base_tiling.cpp`（`DoSingleCoreSplitKAL1FullLoadTiling`、`IsSupport…`、`Check…`） |
| Device 实现 | `op_kernel/mat_mul_sc_splitk_al1_fullload_{kernel,block}.h` |

**版本：** 1.1（中文版）  
**最后更新：** 2026-04-30  
**依据：** `git log`（`96a8909ef`、`4fa998794`）、当前源码，及与 `AGENTS.md` v1.3 一致的 Block/kernel 命名与循环描述。
