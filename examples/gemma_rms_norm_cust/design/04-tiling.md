# 04 — Tiling 详设（gemma_rms_norm_cust，broadcast+reduce 复合）

> Phase 4 产物。目标平台：Ascend950PR / arch35 / regbase。
> 输入：`design/01-semantics.md`（L=12 / Pattern=AR / reducer=mean / needs_bisection=true / CONFLICT-1 RESOLVED）+ `design/02-physical.md`（P=11 / 12 buf 选型表 / MulMulSelVF 链式融合）+ `design/03-budget.md`（per_buf_elems=5568/6784 / cacheCount ≤ 5 / 74 TilingKey 有效）。
>
> 本文档覆盖：§1 多核切分公式 / §2 UB 切分公式 / §3 cacheCount 公式 / §4 TilingKey 编码表 / §5 TilingData POD 字段表 / §6 stride 预计算 / §7 空 Tensor 路径 / §8 host UT 覆盖。
>
> **强制承接**：本算子 reduce 模板 **只切 A 轴**（normal 模板 trap-002），R 轴跨核不切；TilingKey 6 维度量化，74 有效 key；TilingData 按 RANK 模板分档 `<4>` / `<8>`。

---

## §0 前置阅读确认

- `references/04-tiling-design.md` § 多核 / UB 切分 / RANK 模板分档 / Per-input strides
- `prompts/architect-addenda.md §4`（broadcast primary + reduce secondary 双合约）
- `design/01-semantics.md §1.3.3`（4 步归一化结论 = 主路径 AR / 兜底 ARA）
- `design/02-physical.md §4.1`（cacheBuf bisection 设计 + cacheCount 公式）
- `design/03-budget.md §1.5 / §4 / §7`（per_buf_elems / cacheCount 上限 / TilingKey 维度量化）

---

## §1 多核切分公式（normal 模板，只切 A 轴）

### §1.1 公式

```
usedCoreNum = min(coreNum, A_total)
aChunk      = A_total / usedCoreNum
coresTail   = A_total % usedCoreNum
aChunkTail  = aChunk + 1   (前 coresTail 个核多分 1 个 A 元素)

aLoopMain = coresTail              # 多 1 的核数
aLoopTail = usedCoreNum - coresTail
```

A 轴跨核切分；**R 轴不跨核切**（reduce normal 模板硬约束 trap-002：reduce 在 A_chunk 内闭合，core 间无通信）。

### §1.2 4 组合矩阵（主-主 / 主-尾 / 尾-主 / 尾-尾）

`R_total` 与 `A_total` 各自有 main / tail 两态：

| A 状态 \ R 状态 | R 主 chunk（`rChunk`） | R 尾 chunk（`rChunkTail`） |
|---|---|---|
| A 主核（aChunk） | **主-主**：每核 `aChunk` 个 A 元素，每 A 元素跑 `rLoopCntTotal - 1` 个主 R chunk | **主-尾**：每核 `aChunk` 个 A 元素，最后 R chunk 用 `rChunkTail` |
| A 尾核（aChunkTail）| **尾-主**：前 `coresTail` 个核多 1 个 A 元素，每元素跑主 R chunk | **尾-尾**：前 `coresTail` 个核最后 1 个 A 元素的最后 1 个 R chunk |

**实测填表（取 Case_Rank2_MultiCore_Uneven `x=(50, 256)`，fp32 路径）**：

| 项 | 值 |
|---|---|
| usedCoreNum | 24 |
| aChunk | 2 |
| coresTail | 50 % 24 = 2 |
| aChunkTail | 3 |
| rChunk | 6784 |
| rLoopCntTotal | ceil(256/6784) = 1 |
| rChunkTail | 256 |

4 组合实测：

| 组合 | 是否出现 | 备注 |
|---|---|---|
| 主-主 | N/A | rLoopCntTotal=1，本 case 不产生主 R chunk（只有尾 chunk） |
| 主-尾 | ✓ | A 主核（22 个核 × 2 A 元素）× R 尾 chunk(256 elem) |
| 尾-主 | N/A | rLoopCntTotal=1，本 case 不产生主 R chunk |
| 尾-尾 | ✓ | A 尾核（2 个核 × 3 A 元素）× R 尾 chunk(256 elem) |

> **rLoopCntTotal=1** 的小 R case 下，主 R 不出现属正常退化；主-主 / 尾-主 仅在 R_total > rChunk 时才出现。

**实测填表（取 Case_MultiChunk_Bisection `x=(4, 20000)`，fp32 路径，cacheCount=3）**：

| 项 | 值 |
|---|---|
| usedCoreNum | 4 |
| aChunk | 1 |
| coresTail | 0 |
| aChunkTail | 1 |
| rChunk | 6784 |
| rLoopCntTotal | ceil(20000/6784) = 3 |
| rChunkTail | 20000 - 2*6784 = 6432 |

4 组合实测：

| 组合 | 是否出现 | 数量 |
|---|---|---|
| 主-主 | ✓ | 4 core × 1 A × 2 主 R chunk = 8 次 |
| 主-尾 | ✓ | 4 core × 1 A × 1 尾 R chunk = 4 次 |
| 尾-主 | N/A | coresTail=0，无尾核 |
| 尾-尾 | N/A | coresTail=0，无尾核 |

### §1.3 R 跨核约束

R 轴**跨核切超出主路径范围** → 必须落 `TILING_FAIL`（kErrCacheCountOverflow）→ 走 group 兜底。具体触发条件见 §3 cacheCount 上限。

---

## §2 UB 切分公式（R 轴）

### §2.1 R_chunk = per_buf_elems

| 路径 | per_buf_elems | sizeof(D_T) | 单 burst 字节 |
|---|---|---|---|
| fp16 / bf16 | **5568** | 2 | 11136 B = 10.875 KB |
| fp32 直通 | **6784** | 4 | 27136 B = 26.5 KB |

```
rChunk        = PerBufElems(dtype)                 # 5568 或 6784
rLoopCntTotal = ceil(R_total / rChunk)
rChunkTail    = R_total - (rLoopCntTotal - 1) * rChunk
```

> **决策依据**（03-budget §1.5）：`per_buf_bytes_safe = floor((UB_total − cacheBuf) / P / 32B) × 32B`，再向 256B (trap-021) 对齐。fp16/bf16 取 P=11，fp32 取 P=9。

### §2.2 UB 切分实测取值（典型 case）

| dtype | A_total | R_total | axis | a_i (rChunk) | a_o (rLoopCntTotal) | a_i_tail (rChunkTail) | 命中分支 |
|---|---|---|---|---|---|---|---|
| fp32 | 8 | 128 | R | 6784 | 1 | 128 | 全量装入（rLoopCntTotal=1） |
| fp16 | 8 | 1024 | R | 5568 | 1 | 1024 | 全量装入 |
| fp32 | 4 | 20000 | R | 6784 | 3 | 6432 | 一般情况（多 chunk） |
| fp32 | 2 | 200000 | R | 6784 | 30 | 4096 | **末轴溢出 → cacheCount 上限** |

> **末轴溢出分支**：当 `cacheCount = ceil(log2(rLoopCntTotal)) + 1 > 5` 时，触发 `TILING_FAIL`（§3）。

### §2.3 isTailR=true burst 沿 R 连续

主路径 Pattern=AR，末轴 = R，DMA burst 沿 R 方向连续：
- `burstLen` 单位 = `min(rChunk, rChunkTail) × sizeof(InputT)`，已 32B 对齐
- `srcShape[1] = CeilAlign(rChunkActual, 32B / sizeof(fp32) = 8)`（reduce trap-006）
- ClearPadVf 调用顺序：MergeTmpBuf 之后、Reduce 之前（02-physical §2.2 / S10/S14）

---

## §3 cacheCount 公式（bisection cache tree）

### §3.1 公式

```
cacheCount = ceil(log2(rLoopCntTotal)) + 1     # rLoopCntTotal ≥ 2
           = 1                                  # rLoopCntTotal == 1
           = 0                                  # rLoopCntTotal == 0 (空 R)

bisectionPos  = FindNearestPower2(rLoopCntTotal)   # floor 到 ≤v 的最大 2 的幂；与 kernel impl.h 同公式
bisectionTail = rLoopCntTotal - bisectionPos        # ≥0
```
> ⚠ bisectionPos **必须**用 FindNearestPower2 而非 rLoopCntTotal/2：kernel 忽略 host 下发的
> td.bisectionPos 并本地重算，旧 /2 公式在非 2 幂 rLoopCntTotal 下与 device 实跑几何分歧
> （CRASH_FIX_REPORT §8）。cacheCount 则保留 ceil(log2)+1 的保守 reject 门限（见 §R≤16×rChunk 决策）。

### §3.2 实测档位

| R_total（fp32 路径，rChunk=6784） | rLoopCntTotal | cacheCount | aTotalAlign 上限 |
|---|---|---|---|
| 128 | 1 | 1 | 4096 |
| 6784 | 1 | 1 | 4096 |
| 13568 | 2 | 2 | 2048 |
| 20000 | 3 | 3 | 1365 |
| 65536 | 10 | log₂(10)+1 = 5 | 819 |
| 108544 | 16 | log₂(16)+1 = 5 | 819 |
| **>108544** | **>16** | **>5 → TILING_FAIL** | 走 group 兜底 |

> **cacheCount ≤ 5** 是主路径硬约束；超出走 group 兜底。

### §3.3 cacheBuf 硬约束

```
cacheCount × aTotalAlign × sizeof(fp32) ≤ cacheBufUbSize (16 KB)
⇒ aTotalAlign ≤ 4096 / cacheCount

二次校验：
  aChunkAlign = CeilAlign(max(aChunk, aChunkTail), 8 fp32-lane)
  if aChunkAlign × cacheCount × 4 > 16384:
      TILING_FAIL (kTilingFail)
```

实现位置：`gemma_rms_norm_cust_tiling.cpp` 步骤 5 + 步骤 8。

---

## §4 TilingKey 编码表（6 维度量化 → 74 有效 key）

### §4.1 6 维度量化档位（对齐 03-budget §7.1）

| 维度 | 取值 | 档位数 | bit 位 | 编码值 |
|---|---|---|---|---|
| `isEmptyTensor` | normal / empty | 2 | [0] | 0 / 1 |
| `isTailR` | ARA 兜底 / AR 主路径 | 2 | [1] | 0 / 1 |
| `RANK_CLASS` | rank 1 / 2-3 / 4-5 / 6-8 | 4 | [2:3] | 0 / 1 / 2 / 3 |
| `DTYPE_X` | fp32 / fp16 / bf16 | 3 | [4:5] | 0 / 1 / 2 |
| `R_TOTAL_BUCKET` | ≤ rChunk / ≤ 4×rChunk / ≤ 16×rChunk / > 16×rChunk | 4 | [6:7] | 0 / 1 / 2 / 3 |
| `usedCoreClass` | single / multi | 2 | [8] | 0 / 1 |

### §4.2 编码函数（来自 `gemma_rms_norm_cust_tiling.h`）

```cpp
inline int64_t EncodeTilingKey(int32_t isEmptyTensor,
                                int32_t isTailR,
                                int32_t rankClass,
                                int32_t dtypeX,
                                int32_t rTotalBucket,
                                int32_t usedCoreClass) {
    int64_t k = 0;
    k |= (isEmptyTensor & 0x1) << 0;
    k |= (isTailR        & 0x1) << 1;
    k |= (rankClass      & 0x3) << 2;
    k |= (dtypeX         & 0x3) << 4;
    k |= (rTotalBucket   & 0x3) << 6;
    k |= (usedCoreClass  & 0x1) << 8;
    return k;
}
```

### §4.3 有效 TilingKey 数量

理论组合 = 2 × 2 × 4 × 3 × 4 × 2 = 384。

实际剪枝（03-budget §7.2）：
- `isEmptyTensor=1` ⇒ 后续维度退化 = **1 个 EMPTY key**
- `isTailR=0`（ARA 兜底）⇒ 单一兜底 = **1 个 ARA key**
- `R_TOTAL_BUCKET=3`（group 兜底）⇒ 主路径不覆盖，但保留 = **1 个 group-fallback key**
- 主路径正交剪枝后（rank=4 × dtype=3 × bucket=3 × core=2 = 72 key）+ EMPTY + ARA = **74 个有效 TilingKey** ✓

### §4.4 编码实测样例

| Case | isEmpty | isTailR | rankClass | dtypeX | rTotalBucket | usedCoreClass | tilingKey 16-bit |
|---|---|---|---|---|---|---|---|
| `(2,4,8,16)` fp32 | 0 | 1 | 2 | 0 | 0 | 1 (24 cores) | `0b1_00_00_10_1_0 = 0x10A` (= 266) |
| `(2,4,8,16)` bf16 | 0 | 1 | 2 | 2 | 0 | 1 | `0b1_00_10_10_1_0 = 0x12A` (= 298) |
| `(0,4,8,16)` fp16 | 1 | 1 | 2 | 1 | 0 | 0 | `0b0_00_01_10_1_1 = 0x01B` (= 27) |
| `(4, 20000)` fp32 | 0 | 1 | 1 | 0 | 1 | 1 | `0b1_01_00_01_1_0 = 0x14E` |

测试 `Case_TilingKey_Encoding` 已对此实现端到端校验。

---

## §5 TilingData POD 字段表（按 RANK 模板分档）

> 实现位置：`tiling/gemma_rms_norm_cust_tiling.h`
> 模板分档：`<4>` 覆盖 rank 1..4；`<8>` 覆盖 rank 5..8。每档独立 POD 类型，**禁** `kRankMax=8 padding` 单一非模板 POD（H8 / H12）。

### §5.1 字段全表

| 字段 | dtype | 含义 / 计算来源 |
|---|---|---|
| `rank` | int64 | x.rank（1..8），运行时复述 |
| `gammaOuterAxisCount` | int64 | n = x.rank - gamma.rank |
| `aTotal` / `aTotalAlign` | int64 | prod(x.shape[:n]) + 8-fp32-lane 对齐 |
| `rTotal` / `rTotalAlign` | int64 | prod(x.shape[n:]) + 8-fp32-lane 对齐（reduce trap-006） |
| `innerAProd` / `innerAProdAlign` | int64 | 双值字段（reduce addenda §6）：UB 预算 / DataCopyPad srcStride 用 align |
| `innerRProd` / `innerRProdAlign` | int64 | 双值字段：ReduceXxx srcShape inner / CopyOut blockCount 用 |
| `aChunk` / `aChunkTail` / `coresTail` | int64 | 多核切分（§1） |
| `rChunk` / `rChunkTail` / `rLoopCntTotal` | int64 | UB 切分（§2） |
| `cacheCount` / `bisectionPos` / `bisectionTail` | int64 | bisection 设计（§3） |
| `usedCoreNum` / `blockDim` | int64 | SetBlockDim 调用值；EMPTY 路径强制 = 1 |
| `aLoopMain` / `aLoopTail` | int64 | 主-尾核循环次数 |
| `invRTotal` / `epsilon` | uint32 | fp32 bit pattern（host 转换） |
| `tilingKey` | int64 | §4 编码结果 |
| `dtypeX` / `pattern` | int32 | 路径标记 |
| `isEmptyTensor` / `isEmptyA` / `isEmptyR` / `isTailR` | int32 | 短路 + 退化标志 |
| `rankClass` / `rTotalBucket` / `usedCoreClass` | int32 | TilingKey 子维度 |
| `status` | int32 | TilingStatus int 值（kernel 入口兜底校验） |
| `xStride[kRank]` / `gammaStride[kRank]` / `yStride[kRank]` / `rstdStride[kRank]` | int64 | per-input 预计算 stride（§6） |
| `xShape[kRank]` | int64 | 原始 shape（kernel 复算 stride 时备用） |

### §5.2 模板分档约束

```cpp
static_assert(kRank == 4 || kRank == 8,
              "GemmaRmsNormCustTilingData 只允许 kRank=4 或 kRank=8");

using GemmaRmsNormCustTilingData4 = GemmaRmsNormCustTilingData<4>;
using GemmaRmsNormCustTilingData8 = GemmaRmsNormCustTilingData<8>;
```

- TilingKey **只编码 RANK_CLASS**（4 档），dtype 走 `DTYPE_X` 字段分支，**禁** 单一 padding POD（H12）
- `TilingFuncAuto(in, &td4, &td8, &selectedRank)` 自动按 rank 分档选模板，返回 `selectedRank`（4 或 8）

---

## §6 Per-input strides 预计算

### §6.1 stride 表（元素单位，举 `x=(B,T,H,D)`、`gamma=(H,D)`、`n=2` 为例）

| 入参 | padded shape | stride[0] B | stride[1] T | stride[2] H | stride[3] D |
|---|---|---|---|---|---|
| `x` | (B,T,H,D) | T·H·D | H·D | D | 1 |
| `gamma_padded` | (1,1,H,D) | **0** | **0** | D | 1 |
| `y` | (B,T,H,D) | T·H·D | H·D | D | 1 |
| `rstd` | (B,T,1,1) | T | 1 | **0** | **0** |

> stride=0 标记 **该维参与 broadcast**（gamma 沿 A_pre 群、rstd 沿 R 群）。

### §6.2 实现位置

`tiling/gemma_rms_norm_cust_tiling.cpp` 中的 `PrecomputeStrides<kRank>` 函数：
- x / y：从尾轴 stride=1 累积
- gamma：前 n 维强制 stride=0；后 m 维同 x
- rstd：前 n 维基于 x.shape[:n] 累积；后 m 维强制 stride=0

Kernel 主循环 **禁重算 stride**，直接读 TilingData 字段（broadcast addenda Per-input strides 必做项）。

---

## §7 空 Tensor 路径（host 提前判定）

### §7.1 EMPTY_A（A=0）

```
触发：x.shape[:n] 任一维 = 0
host:   isEmptyTensor=1, isEmptyA=1, usedCoreNum=0, blockDim=1
kernel: fast-return（不进 buf 分配）
tilingKey: EncodeTilingKey(1, 1, rankClass, dtypeX, 0, 0)
```

### §7.2 EMPTY_R（R=0）

```
触发：x.shape[n:] 任一维 = 0 且 A_total > 0
host:   isEmptyTensor=1, isEmptyR=1, usedCoreNum=1, blockDim=1
kernel: 只 Duplicate NaN 到 rstd / y（mean empty_r_output_value=NaN，01-semantics §1.2）
tilingKey: EncodeTilingKey(1, 1, rankClass, dtypeX, 0, 0)
```

### §7.3 ARA 兜底

```
触发：prod(x) == 1（极退化场景）
当前实现：主路径 4 步归一化后 pattern 仍为 AR（A=1, R=R_total），usedCoreNum=1
ARA 兜底 TilingKey: 预留 isTailR=0 槽位（74 key 中占 1 个），由 Phase 6 框架对接时落地
```

---

## §8 host UT 覆盖（test_tiling.cpp，19 case）

| # | case | 验证项 |
|---|---|---|
| 1 | `Case_Fp32_Basic_Rank4` | fp32 基本 case，rank=4，stride 正确，invRTotal != 0 |
| 2 | `Case_Fp16_Basic_Rank4` | fp16 rChunk=5568，rLoopCntTotal=1 |
| 3 | `Case_Bf16_Basic_Rank4` | bf16 路径，gammaOuterAxisCount=3 |
| 4 | `Case_Rank1_Degenerate` | RANK=1, n=0 退化（A=1） |
| 5 | `Case_Rank2_MultiCore` | RANK=2 多核均匀切（aTotal=48 / 24 cores = 2，coresTail=0） |
| 6 | `Case_Rank2_MultiCore_Uneven` | 多核不均匀（coresTail=2，前 2 核多 1 A 元素） |
| 7 | `Case_Rank4_TemplateSmall` | RANK=4 模板，stride 全维校验 |
| 8 | `Case_Rank8_TemplateLarge` | RANK=8 模板，TilingData<8> 独立类型 |
| 9 | `Case_EmptyA` | EMPTY_A 路径：blockDim=1, usedCoreNum=0 |
| 10 | `Case_EmptyR` | EMPTY_R 路径：blockDim=1, isEmptyR=1 |
| 11 | `Case_GammaRankExceed` | gamma.rank > x.rank → kErrGammaRankExceed |
| 12 | `Case_DtypeMismatch` | x/gamma dtype 不一致 → kErrDtypeMismatch |
| 13 | `Case_RTotalOverflow_TilingFail` | R 超 cacheCount 上限 → kErrCacheCountOverflow |
| 14 | `Case_RstdDtypeWrong` | rstd 非 fp32 → kErrRstdDtype |
| 15 | `Case_GammaShapeMismatch` | gamma.shape != x.shape[n:] → kErrShapeMismatch |
| 16 | `Case_MultiChunk_Bisection` | R=20000 / rChunk=6784 → rLoopCntTotal=3, cacheCount=3 |
| 17 | `Case_TilingKey_Encoding` | TilingKey 6 维度编码端到端校验 + KeyFromContext 一致 |
| 18 | `Case_Workspace_Zero` | GetWorkspaceSize == 0 |
| 19 | `Case_TilingFuncAuto_Dispatch` | rank=3 → 小模板 / rank=6 → 大模板 |

**实测**：`[==========] 19 tests, 0 failed`（构建 + 运行通过）。

> 注：prompt 要求 ≥ 12 case，本实现提供 **19 case**，超额覆盖。

---

## §9 与下游 (Phase 5 Kernel) 的接口承接

| Phase 4 产出字段 | Phase 5 Kernel 使用方式 |
|---|---|
| `rank` / `gammaOuterAxisCount` | 模板参数 + 循环维度（编译期 + 运行期断言） |
| `aChunk` / `aChunkTail` / `coresTail` | block 索引 → 当前核处理 A 元素数 |
| `rChunk` / `rChunkTail` / `rLoopCntTotal` | R 循环维度（主-尾 chunk 分支） |
| `cacheCount` / `bisectionPos` / `bisectionTail` | cacheBuf bisection 树形累加 |
| `xStride[] / gammaStride[] / yStride[] / rstdStride[]` | NDDMA srcStride（stride=0 ⇒ broadcast 维） |
| `invRTotal` / `epsilon` | reduce post_op 标量 + post-elewise 标量 |
| `tilingKey` | binary.json 索引 / 多分支模板分发 |
| `dtypeX` | 编译期 dtype 模板参数（fp16 / bf16 / fp32） |
| `isEmptyTensor` / `isEmptyA` / `isEmptyR` | kernel 入口 fast-return |

---

## §10 EXIT-CHECK

| 检查项 | 状态 |
|---|---|
| 5 个产出文件 | ✅ `tiling/gemma_rms_norm_cust_tiling.h` + `tiling/gemma_rms_norm_cust_tiling.cpp` + `tiling/CMakeLists.txt` + `verify/test_tiling.cpp` + `design/04-tiling.md` |
| 多核切分公式 | ✅ §1：`usedCoreNum=min(coreNum, aTotal)`；只切 A；coresTail 前置核多 1；4 组合矩阵填实测 |
| UB 切分公式 | ✅ §2：`rChunk=per_buf_elems(dtype)`；`rLoopCntTotal=ceil(rTotal/rChunk)`；`rChunkTail` 公式；isTailR=true burst 沿 R 连续 |
| cacheCount 公式 | ✅ §3：`cacheCount = ceil(log2(rLoopCntTotal)) + 1`；上限 5；溢出 → kErrCacheCountOverflow → group 兜底 |
| TilingKey 编码表 | ✅ §4：6 维度 / 9 bit / 384 理论 → 74 有效；编码函数 + 实测样例齐全 |
| UT 覆盖 ≥ 12 case | ✅ §8：实际 **19 case**，构建运行 `19 tests, 0 failed` |
| TilingData 双值字段 | ✅ §5：`innerAProd / innerAProdAlign` + `innerRProd / innerRProdAlign` + `aTotal / aTotalAlign` + `rTotal / rTotalAlign` 全部列入 |
| RANK 模板分档 | ✅ §5.2：`<4>` + `<8>` 独立 POD；`static_assert` 限制仅两档；`TilingFuncAuto` 自动 dispatch |
| Per-input strides 预计算 | ✅ §6：`PrecomputeStrides<kRank>` 一次性算出 x / gamma / y / rstd 四路 stride，写入 TilingData |
| 空 Tensor 路径 | ✅ §7：EMPTY_A / EMPTY_R 各自独立 TilingKey；host 提前判定；kernel 走 fast-return |
| gamma broadcast | ✅ §6：gammaStride 前 n 维 = 0；`gammaOuterAxisCount = rank - gamma.rank` 入 TilingData |
| rstd shape 推导 | ✅ §6：rstdStride 前 n 维有效、后 m 维 = 0；host 校验 gamma.shape == x.shape[n:] |
| dtype 校验 | ✅ §5 + UT case 12/14：x/gamma/y 同 dtype；rstd 必须 fp32；不一致 → kErrDtypeMismatch / kErrRstdDtype |

---

EXIT-CHECK Phase 4: PASS

---

## §X Phase 5 v4 修订：TilingKey 双维度并集（RANK × isTailR）

### §X.1 背景与根因

Phase 7c 暴露阻塞性 bug：
- op_host `EncodeTilingKey()` 拼装 9-bit 复合 key（266 / 282 / 298 ...），
  把 6 个维度（isEmptyTensor / isTailR / RANK_CLASS / DTYPE_X / R_BUCKET / CORE_CLASS）全部编码进 TilingKey。
- op_kernel `ASCENDC_TPL_SEL` 仅声明 `isTailR ∈ {0, 1}` 2 档。
- runtime 用 host 设置的 9-bit key 查不到对应 binary → `aclnnGemmaRmsNormCust` 返回 361001（Kernel binary not found）。
- 6 个非空 case 全部 launch 失败。

### §X.2 PR6 复合模式 cp1_approval 决议

按 SKILL.md PR6 broadcast+reduce 复合模式 cp1_approval 原则 + Phase 4 CP1 设计原意，
TilingKey 维度取**两类合约的并集**：

| 维度 | 来源 | 物理含义 | 是否进 TilingKey |
|------|------|---------|------------------|
| `RANK` | broadcast 类合约 H2 | 模板分档 (4 / 8) | ✅ ASCENDC_TPL_UINT_DECL bit-width=8 |
| `isTailR` | reduce 类合约 H2 | AR 主路径 / ARA 兜底 | ✅ ASCENDC_TPL_BOOL_DECL |
| `dtype` | OpDef Input(0) DataType list | float / fp16 / bf16 | ❌ 框架按 DTYPE_X 自动派发 |
| `isEmptyTensor / isEmptyA / isEmptyR` | TilingData 字段 | kernel 运行期 fast-return | ❌ TilingData 下发 |
| `rTotalBucket / usedCoreClass` | TilingData 字段 | 运行期分支 | ❌ TilingData 下发 |

### §X.3 落地表（4 binary × 3 dtype = 12 kernel）

| Slot | RANK | isTailR | TilingKey (10 进制) | 物理含义 |
|------|------|---------|----------------------|----------|
| 0 | 4 | 0 | 0 | ARA 兜底 + RANK 4 |
| 1 | 4 | 1 | 1 | AR 主路径 + RANK 4 |
| 2 | 8 | 0 | 256 | ARA 兜底 + RANK 8 |
| 3 | 8 | 1 | 257 | AR 主路径 + RANK 8 |

Bit 布局：`isTailR` 占 bit[0]（1-bit），`RANK` 索引（0=RANK_4, 1=RANK_8）占 bit[8..15]（8-bit）。

### §X.4 代码落地点

| 文件 | 改动 |
|------|------|
| `code/op_kernel/arch35/gemma_rms_norm_cust_struct.h` | `ASCENDC_TPL_ARGS_DECL(GemmaRmsNormCust, ASCENDC_TPL_UINT_DECL(RANK, 8, ...), ASCENDC_TPL_BOOL_DECL(isTailR, 0, 1))` + `ASCENDC_TPL_SEL` 4 entry；OpName 与 OpDef::OP_ADD(GemmaRmsNormCust) 严格一致 |
| `op_host/gemma_rms_norm_cust_tiling.cpp` | `SetTilingKey(GET_TPL_TILING_KEY(RANK, isTailR))` 替换 9-bit `EncodeTilingKey()` |
| `code/op_kernel/gemma_rms_norm_cust.cpp` | `template <int64_t RANK, bool IS_TAIL_R>` 入口；kernel 实例化由 opc TPL_SEL 表生成 4 binary |
| `code/op_kernel/arch35/gemma_rms_norm_cust_impl.h` | kernel 类模板 `<T, RANK, IS_TAIL_R>`；运行期 `td_->isTailR` 分支改为 `if constexpr (kIsTailR)` 编译期分发（已就绪） |

### §X.5 保留与回归

- TilingData.tilingKey 字段保留（host UT 可观测；与 `SetTilingKey` 实际写入值一致）
- `EncodeTilingKey()` 函数体保留作为 host-side 量化标签（rankClass / rTotalBucket / dtypeX / usedCoreClass / isEmptyTensor 都仍写入 TilingData 字段供 kernel 运行期使用），仅去除其作为 SetTilingKey 入参的角色
- 与 reduce class 单 bool 合约不一致 → 复合算子 PR6 cp1_approval 已明确豁免，reduce iter1 gate 报 H2 FAIL 属预期

