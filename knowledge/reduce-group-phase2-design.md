---
name: reduce-group-design
description: Group reduce 模板设计 — A×R 2D 网格分核，Phase 1 复用 normal 骨架写 workspace，Phase 2 RA mini-kernel 二次 reduce
type: reference
---

# Reduce Group 模板设计

> ⚠️ **本文档是差分文档**：只描述 Group 模板与 Normal 模板的差异及 Phase 2 新增逻辑。
> Normal 模板的完整设计见同目录下的 `reduce-kernel-skeleton.md`、`reduce-split-strategy.md`、
> `reduce-ub-partition-method.md`、`reduce-tilingkey-data.md`。
>
> Group 模板与 Normal 模板**共享同一个 Kernel 类、同一份 TilingData、同一个 Tiling 函数入口**。
> Phase 1 部分复用 Normal 内核骨架（CopyIn → pre_elewise → Phase A/B 二分缓存树 → Reduce 复用；
> 多核映射从 A-only 改为 A×R 2D，CopyOut 目标从 yGm 改为 workspace fp32，post_op/post_elewise 推迟到 Phase 2）。

---

## 前置：数据流总览

### 三条路径的数据流

normal 模板把 pre_elewise / Reduce / post_op / post_elewise 全压在一个 kernel 内完成。group 模板拆成两阶段：

```
Normal:   GM_x ──→ CopyIn → pre_elewise → Reduce → post_op → post_elewise → CopyOut ──→ GM_y

Group P1: GM_x ──→ CopyIn → pre_elewise → Reduce ──→ CopyOut ──→ workspace (fp32)
Group P2: workspace ──→ CopyIn → Reduce → post_op → post_elewise → CopyOut ──→ GM_y
```

> **关键分工**：post_elewise 只在 Phase 2 做；Phase 1 输出到 workspace 的是纯 partial reduce 中间结果，不经过 post_elewise，也不经过 post_op（mean 的 ÷R 推迟到 Phase 2）。Phase 1 的 Reduce 只消解"分配给本核的那一段 R"，Phase 2 的 Reduce 消解"所有核分组的 rGroupCnt 维"——两次 Reduce 串联合并等价于 normal 的一次全 R reduce。

### Phase 2 输入输出

| 项目 | Phase 1 产出 | Phase 2 输入 |
|------|-------------|-------------|
| 数据来源 | 每核沿局部 R 段 reduce 后写 workspace | workspace |
| 形状 | `[rGroupCnt, aTotal]` | `[rGroupCnt, aTotal]` |
| dtype | fp32 | fp32 |
| 语义 | 对每段 R 的部分 reduce 结果（未做 mean 除法） | 同左 |
| 经过 post_elewise | ❌（Phase 1 不做） | ✅（Phase 2 Reduce 之后做） |

输出 = GM y `[aTotal]`，dtype = D_T。

### Pattern：不补轴

workspace 排布 `[rGroupCnt, aTotal]` = `[R, A]`，外 R 内 A，axisNum=2，尾轴 A。

**Phase 2 不补 leading A=1**。normal 模板补 leading A 是为了保证多轴 pattern 下 aSplit/rSplit 选轴逻辑一致；Phase 2 只有 2 根轴，外 R 内 A 是 RA pattern 的最简形态。

| 属性 | 值 |
|------|-----|
| axisNum | 2 |
| pattern | RA |
| isTailR | 0 (tail = A) |
| UB bundle 顺序 | `[R_bundle 在外, A_bundle 在内]` |
| ReduceXxx Pattern | `Pattern::Reduce::RA` |

### 两阶段计算分工

| 步骤 | Phase 1 | Phase 2 |
|------|---------|---------|
| CopyIn x（GM 原始数据）| ✅ | — |
| pre_elewise（CastSquare / CastExp / …）| ✅ | — |
| Reduce（消解部分 R）| ✅（分配给本核的局部 R 段）| ✅（消解 rGroupCnt 全 R 维）|
| CopyOut | → workspace fp32 | → GM y D_T |
| post_op（mean 的 ÷R_total）| — | ✅（Reduce 后、post_elewise 前） |
| post_elewise（算子特有后处理）| — | ✅ |
| CopyIn postReduceInput | — | ✅（有 post_elewise 时） |

Phase 2 读的 workspace 数据**已经是"经过 pre_elewise + 沿一段 R 做完 partial reduce" 的 fp32 值**。Phase 2 kernel 不再做 preReduce 操作，CopyIn 就是 fp32，直接进入 Reduce。

---

# 第一篇：Tiling（Host 侧）

## 一、触发条件

> 📎 新增

Phase 1 复用 normal 模板的 UB 切分，拿到两个外层循环的扁平计数：

```
aOuter = aLoopCntTotal       # A 方向外层总 chunk 数
rOuter = rLoopCntTotal       # R 方向外层总 chunk 数
```

**触发条件**：A 方向用不满核，且 R 方向有额外并行度。

```
if aOuter > coreNum / 2                           → normal   # A 够分核
else if rOuter <= 1                                → normal   # R 无并行度
else                                               → group
```

> 阈值取 `coreNum / 2` 的原因：A×R 2D 分核时，A 切片不能再被拆分（一个 A 外层 chunk 是 UB 切分后不可分的最小调度单元）。若 `aOuter > coreNum / 2`，FloorAlign 会拽回 aOuter 本身，group 无并行度收益。

## 二、A×R 2D 多核切分

> 📎 新增

A_out × R_out 乘起来一起分核：

```
totalOuter  = aOuter × rOuter
perCoreNum  = CeilDiv(totalOuter, coreNum)
numBlocks   = CeilDiv(totalOuter, perCoreNum)

# 对齐到 aOuter —— 保 2D 网格整齐、负载均匀
# aOuter < numBlocks 恒成立（group 触发条件 aOuter ≤ coreNum/2 && rOuter ≥ 2 保证）
if (CeilAlign(numBlocks, aOuter) <= coreNum)
    numBlocks = CeilAlign(numBlocks, aOuter)
else
    numBlocks = FloorAlign(numBlocks, aOuter)

usedCoreNum = numBlocks
SetBlockDim(usedCoreNum)
```

拆回 A / R 两维：

```
rGroupCnt = numBlocks / aOuter                            # = rGroups，workspace R 维大小
                                                              # numBlocks 已对齐到 aOuter，整除
rPerCore  = CeilDiv(rOuter, rGroupCnt)                    # 每核处理的 R chunk 数，kernel 侧现算
```

> **`aPerCore = 1` 恒成立**：`numBlocks` 被对齐到 `aOuter` 的倍数 → `aGroupCnt = aOuter`。每个核只处理 1 个 A chunk。Phase 1 kernel 只需算 R 方向的 `rPerCore`。

## 三、SetScheduleMode

> 📎 新增

group 模板使用 SyncAll 做 Phase 1→Phase 2 全核同步。host 端必须调用 `SetScheduleMode(1)`，告诉框架需要等 `usedCoreNum` 个核都空闲时才启动该算子，防止多核同步挂死。

```cpp
if (ctx.isGroup) {
    OP_CHECK_IF(context->SetScheduleMode(1) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "Failed to set ScheduleMode!"),
                return ge::GRAPH_FAILED);
}
```

## 四、Workspace 分配

> 📎 新增

算子自身 workspace（用户空间）：

```
usrWorkspaceBytes = rGroupCnt × aTotal × sizeof(fp32)
                  = rGroupCnt × ∏(A 轴 axisShape) × 4
```

group 模板使用了 SyncAll，host 端需加上框架系统 workspace：

```cpp
auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
size_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
if (isGroup) {
    ws[0] = usrWorkspaceBytes + sysWorkspaceSize;
} else {
    ws[0] = sysWorkspaceSize;
}
```

## 五、TilingKey 扩展

> 📎 扩展 [reduce-tilingkey-data.md](reduce-tilingkey-data.md) §一（TilingKey 设计）

在 normal 两个 bool（`isEmptyTensor`, `isTailR`）基础上新增第三个：

```cpp
ASCENDC_TPL_ARGS_DECL(
    ReduceGeneric,
    ASCENDC_TPL_BOOL_DECL(templateType, 0, 1),   // 0=normal/empty, 1=group
    ASCENDC_TPL_BOOL_DECL(isEmptyTensor, 0, 1),
    ASCENDC_TPL_BOOL_DECL(isTailR, 0, 1),
);
```

合法组合：

| templateType | isEmptyTensor | isTailR | 模板 |
|-------------|--------------|---------|------|
| 0 | 0 | 0/1 | normal（现有） |
| 0 | 1 | 0 | empty（现有） |
| 1 | 0 | 0/1 | **group**（新增） |
| 1 | 1 | — | 非法（group 不与 empty 组合） |

> Phase 1 和 Phase 2 共享同一个 group TilingKey。Kernel 内用 SyncAll 前后的控制流区分 Phase 1 / Phase 2。

## 六、TilingData 增量

> 📎 增量 [reduce-tilingkey-data.md](reduce-tilingkey-data.md) §二（TilingData 结构体）

在 normal TilingData struct 末尾追加一个字段：

```cpp
int64_t rGroupCnt;          // Phase 1 分组数 = Phase 2 R 维度（host 端填，kernel 读）
```

Phase 2 的大小核字段（`aSmallCoreLoopCnt_p2`、`aBigCoreCnt_p2`、`aBigCoreLoopCnt_p2`、`usedCoreNum_p2`）由 kernel 侧用 `usedCoreNum`（TilingData 现有字段）现算，不单独存入 TilingData。

> mean 的 `invRTotal` 复用 TilingData 已有字段，不新增。R_total 在 group 和 normal 下完全相同（两次 Reduce 合起来消解了全 R）。

## 七、Host 端校验

> 📎 新增

### R 全载正确性校验

R 全载的前提：`rGroupCnt × sizeof(fp32) ≤ preReduceUbSize`（至少 1 个 fp32 / R 行）。FloorAlign 到 8 后，实际 UB 占用 = `rGroupCnt × aUbFactor × 4B ≤ preReduceUbSize`，由 FloorAlign 在 kernel 侧数学保证（`FloorAlign(x,8) ≤ x`，不溢出）。

host 端仅需确保 `rGroupCnt ≥ 1`。若 preReduceUbSize 异常小（不足 1 个 fp32）则 Phase 1 tiling 本身已失败，不会走到 group 判定。

### 与 EMPTY 模板互斥

Phase 1 进入 group 模板的前提 = normal 模板判定 aLoopCntTotal 不足 → 隐含 `∀A > 0 ∧ ∀R > 0`。group 不与 empty 组合，tilingkey 共用 normal 的 `isEmptyTensor=0`。

## 八、Binary 实例数

> 📎 新增

Phase 2 是 group 内核类的一个成员函数（`ReduceGroupKernel::Phase2Process()`），不是独立算子入口。不新增加编译实例数。

---

# 第二篇：Kernel（Device 侧）

## 一、Phase 1：复用 Normal 写 Workspace

Phase 1 完全复用 normal 模板的内核骨架（同一个 kernel 函数入口，SyncAll 之前走 normal 路径），差异只在多核映射和 CopyOut 目标。

### 1.1 复用对照表

> 📎 复用 [reduce-kernel-skeleton.md](reduce-kernel-skeleton.md) §三~§七

| normal 模块 | Phase 1 | 说明 |
|------------|---------|------|
| UB 切分 | 直接复用 | aSplit/rSplit climb、预算反解、扩 A 不变 |
| 缓存树 / bisection | 直接复用 | 核内 R 段仍走 Phase A/B 二分累加 |
| pre_elewise | 直接复用 | Cast / Square / Exp 等在 Reduce 之前完成 |
| ProcessOneRChunk | 直接复用 | CopyIn → pre_elewise → Reduce |
| 多核映射 | **微调** | A-only → A×R 2D 网格（见 §1.2） |
| CopyOut | **微调** | 详见 §1.3 |
| post_op | **跳过** | 推迟到 Phase 2 |
| post_elewise | **跳过** | 推迟到 Phase 2 |
| MTE3 + SyncAll | **新增** | CopyOut 后保证 workspace 写对 Phase 2 可见（见 §1.4） |

### 1.2 2D 坐标计算

> 📎 替换 [reduce-kernel-skeleton.md](reduce-kernel-skeleton.md) §八（blockIdx→aLoop 解码）

Phase 1 每个核根据 `blockIdx` 计算自己的 2D 坐标和负责的 (A, R) 段。全部 kernel 侧现算，不依赖额外 TilingData：

```
// kernel 侧读取
usedCoreNum = tilingData.usedCoreNum       // 已有字段
aOuter      = tilingData.aLoopCntTotal     // 已有字段
rOuter      = tilingData.rLoopCntTotal     // 已有字段
rGroupCnt   = tilingData.rGroupCnt         // 唯一新增字段

// 2D 网格坐标
aChunkIdx   = blockIdx / rGroupCnt         // 0 .. aOuter-1
rChunkIdx   = blockIdx % rGroupCnt         // 0 .. rGroupCnt-1

// R 方向偏移（A 侧 aPerCore=1 退化）
rPerCore    = CeilDiv(rOuter, rGroupCnt)
rStart      = rChunkIdx × rPerCore
rEnd        = min(rStart + rPerCore, rOuter)

// A 方向偏移（恒为 aChunkIdx → aChunkIdx+1，末 chunk 由 normal unravel 自然兜尾）
aStart      = aChunkIdx
aEnd        = aChunkIdx + 1
```

> Phase 1 核内完全复用 normal 的 aLoop 调度逻辑。`aChunkIdx` 即 normal 的 aLoopIdx，A 方向不需要额外切分或大小核。

### 1.3 CopyOut 改造：cache 树根 → workspace

> 📎 修改 [reduce-kernel-skeleton.md](reduce-kernel-skeleton.md) §三末尾（PostElewiseAndCopyOut）

Phase 1 的 CopyOut 从 **cache 树根（VECCALC, fp32）** 直接 DataCopyPad(MTE3) 到 workspace。

**局部二分树参数**：Phase 1 每核只处理 `rPerCore` 个 R chunk（非全局 `rLoopCntTotal_`）。`bisectionPos`/`bisectionTail`/`cacheCount` 均按 `rPerCore` 局部重算，`GetCacheID(i)` 以局部下标 `i` 调用，和全局二分树逻辑一致。`Phase1OutputToWorkspace` 中用同样的局部参数定位 cache 树根。

**MTE3 参数模式**：与 normal `PostElewiseAndCopyOut` 完全一致，仅 `sizeof(D_T)` → `sizeof(float)`：

| 场景 | blockLen | blockCount | srcStride |
|------|----------|------------|-----------|
| tail-R | `aLen × innerAProd_ × sizeof(float)` | 1 | 0 |
| tail-A + aSplit==lastA | `aLen × sizeof(float)` | 1 | 0 |
| tail-A + aSplit!=lastA | `lastASize × sizeof(float)` | `aLen × innerAProd_ / lastASize` | 见下文 |

`dstStride = 0`（workspace dense 排布）。

**⚠ srcStride：padding gap 的 32B 量化**：cache 树 padding 在 Phase 1 CopyIn 阶段按 **DType 的 bsElem**（`= 32 / sizeof(D_T)`）计算，但元素已变为 fp32。相邻 block 间 gap = `(lastASizeAlign - lastASize) × sizeof(float)` 字节：

```
lastASizeAlign = CeilAlign(lastASize, 32 / sizeof(D_T))
srcStride = (lastASizeAlign - lastASize) × sizeof(float) / 32
```

gap 最大 `(bsElem_DType - 1) × 4B`，对 fp32/fp16 均 ≤ 60B，`srcStride` 只能为 0 或 1。

**PipeV → MTE3 fence**：cache 树根在 VECCALC（VF 写入），DataCopyPad 走 MTE3 读出。需在 DataCopyPad 前插入：

```cpp
event_t ev = GetTPipePtr()->FetchEventID(HardEvent::V_MTE3);
SetFlag<HardEvent::V_MTE3>(ev);
WaitFlag<HardEvent::V_MTE3>(ev);
```

确保 cache 树所有 VF 写（DoCachingVf / ReduceRPattern）对 MTE3 可见。

### 1.4 SyncAll

> 📎 新增

Phase 1 CopyOut 后调用 `SyncAll()`，确保所有核的 workspace 写完成后再进入 Phase 2。AscendC `SyncAll()` 自身包含 fence 语义，无需额外的跨核同步原语。

---

## 二、Phase 2：RA Mini-Kernel

Phase 2 kernel 内，切分只对 A：**R 全载于 UB（rUbFactor = rGroupCnt），再按 preIn 可用空间反推 aUbFactor**。所有计算在 kernel 侧完成，不进入 TilingData。

// post_op 与 post_elewise 均在本函数内完成；Phase 1 只写 workspace，不调用本函数。

### 2.1 aUbFactor：由 preInBuf 大小反推

> 📎 新增

Phase 2 的 preInBuf 复用 Phase 1 **开 DB 的那个 preIn 物理槽**（见 §2.4）。该槽单路字节数 = `preReduceUbSize`（已在 TilingData 中，host 端 Phase 1 算好）。R 全载时：

```
preInElems    = preReduceUbSize / sizeof(fp32)          # 该槽容纳的 fp32 元素总数
rUbFactor     = rGroupCnt                               # R 全载，一次装完
aUbFactor_raw = preInElems / rGroupCnt                  # 向下取整：最大可装 A 元素数

# ★ burst 尾轴对齐：仅当 ≥ 8 时 FloorAlign，防止小值归零导致后续除零
if (aUbFactor_raw >= 32 / sizeof(fp32))
    aUbFactor_raw = FloorAlign(aUbFactor_raw, 32 / sizeof(fp32))

# 上界 1：不能超过 Phase 1 outBuf 容量（Phase 2 复用，per-aLoop D_T 输出段）
aUbFactor = min(aUbFactor_raw, postReduceUbSize / sizeof(D_T))

# 上界 2：不能超过 Phase 1 tmpBuf 容量（Phase 2 复用，fp32 reduce dst）
aUbFactor = min(aUbFactor, tmpBufUbSize / sizeof(fp32))

# 上界 3：不能超过 aTotal
aUbFactor = min(aUbFactor, aTotal)

# aUbFactor 被 aTotal 绑定时可能非对齐
aUbFactorAlign = CeilAlign(aUbFactor, 32 / sizeof(fp32))
```

### 2.2 aLoopCntTotal 与大小核均衡

> 📎 复用公式 [reduce-split-strategy.md](reduce-split-strategy.md) §二（大小核均衡）

复用 normal 的 fused aLoop 编码。Phase 2 只有 1 根外层 A（pattern RA，aSplit 就是唯一的 A 轴），outerAProd = 1：

```
aSplitChunkCnt = CeilDiv(aTotal, aUbFactor)
aLoopCntTotal  = aSplitChunkCnt                          # outerAProd = 1

# 大小核均衡（与 normal 同款），核数 = usedCoreNum
aSmallCoreLoopCnt_p2 = aLoopCntTotal / usedCoreNum
aBigCoreCnt_p2       = aLoopCntTotal % usedCoreNum
aBigCoreLoopCnt_p2   = aSmallCoreLoopCnt_p2 + (aBigCoreCnt_p2 > 0 ? 1 : 0)
usedCoreNum_p2       = (aSmallCoreLoopCnt_p2 > 0) ? usedCoreNum : aBigCoreCnt_p2
```

> 与之前"每核 1 段 A_per_core = 固定值"的差异：现在 aUbFactor 由 preIn 空间决定（不一定是 aTotal/usedCoreNum），可能出现 aSplitChunkCnt 分多 chunk，每核处理 ≥ 1 个 aLoopIdx。大小核均衡让负载差 ≤ 1。

### 2.3 blockIdx → [aLoopStart, aLoopEnd) → (aSplitChunkIdx)

> 📎 复用公式 [reduce-split-strategy.md](reduce-split-strategy.md) §二

沿用 normal 的大小核解码：

```cpp
// blockIdx → [aLoopStart, aLoopEnd)
int64_t aLoopStart, aLoopEnd;
if (blockIdx < aBigCoreCnt_p2) {
    aLoopStart = blockIdx * aBigCoreLoopCnt_p2;
    aLoopEnd   = aLoopStart + aBigCoreLoopCnt_p2;
} else {
    aLoopStart = aBigCoreCnt_p2 * aBigCoreLoopCnt_p2
               + (blockIdx - aBigCoreCnt_p2) * aSmallCoreLoopCnt_p2;
    aLoopEnd   = aLoopStart + aSmallCoreLoopCnt_p2;
}

// aLoopIdx → aSplitChunkIdx（outerAProd = 1 退化：外层 A 为空，仅 1 维除法）
int64_t aSplitChunkIdx = aLoopIdx;
int64_t a_off          = aSplitChunkIdx * aUbFactor;
int64_t a_len          = min(aUbFactor, aTotal - a_off);
```

> `a_len < aUbFactor` 即尾 chunk（aSplit 不被 aUbFactor 整除时最后一块 partial）。在 Phase 2 内只影响 CopyIn blockLen 和 Reduce srcShape[1]，不需 ChunkExtension 相关的清零——Phase 2 是单 chunk、无 main-tail 配对。

### 2.4 UB 物理复用

> 📎 复用 [reduce-ub-partition-method.md](reduce-ub-partition-method.md) §三~§四

Phase 2 和 Phase 1 在同一 op 实例、同一物理 UB 上，**不重新 TBuf::Init**。Phase 1 的 TilingData 算出的 UB 字段（`preReduceUbSize` / `tmpBufUbSize` / `postReduceUbSize`）直接作为 Phase 2 的分配上限。

| 类别 | 路数 | dtype | 大小 | 物理复用 |
|------|------|------|------|---------|
| `preInBuf` | 与 Phase 1 相同 | fp32 | `rGroupCnt × a_len_ub × 4B` ≤ `preReduceUbSize` per 路<br>（`a_len_ub = CeilAlign(a_len, 8)`，per-core 独立，dstStride=0 dense） | **Phase 1 preIn 物理槽全量复用**，Phase 2 实际只用其中一路（开 DB 的那路）做 CopyIn，其余路空闲 |
| `tmpBuf` | 1 | fp32 | `aUbFactor × 4B`（reduce dst） | Phase 1 tmpBuf[1] |
| `outBuf` | `N_out` | D_T | `aUbFactor × sizeof(D_T)` | Phase 1 outBuf |
| `cacheBuf` | — | — | — | **空闲，不引用**（见 §2.8） |
| `postInBuf` | `N_post_alive` | D_T | `aUbFactor × sizeof(D_T)` per 路 | Phase 1 postInBuf |

**为什么复用开 DB 的那个槽而不是任意槽**：Phase 1 开 DB 的 preIn 槽在 Phase 1 结束时已写完 workspace，其 DB buffer（2 份物理 buffer × preReduceUbSize）在 Phase 2 阶段全部闲置。该槽本身就是 DB 的——Phase 2 不重新 TBuf::Init，DB 深度不变。

**R 方向 UB 切分**：**rUbFactor 恒等于 rGroupCnt**——R 全载是 Phase 2 的前提（host 端校验见 Tiling.七）。rGroupCnt ≤ usedCoreNum，远小于单个 preIn 槽在 R 方向上可容纳的上限。

> R 不全载的情况（rGroupCnt 极大导致 `rGroupCnt × sizeof(fp32) > preReduceUbSize / aUbFactor` 违反 host 端校验）：host 端降低 `rGroupCnt` 重新跑 Phase 1 tiling 重试，不进入 Phase 2 的 R 多 chunk 路径。

### 2.5 Kernel 伪码

> 📎 新增

> **⚠ 重点**：preInBuf 每行宽度 `a_len_ub = CeilAlign(a_len, 8)` 按**本核实际 `a_len`** 独立计算，`dstStride = 0`（行间紧密排列，无 gap）。

```cpp
void Phase2Process() {
    int64_t blockIdx = GetBlockIdx();
    // ── 1) kernel 侧算切分参数 ──
    const int64_t preInElems = preReduceUbSize_ / sizeof(fp32);
    constexpr int64_t BS_FP32 = 32 / sizeof(fp32);                 // = 8
    int64_t aUbFactor = preInElems / rGroupCnt_;                   // floor
    if (aUbFactor >= BS_FP32)
        aUbFactor = FloorAlign(aUbFactor, BS_FP32);                // ★ burst 尾轴对齐，小值不归零
    aUbFactor = min(aUbFactor, postReduceUbSize_ / sizeof(D_T));   // 上界：outBuf 容量
    aUbFactor = min(aUbFactor, tmpBufUbSize_ / sizeof(fp32));      // 上界：tmpBuf 容量
    aUbFactor = min(aUbFactor, aTotal_);                           // 上界：aTotal
    const int64_t aSplitChunkCnt = CeilDiv(aTotal_, aUbFactor);
    const int64_t aLoopCntTotal  = aSplitChunkCnt;                 // outerAProd = 1

    // 大小核均衡，核数 = usedCoreNum_（参与核总数）
    const int64_t aSmallCoreLoopCnt_p2 = aLoopCntTotal / usedCoreNum_;
    const int64_t aBigCoreCnt_p2       = aLoopCntTotal % usedCoreNum_;
    const int64_t aBigCoreLoopCnt_p2   = aSmallCoreLoopCnt_p2 + (aBigCoreCnt_p2 > 0 ? 1 : 0);
    const int64_t usedCoreNum_p2       = (aSmallCoreLoopCnt_p2 > 0) ? usedCoreNum_ : aBigCoreCnt_p2;
    if (blockIdx >= usedCoreNum_p2) return;

    // blockIdx → [aLoopStart, aLoopEnd)
    int64_t aLoopStart, aLoopEnd;
    if (blockIdx < aBigCoreCnt_p2) {
        aLoopStart = blockIdx * aBigCoreLoopCnt_p2;
        aLoopEnd   = aLoopStart + aBigCoreLoopCnt_p2;
    } else {
        aLoopStart = aBigCoreCnt_p2 * aBigCoreLoopCnt_p2
                   + (blockIdx - aBigCoreCnt_p2) * aSmallCoreLoopCnt_p2;
        aLoopEnd   = aLoopStart + aSmallCoreLoopCnt_p2;
    }

    // ── 2) aLoop 主循环 ──
    for (int64_t aLoopIdx = aLoopStart; aLoopIdx < aLoopEnd; ++aLoopIdx) {
        int64_t aSplitChunkIdx = aLoopIdx;                          // outerAProd = 1
        int64_t a_off          = aSplitChunkIdx * aUbFactor;
        int64_t a_len          = min(aUbFactor, aTotal_ - a_off);
        int64_t a_len_ub       = CeilAlign(a_len, 32 / sizeof(fp32));

        // 2a) CopyIn from workspace[rGroupCnt, aTotal] → preInBuf（复用 Phase 1 DB 槽）
        //     UB 布局: [R_bundle, A_bundle] = [rGroupCnt, a_len_ub]
        DataCopyExtParams ext;
        ext.blockLen   = a_len * sizeof(fp32);
        ext.blockCount = rGroupCnt_;
        ext.srcStride  = aTotal_ * sizeof(fp32) - ext.blockLen;   // gap 语义：R 维 stride - blockLen
        // ★ 不做全局 aUbFactorAlign：每核按各自 a_len 独立算 a_len_ub，行间 dstStride=0 dense 排列
        ext.dstStride  = 0;
        DataCopyPadExtParams<fp32> padParams {
            /*isPad=*/true, /*leftPad=*/0,
            static_cast<uint8_t>((a_len_ub - a_len)),
            Reducer::pad_value
        };
        DataCopyPad(preInBuf, wsGm[a_off], ext, padParams);

        // 2b) Reduce: Pattern::Reduce::RA, srcShape = {rGroupCnt, a_len_ub}
        AscendC::ReduceXxx<float, AscendC::Pattern::Reduce::RA, /*srcInnerPad=*/true>(
            tmpBuf_, preInBuf,
            /*srcShape=*/srcShape);                                    // uint32_t srcShape[2] = {rGroupCnt_, a_len_ub}

        // 2c) post_op（mean: × invRTotal；invRTotal 复用 TilingData 已有字段，不新增）
        //      其他 reducer 此调用编译期消除
        Reducer::post_op(tmpBuf_, a_len);

        // 2d) post_elewise + CopyOut
        if constexpr (has_post_reduce_input) {
            CopyIn_post(a_off, a_len);
        }
        if constexpr (has_post_elewise) {
            PostElewise(outBuf_, tmpBuf_, postInBuf_, a_len);      // 含 fp32 → D_T cast
        } else {
            CastFp32ToDType(outBuf_, tmpBuf_, a_len);
        }
        DataCopyPad(yGm[a_off], outBuf_,
            { /*blockLen=*/a_len * sizeof(D_T), /*blockCount=*/1, /*srcStride=*/0, /*dstStride=*/0 });
    }
}
```

> `CopyIn_post` 从 GM 搬入 postReduceInput（如 SyncBatchNorm 的 count_sum、running_var），shape 也是 `[aLen]`，从 `a_off` 偏移读起。与 normal 模板的 CopyIn_post 完全一致。

### 2.6 被省略的 normal 模块

> 📎 新增（逐项对照 [reduce-kernel-skeleton.md](reduce-kernel-skeleton.md) §三~§七）

| normal 模块 | Phase 2 是否保留 | 原因 |
|---|---|---|
| cache tree / GetCacheID / DoCaching | ❌ | R 全载，单 chunk reduce 直接落地 |
| ClearCacheTree / cacheLevelStride | ❌ | cacheBuf 未分配 |
| ClearChunkExtensionVf | ❌ | 无 partial chunk（R 全载） |
| MergeTmpBufVf | ❌ | 无 main-tail 配对（单 chunk） |
| ClearInnerBurstTailPadVf | ❌ | tail-A 不需要清行 pad |
| aLoopCntTotal / aBigCoreCnt / aSmallCoreLoopCnt | ✅ | kernel 侧按 §2.2 现算，与 normal 完全一致 |
| UnravelALoop | ✅ | outerAProd=1 退化为单维除法（§2.3） |
| ProcessOneRChunk | ❌ | R 全载，CopyIn → Reduce 一次完成 |
| pre_elewise (CastSquare / CastExp / ...) | ❌ | 已在 Phase 1 完成 |
| SetLoopModePara / ResetLoopModePara | ❌ | K=2 不需要 Loop 模式 |

### 2.7 Fast vs Generic 在 Phase 2 的影响归零

> 📎 新增

normal 模板 Generic 专用的 `ClearInnerBurstTailPadVf` 只对 tail-R 生效——而 Phase 2 是 tail-A，行 pad 不进入 reduce 结果，Generic / Fast 分类在 Phase 2 不作区分。所有 reducer 走同一条内核路径。

### 2.8 cacheBuf 空闲

> 📎 新增（对照 [reduce-kernel-skeleton.md](reduce-kernel-skeleton.md) §三 含 cache tree 的完整流程）

Phase 2 的 R 全载（rLoopCntTotal = 1）意味着：

- `needs_bisection = true`（sum / mean）：`cacheCount = 1`，缓存树退化为单层——reduce 结果直接落 tmpBuf[1]，不需要往 cacheBuf 写
- `needs_bisection = false`（max / min / prod / …）：累加器只调 1 次即最终结果——也是 reduce 结果直接落 tmpBuf[1]

→ Phase 2 **不使用 cacheBuf**。Phase 1 分配的 16KB cacheBuf 物理 buffer 仍然存在，**空闲着**，Phase 2 不读不写。实现上直接保留 Phase 1 的 UB layout 不变，Phase 2 不引用该 TBuf 即可。
