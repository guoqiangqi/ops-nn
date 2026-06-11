---
name: group-reduce-todo
description: Group reduce 模板 Phase 2 设计审查问题清单，逐一跟踪解决
type: project
---

# Group Reduce 设计审查 TODO

来源：对 [[reduce-group-phase2-design]] 的第 1 轮审查，对照 [[reduce-normal-pattern-design]]。

---

## A. Phase 2 文档问题

### A.1（严重）aUbFactor 未 FloorAlign → preInBuf 溢出

**状态**：✅ 已解决

**文件**：[[reduce-group-phase2-design]] §2.1、§四

**问题推导**：

1. §2.1 公式链：
   ```
   preInElems    = preReduceUbSize / sizeof(fp32)
   aUbFactor_raw = preInElems / rGroupCnt          # floor
   aUbFactor     = max(aUbFactor_raw, 64)          # clamp 下界
   aUbFactor     = min(aUbFactor, aTotal)          # clamp 上界
   aUbFactorAlign = CeilAlign(aUbFactor, 8)        # burst 尾轴 32B 对齐 (fp32: 32B/4B=8)
   ```

2. `aUbFactor` 自身可能不是 8 的倍数（`preInElems / rGroupCnt` 做整数除法，商不保证被 8 整除）。此时：
   - `aUbFactorAlign = CeilAlign(aUbFactor, 8) > aUbFactor`
   - UB 实际占用（preIn 槽） = `rGroupCnt × aUbFactorAlign` fp32 元素
   - 按字节 = `rGroupCnt × aUbFactorAlign × 4`

3. 约束要求：`rGroupCnt × aUbFactorAlign × 4 ≤ preReduceUbSize`
   = `rGroupCnt × aUbFactorAlign ≤ preInElems`

4. 已知 `rGroupCnt × aUbFactor_raw ≤ preInElems`（floor 除法的性质）。但 `aUbFactorAlign > aUbFactor = aUbFactor_raw`，**不保证** `rGroupCnt × aUbFactorAlign ≤ preInElems`。

**具体反例**（fp32, rGroupCnt=56, preReduceUbSize=256KB=262144B）：

| 量 | 值 | 计算 |
|----|-----|------|
| preInElems | 65536 | 262144 / 4 |
| aUbFactor_raw | 1170 | 65536 / 56 (floor) |
| aUbFactor (clamp 后) | 1170 | max(1170, 64)=1170, min(1170, aTotal)=1170 |
| aUbFactorAlign | **1176** | CeilAlign(1170, 8) |
| 所需 preIn | **65856** | 56 × 1176 |
| 可用 preIn | 65536 | 56 × 1170 = 65520 ≤ 65536 ✓ → 56 × 1176 = 65856 > 65536 **✗** |

溢出了 `65856 − 65536 = 320` 个 fp32 = 1280 字节，写到相邻 UB buffer 上。

**修复方向**：

`aUbFactor_raw` 除完后立即 FloorAlign 到 8（保证后续 CeilAlign 幂等），再走 clamp：

```
aUbFactor_raw  = preInElems / rGroupCnt
aUbFactor_raw  = FloorAlign(aUbFactor_raw, 8)     // ★ 新增
aUbFactor      = clamp(aUbFactor_raw, 64, aTotal)
aUbFactorAlign = aUbFactor                         // FloorAlign 后 == CeilAlign
```

验证：`1170 → FloorAlign 1168 → clamp → 1168 → UB 占用 56×1168=65408 ≤ 65536` ✓
此时 `aSplitChunkCnt` 从 `CeilDiv(aTotal, 1170)` 变成 `CeilDiv(aTotal, 1168)`，几乎无变化。

> FloorAlign 是分两步：先 `aUbFactor_raw = preInElems / rGroupCnt`（向下取整），再 `aUbFactor_raw = (aUbFactor_raw / 8) * 8` 找 ≤ 原值的 8 的倍数。`FloorAlign` 在 [[reduce-normal-pattern-design]] §5.2 Step 2c-1、§5.3 中有同样的用法（R burst-tail FloorAlign）。

---

### A.2（严重）aUbFactor 未受 outBuf / tmpBuf 大小约束

**状态**：✅ 已解决

**文件**：[[reduce-group-phase2-design]] §2.1、§三.1、§四

**问题推导**：

1. Phase 2 不复用 Phase 1 的 aUbFactor。Phase 2 的 `aUbFactor_p2` 由 `preInElems / rGroupCnt` 反推（§2.1），Phase 1 的 `aUbFactor_p1` 由 normal §5.1~§5.4 的 UB 预算三步反推。两者独立。

2. Phase 2 的 UB buffer 全部物理复用 Phase 1（§三.1），大小沿用 Phase 1 的 TilingData 字段：

   | buffer | Phase 1 单路字节数 | 含义 |
   |--------|-------------------|------|
   | outBuf | `postReduceUbSize` | `CeilAlign(aUbFactor_p1 × innerAProd_p1 × sizeof(D_T), 32)` |
   | tmpBuf | `tmpBufUbSize` | `CeilAlign(unit_p1 × sizeof(fp32), 32)` |

3. Phase 2 需要：
   - outBuf ≥ `aUbFactor_p2 × sizeof(D_T)`（per-aLoop 输出的 D_T 段）
   - tmpBuf ≥ `aUbFactor_p2 × sizeof(fp32)`（Reduce dst 的 fp32 段）

4. **为什么 aUbFactor_p2 可以远大于 aUbFactor_p1**：Phase 1 的 aUbFactor_p1 受 UB 总量约束——要多路 preIn（开 DB + 并行槽）+ 2 份 tmpBuf + cacheBuf 16KB + outBuf。Phase 2 只有 1 路 preIn + 1 份 tmpBuf，无 cacheBuf 消耗。`preInElems / rGroupCnt` 可以比 Phase 1 的预算宽松得多。

**具体反例**（D_T=fp16, rGroupCnt=56）：

| 量 | Phase 1 | Phase 2 |
|----|---------|---------|
| aUbFactor | 128 (由 UB 预算反推) | 1168 (由 preInElems/rGroupCnt 反推) |
| outBuf 单路 | `128 × 2B = 256B` | 需要 `1168 × 2B = 2336B` |
| tmpBuf 单份 | unit × 4B（含 rUbFactor×innerRPA 因子，通常 > 10KB）| 需要 `1168 × 4B = 4672B` |

outBuf: `2336 > 256` → **溢出**。
tmpBuf: `4672 < unit×4B` 通常成立（unit 包含 R 方向因子），但设计上没有显式约束。

**修复方向**：

aUbFactor 计算增加两个来自 Phase 1 buffer 大小的上界：

```
aUbFactor ≤ postReduceUbSize / sizeof(D_T)    // outBuf 约束
aUbFactor ≤ tmpBufUbSize / sizeof(fp32)       // tmpBuf 约束
```

伪码中的 clamp 链变成：

```
aUbFactor = preInElems / rGroupCnt
aUbFactor = FloorAlign(aUbFactor, 8)                          // A.1 修复
aUbFactor = min(aUbFactor, postReduceUbSize / sizeof(D_T))    // outBuf 上界
aUbFactor = min(aUbFactor, tmpBufUbSize / sizeof(fp32))       // tmpBuf 上界
aUbFactor = clamp(aUbFactor, 64, aTotal)                      // 64 下界, aTotal 兜底
```

结合 A.1 的 FloorAlign，等价：

```
aUbFactor_max_by_buf = min(preInElems / rGroupCnt,
                           postReduceUbSize / sizeof(D_T),
                           tmpBufUbSize / sizeof(fp32))
aUbFactor_max_by_buf = FloorAlign(aUbFactor_max_by_buf, 8)   // A.1
aUbFactor = clamp(aUbFactor_max_by_buf, 64, aTotal)
```

---

### A.3（中等）coreNum 在 kernel 侧不可得

**状态**：✅ 已解决

**方案**：大小核公式用 TilingData 现有字段 `usedCoreNum`（host 按 §2.2 A×R 2D 网格算出：`usedCoreNum = numBlocks`）。Phase 1 用 `if (blockIdx >= usedCoreNum) return` 早退（与 normal 一致），Phase 2 用 `usedCoreNum` 做大小核。零新增字段。

---

### A.4（中等）a_len_dt 计算但从未使用

**状态**：✅ 已解决

**文件**：[[reduce-group-phase2-design]] §四 伪码

**问题**：
```cpp
int64_t a_len_dt = CeilAlign(a_len, 32 / sizeof(D_T)); // outBuf 行 stride
```
赋值后从未被引用。这是旧版（固定 A 段 + 多 burst CopyOut）的遗留——当时 outBuf stride 需要 a_len_dt。新版 CopyOut 是单 burst（blockCount=1, dstStride=0），不需要了。

**修复方向**：删除该行。

---

### A.5（轻微）CopyIn rightPadding 语义应为 identity 而非 pad_value

**状态**：❌ 非问题 — Phase 2 CopyIn padding 在 A 方向（burst 尾轴），Reduce 沿 R 合并、A 独立，padding lane 的结果被 CopyOut 丢弃。与 normal §11.0 A 方向 garbage 隔离机制一致。补任何值都无影响。

**文件**：[[reduce-group-phase2-design]] §四 伪码

**问题推导**：

1. 伪码中 Phase 2 CopyIn 的 rightPadding 值：
   ```cpp
   DataCopyPadExtParams<fp32> padParams {
       /*isPad=*/true, /*leftPad=*/0,
       static_cast<uint8_t>((a_len_ub - a_len)),
       Reducer::pad_value    // ← 问题
   };
   ```

2. `Reducer::pad_value` 是 normal 模板在 **原始 InputT 域** 定义的（§1.3 表：sum=0, max=dtype::lowest(), prod=1, …）。它用于 DataCopyPad 写 padding 行/列时的填充值。

3. Phase 2 的 preIn 数据是 **fp32，已经过 pre_elewise**（在 Phase 1 完成）。这些 padding lane 会被 ReduceXxx 读到并沿 R 累加，必须等于 `Reducer::identity`（fp32），否则累加结果错误。

4. 对 sum / max / min / prod：`pad_value == identity`（0 == 0, -inf == -inf, …），碰巧没问题。
   对 Generic 算子（如 sum+exp）：`pad_value = 0, identity = 0` → `exp(0) = 1 ≠ identity = 0`。Phase 1 做了 exp，Phase 2 的 padding 区如果写 `pad_value = 0`，Reduce 读到 padding lane = 0 → `Σ(0) = 0`。诶，0 就是 identity。好像也没问题……

   等等，重新分析：Phase 2 的 CopyIn 从 workspace 读 fp32 数据，用 rightPadding 填 `a_len_ub - a_len` 个额外 lane。这些 lane 不是从 GM 来的——它们是 MTE 在 UB 上直接填的。填充值是 `Reducer::pad_value`（fp32 位模式）。

   因为 Phase 2 **不做 pre_elewise**（pre_elewise 已在 Phase 1 完成），填充 lane 直接进入 ReduceXxx。ReduceXxx 是 sum（沿 R 累加），identity = 0。填充 lane = 0 = identity → ✓。

   但如果 reducer 是 max（沿 R 取 max），identity = -inf。填充 lane = 0 ≠ -inf。如果 R 方向全是填充 lane 且有个正数，max(正, 0) = 正，正确。但如果 R 方向全是填充 lane（unlikely），max(0, 0, …) = 0，实际应该是 -inf。但这个场景不会出现——valid R 总是 ≥ 1。

   更实际的场景：max reducer + fp16 输入 + a_len 不是 8 对齐 → rightPadding 填 `dtype::lowest()`(fp16) = -inf → fp32 位模式 = -inf = identity。碰巧一致。

   对 prod reducer：identity = 1, pad_value = 1。填充 lane = 1 = identity → ✓。

5. **实际触发 Bug 的条件**：存在某种 reducer，其 `pad_value`（在 fp32 表示下）≠ `identity`（fp32）。遍历 7 类 reducer：

   | reducer | identity (fp32) | pad_value (fp32) | 是否相等 |
   |---------|----------------|-----------------|---------|
   | sum | 0.0f | 0.0f | ✓ |
   | mean | 0.0f | 0.0f | ✓ |
   | max | -inf | D_T::lowest() → fp32: -inf (fp32/fp16/bf16) | ✓ |
   | min | +inf | D_T::highest() → fp32: +inf | ✓ |
   | prod | 1.0f | 1.0f | ✓ |
   | any | 0.0f | 0.0f | ✓ |
   | all | 1.0f | 1.0f | ✓ |

   **当前 7 类 reducer 全部碰巧相等**。但这依赖于 `D_T::lowest() == -inf` 在 fp32 下可表示——这对 float 类型成立，但对 int8 不成立（max int8 用 -128 ≠ -inf）。

6. **结论**：对第一版支持的 7 类 reducer + fp16/bf16/fp32 输入，当前代码不产生实际错误。但语义上是错的——Phase 2 padding 的正确值应该是 `Reducer::identity`（fp32 位模式），不是 `Reducer::pad_value`。如果未来支持 int8 等无法表示 identity 的 dtype，就会暴露。

**修复方向**：伪码中改为 `static_cast<fp32>(Reducer::identity)`。由于第一版不会实际触发 bug，可以先改伪码并加注释说明，代码实现时再定。

---

### A.6（轻微）Phase 2 post_op 的 invRTotal 来源未明确

**状态**：✅ 已解决

**文件**：[[reduce-group-phase2-design]] §四、§六

**问题**：

mean reducer 的 post_op = `× invRTotal`，`invRTotal = 1.0f / R_total`。normal 模板中该值由 host 预计算，存入 mean 算子的 TilingData 专有字段（如 `float invRTotal`，normal §四 "Reducer 可能要求扩展若干 TilingData 字段"）。

Phase 2 的 `Reducer::post_op(tmpBuf_, a_len)` 需要读取同一个 `invRTotal`——因为 R_total（reduce 的总元素数）在 group 和 normal 中完全相同（两次 Reduce 的累计 R 范围不变）。Phase 2 直接从 TilingData 已有的 mean 专有字段读即可。

但 §六 TilingData 增量只提到 `rGroupCnt`，未说明 mean 的 `invRTotal` 是复用已有字段。§四伪码 `Reducer::post_op(tmpBuf_, a_len)` 也未注释数据来源。

**修复方向**：
- §四：`Reducer::post_op` 调用处加注释 `// 读取 TilingData 已有字段 invRTotal；无 post_op 的 reducer 此调用编译期消除`
- §六：加一行 `// mean 的 invRTotal 复用 Phase 1 已有字段，不新增`

---

## B. Tiling 侧设计

### B.1 何时走 group reduce 模板

**状态**：✅ 已解决 — 方案见 [[reduce-group-phase2-design]] §2.1

---

### B.2 Phase 1 UB 切分是否保持不变

**状态**：✅ 已解决 — 完全不变。Phase 1 复用 normal §5.1~§5.4 UB 切分，仅外层的多核映射（A-only → A×R 2D）和 CopyOut 目标（GM y → workspace fp32）不同。

---

### B.3 Phase 1 / Phase 2 多核切分

**状态**：✅ 已解决 — 方案见 [[reduce-group-phase2-design]] §2.2。A×R 2D 网格分核，usedCoreNum = numBlocks，SetBlockDim(usedCoreNum)。Phase 1 A/R 2D 坐标各核处理 (A_chunk, R_chunk)，Phase 2 所有核参与 A 大小核均衡。

---

### B.4 TilingKey 扩展

**状态**：✅ 已解决 — 方案见 [[reduce-group-phase2-design]] §八

---

### B.5 TilingData 新增字段

**状态**：✅ 已解决

Group 模板 TilingData 唯一新增 `rGroupCnt`（int64_t）。Phase 1 kernel 用 `usedCoreNum/aLoopCntTotal/rLoopCntTotal/rGroupCnt` 四个已有字段自己算 2D 坐标（见 [[reduce-group-phase2-design]] §2.3）。`aPerCore=1` 恒成立，无需传。`rPerCore = CeilDiv(rOuter, rGroupCnt)` 由 kernel 侧 CeilDiv 现算。

---

## C. Workspace

### C.1 workspace 大小

**状态**：✅ 已解决 — 公式见 [[reduce-group-phase2-design]] §2.4。group 触发条件 `aOuter ≤ coreNum/2` 限制 aTotal ≤ 28×1170 ≈ 32K，workspace 最多 ~6MB，不会炸。

### C.2 workspace 布局

**状态**：已确定

`[rGroupCnt, aTotal]` fp32 row-major。Phase 1 核 `core_id` 写第 `core_id` 行（共 aTotal 个 fp32）。Phase 2 每核读全部 rGroupCnt 行。

---

## D. 其他 Tiling 关注点

### D.1 invRTotal 字段复用

**状态**：已明确（见 A.6）

mean 算子的 `invRTotal = 1.0f / R_total` 对 Phase 2 有效（R_total 在 group/ normal 下完全相同——两次 Reduce 合起来消解了全 R）。Phase 2 kernel 从 TilingData 已有字段读，不需要新增。

### D.2 Phase 1 概要

**状态**：✅ 已解决 — 已写入 [[reduce-group-phase2-design]] §2.3。包括复用对照表、CopyOut 改造、SyncAll 说明。

### D.3 Phase 1 CopyOut 的 MTE3 fence

**状态**：✅ 已解决 — Ascend C `SyncAll()` 包含 fence 语义，Phase 1 CopyOut 后直接 SyncAll 即可，无需显式 fence。

### D.4 Normal 文档的触点更新

**状态**：暂缓 — group 设计全部稳定后再统一改

### D.5 aTotal=1 时 group 是否退化为 normal

**状态**：❌ 不加退化 — 结论：aTotal=1 恰恰是 group 最有价值的场景之一（normal 只能 1 核跑，group 让所有核并行消解 rTotal）。RA 下 A=1 的 burst 劣势被 Phase 1 并行收益碾压。

### D.6 euclidean_norm 实现过程发现的 bug / 知识点

**状态**：✅ 全部修复/记录，待回写 design 文档

---

以下是在 euclidean_norm group 模板代码实现及多轮 review 中发现的全部问题，作为 design 文档的补充。

#### D.6.1 知识点：使用 SyncAll 需 SetScheduleMode ✅

已写入 [[reduce-group-phase2-design]] §2.3。代码已加在 `EuclideanNormTilingFunc` 的 `ComputeGroupSplit(ctx)` 之后。

使用了 `SyncAll` 的算子，必须在 host tiling 中调用 `context->SetScheduleMode(1)`，告诉框架需要等 `usedCoreNum` 个核都空闲时才启动该算子，防止多核同步挂死。

> 参考写法：`context->SetScheduleMode(1)`。

---

#### D.6.2 rGroupCnt 公式错误 ✅

已写入 [[reduce-group-phase2-design]] §2.2。

`ComputeGroupSplit` 中 `rGroupCnt = CeilDiv(rOuter, CeilDiv(numBlocks, aOuter))` 实际算的是 **rPerCore**，不是 workspace R 维大小。正确公式：`rGroupCnt = numBlocks / aOuter`（numBlocks 已对齐到 aOuter，整除）。`rPerCore = CeilDiv(rOuter, rGroupCnt)` 在 kernel 侧现算。

影响：2D 网格映射全错，R chunk 覆盖不全。

---

#### D.6.3 恒成立 if 条件 ✅

已写入 [[reduce-group-phase2-design]] §2.2。

`if (aLoopCntTotal < numBlocks)` 在 group 触发条件（`aOuter ≤ coreNum/2 && rOuter ≥ 2`）下**恒成立**，外层 if 多余。保留内层 CeilAlign/FloorAlign 选择即可。

---

#### D.6.4 fp32 postReduceUbSize override 多余 ✅

已写入 [[reduce-group-phase2-design]] §2.6（CopyOut 不走 outQue_，从 cacheBuf 直接 MTE3 搬出）。

Phase1OutputToWorkspace 最终从 cacheBuf(VECCALC) 直接 DataCopyPad 到 workspace，不经过 outQue_(VECOUT)。`postReduceUbSize` 保持 D_T 大小即可，无需为 fp32 override。初期误加了这段后来删除。

---

#### D.6.5 Phase1OutputToWorkspace MTE3 srcStride ✅

已写入 [[reduce-group-phase2-design]] §2.6.2、§2.6.3。

cache 树根在 VECCALC 中，数据布局继承自 Phase 1 CopyIn 阶段的 DType padding（pad 个数按 `bsElem = 32/sizeof(DType)` 计算），但元素已变为 fp32。相邻 block 之间存在 gap = `(lastASizeAlign - lastASize) * sizeof(fp32)` 字节，换算到 32B datablock 单位：`srcStride = gap / 32`，对 fp16 输入可能为 0 或 1，对 fp32 输入恒为 0。

关键公式：
```
lastASizeAlign = CeilAlign(lastASize, 32/sizeof(DType))   // DType 视角的 padded 元素数
srcStride = (lastASizeAlign - lastASize) * sizeof(float) / 32
```

---

#### D.6.6 Phase2 FloorAlign 归零风险 ✅

已写入 [[reduce-group-phase2-design]] §3.1。

`aUbFactorP2 = FloorAlign(preInElems / rGroupCnt_, 8)` 当 `preInElems / rGroupCnt_ < 8` 时结果为 0，后续 `CeilDiv(aTotal_, 0)` 除零崩溃。修复：仅当 `aUbFactorP2 >= 8` 时才 FloorAlign，否则保留原值。

---

#### D.6.7 PipeV→MTE3 fence ✅

已写入 [[reduce-group-phase2-design]] §2.6.4。

Phase1OutputToWorkspace 从 cacheBuf(VECCALC) 直接 DataCopyPad(MTE3) 到 workspace。cache 树由 VF 写入（DoCachingVf/ReduceRPattern），MTE3 读出前需要 `SetFlag/WaitFlag<HardEvent::V_MTE3>` 保证 VF 写对 MTE3 可见。

```cpp
event_t eventIdVToMte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
SetFlag<HardEvent::V_MTE3>(eventIdVToMte3);
WaitFlag<HardEvent::V_MTE3>(eventIdVToMte3);
```

---

#### D.6.8 DoOneAChunkGroup 局部二分树 ✅

已写入 [[reduce-group-phase2-design]] §2.6.1。

Phase 1 每个核只处理 `rPerCore` 个 R chunk（非全局 `rLoopCntTotal_`），需要按 `rPerCore` 局部重算 `bisectionPos`/`bisectionTail`/`cacheCount`，并在 `Phase1OutputToWorkspace` 中用同样的局部参数定位 cache 树根。`GetCacheID(i)` 以局部下标 i 调用，和全局二分树逻辑一致。

---

#### D.6.9 kernel 侧额外成员变量 ❌ 不适用

从 TilingData 已有字段直接赋值，模型可自行处理，不写入 design。

---

#### D.6.10 kernel 侧不可用 Ops::Base::* ❌ 不适用

实现细节，不写入 design。
```

---

#### D.6.11 其他小修复 ❌ 不适用

实现细节，不写入 design。

---

#### D.6.12 group reduce workspace 需额外 +16MB ✅

已写入 `SetWorkspaceSize`：`ws[0] = ... + 16 * 1024 * 1024`。

group reduce 场景下，tiling 侧 `SetWorkspaceSize` 需要在算子自身 workspace 基础上额外增加 **16MB**，供框架内部使用。写法：`ws[0] += 16 * 1024 * 1024`。

---

---

### D.7 reduction/ 知识库接入方案

**状态**：待用户确认

---

#### 背景

用户要求将 group 模板补充到 `/opencann_reduction/.../references/reduction/` 知识库中。

该知识库是 spec-to-design 技能的参考文件集，入口为 `patterns.md`。normal 模板的设计被拆成 15 个专题文件（reduce-*.md），按 aspect 组织（切分策略 / TilingKey / kernel 骨架 / API 映射 / 约束索引等），而非按模板组织。

#### 现有文件结构（16 个文件，含 patterns.md）

| 文件 | 职责 |
|------|------|
| `patterns.md` | 场景判定路由 + 逐节产出规范 + 跨 H4 不变量 + 结构校验 + 文件索引 |
| `reduce-pattern-preprocess.md` | 合轴预处理、值依赖契约、Infershape |
| `reduce-reducer-interface.md` | Reducer 抽象接口、7 种 reducer 参数 |
| `reduce-tilingkey-data.md` | TilingKey / TilingData / Host Tiling 规范 |
| `reduce-split-strategy.md` | UB 切分三步 + 多核切分 + Buffer 布局 + 容量验证 |
| `reduce-ub-partition-method.md` | UB 划分方法论（术语/复用/DB 决策/对齐） |
| `reduce-kernel-skeleton.md` | Kernel 主骨架（外层 loop/缓存树/Fast-Generic/Partial chunk/pad 清零/A 方向 garbage） |
| `reduce-empty-tensor.md` | EMPTY_A / EMPTY_R 空 tensor 模板 |
| `reduce-gm-and-copy.md` | GM 偏移 + CopyIn bundled layout + CopyOut 三条路径 |
| `reduce-api-mapping.md` | API 映射（ReduceXxx/DataCopyPad/Cast/自定义 VF） |
| `reduce-api-verification.md` | API 验证记录、平台差异 |
| `reduce-datacopypad-rules.md` | DataCopyPad 参数范围/padding 行为/陷阱 |
| `reduce-cast-rules.md` | CastTrait 详解、扩位/缩位 trait |
| `reduce-vf-rules.md` | VF 编程速查 |
| `reduce-constraints.md` | 约束索引与风险视图（仅链接+跨文件方法论，不重复正文） |
| `todo1.md` | 二级文件重复性检视与 DRY 治理 |

#### 分析：哪些文件需要改动

**原则**：aspect 文件不改，模板路由文件改。

**逐个分析**：

| 文件 | 判定 | 理由 |
|------|------|------|
| `reduce-group-template.md` | **新增** | group 全部设计集中在一个文件，与 normal 模板的 aspect 拆分策略一致（先有一份完整设计稿 `reduce-group-phase2-design.md`，再蒸馏进来） |
| `patterns.md` | **修改** | 场景判定表加 Group 行；逐节产出规范加 group 专用 H4；文件索引加链接。这是路由入口，必须感知 group |
| `reduce-tilingkey-data.md` | **修改** | §一 TilingKey 新增 `templateType` bool + `ASCENDC_TPL_SEL` 加 group 组合；§二 TilingData struct 末尾追加 `rGroupCnt`。这是 TilingKey/TilingData 的唯一真值源 |
| `reduce-constraints.md` | **修改** | 追加 group 约束行（workspace / SyncAll / rGroupCnt / A×R 2D 分核 / aPerCore=1）。这是约束索引，必须覆盖新模板 |
| `reduce-split-strategy.md` | **不改** | §二「多核切分」目前只写 normal 的 A-only 分核。group 的 A×R 2D 分核在 reduce-group-template.md 中独立描述，不混入 normal 切分文件 |
| `reduce-kernel-skeleton.md` | **不改** | Phase 1 直接复用 normal 骨架（§2.3 对照表），Phase 2 是独立 mini-kernel，在 group 文件中描述 |
| `reduce-gm-and-copy.md` | **不改** | Phase 1 CopyOut 是 workspace 写（fp32、单 burst），Phase 2 CopyIn 是 workspace 读（RA pattern、K=2），都是现有 DataCopyPad 模式的实例化，不新增搬运模式 |
| `reduce-reducer-interface.md` | **不改** | Reducer 接口对 group 透明——Phase 1 和 Phase 2 用同一个 reducer |
| `reduce-cast-rules.md` | **不改** | Cast 规则不变 |
| `reduce-vf-rules.md` | **不改** | VF 规则不变 |
| `reduce-ub-partition-method.md` | **不改** | UB 划分方法论不变 |
| `reduce-datacopypad-rules.md` | **不改** | DataCopyPad 规则不变 |
| `reduce-api-verification.md` | **不改** | API 不变 |
| `reduce-api-mapping.md` | **不改** | API 映射不变 |
| `reduce-pattern-preprocess.md` | **不改** | 合轴预处理不变（Phase 1 用 normal 合轴结果） |
| `reduce-empty-tensor.md` | **不改** | group 与 empty 互斥 |

#### 改动内容细节

**（一）新增 `reduce-group-template.md`**

从 `reduce-group-phase2-design.md` 蒸馏，按 aspect 组织：

| 节 | 内容 | 来源 |
|----|------|------|
| §一 数据流总览 | Normal vs Group P1 vs Group P2 三条流水线 | Phase2-design §1.0 |
| §二 触发条件 | `aOuter ≤ coreNum/2 && rOuter ≥ 2`，aOuter=aLoopCntTotal, rOuter=rLoopCntTotal | Phase2-design §2.1 |
| §三 A×R 2D 分核 | totalOuter → perCoreNum → numBlocks → CeilAlign/FloorAlign 到 aOuter → usedCoreNum=numBlocks → rGroupCnt | Phase2-design §2.2 |
| §四 Phase 1 概要 | 复用 normal 对照表（9 行：UB 切分/缓存树/pre_elewise/ProcessOneRChunk/多核映射/CopyOut/post_op/post_elewise/SyncAll）+ 2D 坐标计算伪码 | Phase2-design §2.3/§2.4 |
| §五 Phase 2 aUbFactor | preInElems/rGroupCnt → FloorAlign 到 8 → min(outBuf/tmpBuf/aTotal 三个上界) → CeilAlign | Phase2-design §3.1 |
| §六 Phase 2 大小核 + kernel | aLoopCntTotal → 大小核均衡(usedCoreNum) → blockIdx→aLoop → CopyIn/Reduce/post_op/post_elewise/CopyOut 伪码 | Phase2-design §3.2/§3.3/§五 |
| §七 UB 复用 | 五分类复用表 + 复用开 DB 槽的理由 | Phase2-design §四 |
| §八 TilingKey/TilingData | templateType bool + TPL_SEL；TilingData 唯一新增 rGroupCnt | Phase2-design §七/§八 |
| §九 workspace/SyncAll/binary | workspaceBytes = rGroupCnt × aTotal × 4B；SyncAll 含 fence；binary 多 6 份 | Phase2-design §2.5/§十 |

**（二）修改 `patterns.md`**

1. 场景判定表加一行：

```
| `aOuter ≤ coreNum/2 && rOuter ≥ 2` | Group | 0, templateType=1, isTailR 照常 | 先 normal tiling → 2D 分核 → Phase 1(复用 normal 骨架写 workspace) → SyncAll → Phase 2(RA mini-kernel) |
```

2. 逐节产出规范表加 group 专用行（§3.3 下新增 H4：`#### 3.3.10` group 触发判定与 2D 分核、`#### 3.3.11` workspace；§3.4 下新增 `#### 3.4.15` Phase 2 kernel 等），每行指向 `reduce-group-template.md` 对应节。

3. 文件索引加一行 `reduce-group-template.md | Group 模板全部设计`。

**（三）修改 `reduce-tilingkey-data.md`**

- §一 TilingKey：`ASCENDC_TPL_ARGS_DECL` 加 `ASCENDC_TPL_BOOL_DECL(templateType, 0, 1)`；`ASCENDC_TPL_SEL` 加第三组（templateType=1, isEmptyTensor=0, isTailR=0,1）；binary 实例从 9→15。
- §二 TilingData：struct 末尾加 `int64_t rGroupCnt; // group 模板：workspace R 维大小（normal/empty 不读）`。

**（四）修改 `reduce-constraints.md`**

在現有各节追加 group 约束行，例如：
- §二 多核约束：加 `group 2D 分核 | usedCoreNum = numBlocks (A×R 乘积分核)，aPerCore=1 恒成立`
- §八 Workspace：加 `group workspace | rGroupCnt × aTotal × 4B，上限 ~6MB`
- §九 平台：加 `group SyncAll | AscendC SyncAll() 包含 fence 语义，Phase 1 CopyOut 后直接调用`

---

#### 执行顺序

1. 创建 `reduce-group-template.md`（从 Phase2-design 蒸馏）
2. 修改 `patterns.md`（场景判定 + 产出规范 + 索引）
3. 修改 `reduce-tilingkey-data.md`（TilingKey + TilingData）
4. 修改 `reduce-constraints.md`（约束索引追加）

以上 4 步，每步完成后给你确认，再进入下一步。

---

## E. 第 2 轮审查追加（reduce-group-phase2-design.md 全文审查）

### E.1（BUG）§4.2 交叉引用错误 → ✅
### E.2（BUG）§七 交叉引用错误 → ✅
### E.3（BUG）§五 子节编号错误 → ✅
### E.4（轻微）§2.3 "MTE3 fence + SyncAll" → "MTE3 + SyncAll" → ✅
### E.5（轻微）标题改为 "Group Reduce 模板设计" → ✅
### E.6（轻微）§1.0 引用改为本文 → ✅
