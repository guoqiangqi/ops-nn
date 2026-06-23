# GlobalLpPool 算子审查发现与修复方案

> 审查范围：`/workspace/reduce0613/lppool0615` 全部设计文档与代码
> 知识库依据：`/workspace/reduce0613/knowledge0613` + `/workspace/skills-dev`
> 审查日期：2026-06-23

---

## 目录

- [P0: PreElewiseVf 通用路径 PipeBarrier 在 `__VEC_SCOPE__` 内使用](#p0)
- [P1: VL 安全填充未实现](#p1)
- [P3: cacheBuf 容量校验遗漏 ReduceSum 临时层](#p3)
- [P2: DESIGN.md §12.5 分支覆盖表 p=3.0 描述过时](#p2)
- [P5: isFastPath_ 死代码](#p5)
- [P6: p=3.0 空分支冗余](#p6)
- [P7: global_lp_pool.json 与 global_lp_pool_binary.json 内容完全相同](#p7)
- [P8: DESIGN.md §十 CMakeLists.txt OPTYPE 不一致](#p8)
- [已验证无问题项](#verified)

---

<a id="p0"></a>
## P0 [严重]: PreElewiseVf 通用路径 PipeBarrier 在 `__VEC_SCOPE__` 内使用

### 问题

`global_lp_pool_kernel.h:356-394`，通用路径（p≠1.0 且 p≠2.0）将 Abs→Ln→Muls→Exp 四个 for-loop 放在**同一个 `__VEC_SCOPE__`** 内，中间插了 3 处 `PipeBarrier<PIPE_V>()`。

```cpp
// kernel.h:356-394 当前代码
if (pVal != 1.0f && pVal != 2.0f) {
    __VEC_SCOPE__ {
        // Abs loop ...
        PipeBarrier<PIPE_V>();   // ← 第367行，违规
        // Ln loop ...
        PipeBarrier<PIPE_V>();   // ← 第376行，违规
        // Muls loop ...
        PipeBarrier<PIPE_V>();   // ← 第385行，违规
        // Exp loop ...
    }
}
```

### 为什么是问题

**`PipeBarrier<PIPE_V>()` 是 UB pipeline 层的粗粒度 fence，不是 VF 内部的 RAW 依赖解决方案。**

| 知识库来源 | 关键规则 |
|-----------|----------|
| `ascendc-regbase-vf-programming.md` §LocalMemBar (L167-205) | 明确给出 `Reg::LocalMemBar<VEC_STORE, VEC_LOAD>()` 作为 VF 内部 RAW 依赖的正确解决方案。"与 membase 的 `PipeBarrier<PIPE_V>()` 不同，它仅作用于 Vector 单元内部，不涉及 MTE 流水线" |
| 同文档 L177 | 判定条件："只有**跨迭代 RAW 依赖**（迭代 N 的 Store 目标地址 = 迭代 N+1 的 Load 源地址）才需要 barrier" |
| 同文档 L184 | "连续迭代读写**同一地址**（如 in-place reduce）→ **需要**" |
| `reduce-design-pitfalls.md` #3 (L31-35) | VF 内禁止运行时 if/else、循环变量必须 uint16_t 等约束 |
| DESIGN.md §8.2 L484 | 设计文档自身已标注："PipeBarrier<PIPE_V>() 禁止在 `__VEC_SCOPE__` 内使用" |
| DESIGN.md 约束索引 #22 (L723) | "PipeBarrier<PIPE_V> 禁止在 `__VEC_SCOPE__` 内使用，改用 Reg::LocalMemBar" |
| skills-dev `regbase_sync_patterns.md` §3 | "do not add `PipeBarrier` just because a VF loop has multiple instructions" |
| skills-dev `regbase_api_sync.md` §3 | "VF Lane Control Is Not Event Sync" |
| skills-dev `pipeline_and_buffer.md` | "Use a barrier only when you need a coarse fence in the **compatibility path**" |

### RAW 依赖分析

```
Abs loop:  StoreAlign(pwrAddr + i*VL) → 写 pwrAddr[i*VL .. (i+1)*VL)
Ln  loop:  LoadAlign(pwrAddr + i*VL)  → 读 pwrAddr[i*VL .. (i+1)*VL)  ← 依赖 Abs
Muls loop: LoadAlign(pwrAddr + i*VL)  → 读 pwrAddr[i*VL .. (i+1)*VL)  ← 依赖 Ln
Exp loop:  LoadAlign(pwrAddr + i*VL)  → 读 pwrAddr[i*VL .. (i+1)*VL)  ← 依赖 Muls
```

- **loop 内部**：`off = i * VL`，不同迭代读写不同地址 → 不需要 barrier
- **跨 loop**：Ln loop iteration 0 读 `pwrAddr + 0`，即 Abs loop iteration 0 写入的地址 → 跨 loop 存在 RAW 依赖，barrier 是必须的

### 修复方案

**将 3 处 `PipeBarrier<PIPE_V>()` 替换为 `Reg::LocalMemBar<VEC_STORE, VEC_LOAD>()`**，保持单个 `__VEC_SCOPE__` 不拆分。

#### 代码修改：`op_kernel/arch35/global_lp_pool_kernel.h`

将第 367、376、385 行的 `PipeBarrier<PIPE_V>();` 替换为：

```cpp
AscendC::Reg::LocalMemBar<AscendC::Reg::MemType::VEC_STORE,
                          AscendC::Reg::MemType::VEC_LOAD>();
```

修改后完整片段：

```cpp
if (pVal != 1.0f && pVal != 2.0f) {
    __VEC_SCOPE__ {
        Reg::RegTensor<float> vx;
        Reg::MaskReg mask;
        uint32_t remain = pwrRemaining;
        // Abs
        for (uint16_t i = 0; i < pwrLoopNum; i++) {
            mask = Reg::UpdateMask<float>(remain);
            Reg::LoadAlign<float>(vx, pwrAddr + static_cast<int32_t>(i) * VF_VL_F32);
            Reg::Abs(vx, vx, mask);
            Reg::StoreAlign<float>(pwrAddr + static_cast<int32_t>(i) * VF_VL_F32, vx, mask);
        }
        AscendC::Reg::LocalMemBar<AscendC::Reg::MemType::VEC_STORE,
                                  AscendC::Reg::MemType::VEC_LOAD>();
        // Ln
        remain = pwrRemaining;
        for (uint16_t i = 0; i < pwrLoopNum; i++) {
            mask = Reg::UpdateMask<float>(remain);
            Reg::LoadAlign<float>(vx, pwrAddr + static_cast<int32_t>(i) * VF_VL_F32);
            Reg::Ln(vx, vx, mask);
            Reg::StoreAlign<float>(pwrAddr + static_cast<int32_t>(i) * VF_VL_F32, vx, mask);
        }
        AscendC::Reg::LocalMemBar<AscendC::Reg::MemType::VEC_STORE,
                                  AscendC::Reg::MemType::VEC_LOAD>();
        // Muls
        remain = pwrRemaining;
        for (uint16_t i = 0; i < pwrLoopNum; i++) {
            mask = Reg::UpdateMask<float>(remain);
            Reg::LoadAlign<float>(vx, pwrAddr + static_cast<int32_t>(i) * VF_VL_F32);
            Reg::Muls(vx, vx, static_cast<float>(pVal), mask);
            Reg::StoreAlign<float>(pwrAddr + static_cast<int32_t>(i) * VF_VL_F32, vx, mask);
        }
        AscendC::Reg::LocalMemBar<AscendC::Reg::MemType::VEC_STORE,
                                  AscendC::Reg::MemType::VEC_LOAD>();
        // Exp
        remain = pwrRemaining;
        for (uint16_t i = 0; i < pwrLoopNum; i++) {
            mask = Reg::UpdateMask<float>(remain);
            Reg::LoadAlign<float>(vx, pwrAddr + static_cast<int32_t>(i) * VF_VL_F32);
            Reg::Exp(vx, vx, mask);
            Reg::StoreAlign<float>(pwrAddr + static_cast<int32_t>(i) * VF_VL_F32, vx, mask);
        }
    }
}
```

#### 设计文档修改：`DESIGN.md`

§8.2 PreElewise 伪码（约 L476-489），将：

```
//   __VEC_SCOPE__ {
//       Abs loop → LocalMemBar<VEC_STORE, VEC_LOAD>
//       Ln loop  → LocalMemBar<VEC_STORE, VEC_LOAD>
//       Muls loop → LocalMemBar<VEC_STORE, VEC_LOAD>
//       Exp loop
//   }
```

这部分已经正确写了 `LocalMemBar`，但紧接着第 486 行有：

```
PipeBarrier<PIPE_V>();  // ⚠ 仅应在 VF scope 外使用
```

这行应删除，因为它与上方伪码矛盾，且位于通用路径描述之后容易误导。

约束索引 #22（L723）已正确写"改用 Reg::LocalMemBar"，无需修改。

---

<a id="p1"></a>
## P1 [严重]: VL 安全填充未实现

### 问题

DESIGN.md §6.5-ter（L328-346）明确要求为 buffer 追加 VL 安全填充，但代码未实现。

### 为什么是问题

`Reg::LoadAlign<float>` 无条件加载完整 VL = 256B（64 fp32 lanes），`DIST_UNPACK_B16` 加载 128B。不读取 mask，始终加载完整 VL。当 `unit = aUbFactorAlign × rUbFactorAlign < 64` 时，最后一条 LOAD 指令超出 buffer 边界 → **VEC_ERROR**。

| 知识库来源 | 关键规则 |
|-----------|----------|
| `ascendc-regbase-vf-programming.md` L15 | `RegTensor<float>` VL=256B = 64 fp32 元素 |
| 同文档 L24-25 | `LoadAlign` 无条件加载完整 VL，srcAddr 必须 32B 对齐 |
| 同文档 L28 | `DIST_UNPACK_B16` 加载 VL/2 = 128B |
| `reduce-ub-partition-rules.md` §零 L44 | "总量不超：所有 buf 占用之和 ≤ ubSize" |
| skills-dev `common_traps.md` §7 | "Ignoring hardware and shape constraints — buffer limits were assumed instead of checked" |

### 影响范围

小 shape 场景（如 N=1, C=1, H=1, W=1 → unit=1）会触发。大 shape 的 unit >> 64，填充可忽略。

### 修复方案

#### 代码修改：`op_host/arch35/global_lp_pool_tiling_arch35.cpp`

**位置 1**：`CalcBufferSizes` 函数（L319-333），在 CeilAlign 之后追加填充：

```cpp
void CalcBufferSizes(TilingCtx& tc) {
    tc.unit = tc.aUbFactorAlign * tc.rUbFactorAlign;
    tc.aTotal = tc.aUbFactorAlign;

    tc.preReduceUbSize = CeilAlign(tc.unit * tc.dtypeSize, static_cast<int64_t>(tc.blockSize));
    tc.postReduceUbSize = CeilAlign(tc.aTotal * tc.dtypeSize, static_cast<int64_t>(tc.blockSize));
    tc.tmpBufUbSize = CeilAlign(tc.unit * static_cast<int64_t>(sizeof(float)),
                                static_cast<int64_t>(tc.blockSize));

    // VL safety padding: prevent LoadAlign over-read when unit < 64 (DESIGN §6.5-ter)
    static constexpr int64_t VL_BYTES_B16 = 128;  // DIST_UNPACK_B16 access width
    static constexpr int64_t VL_BYTES_F32 = 256;  // LoadAlign<float> access width
    tc.preReduceUbSize += VL_BYTES_B16;
    tc.tmpBufUbSize    += VL_BYTES_F32;

    static constexpr int64_t BLOCK_F32 = 32 / static_cast<int64_t>(sizeof(float));
    tc.cacheLevelStride = CeilAlign(tc.aTotal, BLOCK_F32);
}
```

**位置 2**：`CheckCacheBufConstraint` 缩减 aUbFactor 后重算 buffer sizes 的分支（L296-303），同样追加填充：

```cpp
// 在 L301 之后追加：
static constexpr int64_t VL_BYTES_B16 = 128;
static constexpr int64_t VL_BYTES_F32 = 256;
tc.preReduceUbSize += VL_BYTES_B16;
tc.tmpBufUbSize    += VL_BYTES_F32;
```

#### 设计文档修改：`DESIGN.md`

§6.5-ter（L328-346）已正确描述了问题和修复方案，无需修改。但应在 §6.6 TilingData 填充（L348-364）中明确标注填充已包含在 buffer size 中：

```cpp
preReduceUbSize  = CeilAlign(unit × sizeof(D_T), blockSize) + VL_BYTES_B16;  // +128B VL guard
tmpBufUbSize     = CeilAlign(unit × sizeof(float), blockSize) + VL_BYTES_F32; // +256B VL guard
```

当前 §6.6 已写了 `+ VL_BYTES_B16` 和 `+ VL_BYTES_F32`，与修复后的代码一致，无需修改。

---

<a id="p3"></a>
## P3 [中等]: cacheBuf 容量校验遗漏 ReduceSum 临时层

### 问题

`ReduceSumOnTmp0`（kernel.h:532-573）将 ReduceSum 的输出写到 `cacheBuf[treeDepth_ * cacheLevelStride_]`，即 cacheBuf 的第 `cacheCount` 层（0-indexed）。但 `CheckCacheBufConstraint` 只校验了 `cacheCount` 层，未为这个临时层预留空间。

### 为什么是问题

| 知识库来源 | 关键规则 |
|-----------|----------|
| `reduce-bisection-algorithm.md` §2.2 L53 | `cacheCount = CalLog2(bisectionPos) + 1` |
| 同文档 §3.2 L162-167 | `UpdateCache` 写入 `cache[cacheID]`，cacheID ∈ `[0, cacheCount-1]` |
| `reduce-ub-partition-rules.md` §3.4 L137-141 | 硬约束：`cacheCount × aUbFactorAlign × sizeof(float) ≤ cacheBufUbSize` |
| `reduce-normal-pattern-design.md` §5.0.2 L367-374 | 同上硬约束，并注释"精确占用：`levelStride × sizeof(float)`...需要精确预算时改用 levelStride" |
| `reduce-design-pitfalls.md` #12 L130-144 | "扩 A 时 atmp_new 漏掉 cacheBuf 单层上限钳制" — 同一类问题 |
| skills-dev `arithmetic_and_reduce.md` | "Reusing the same buffer for dst and tmpBuffer when the API requires separation" |

### 具体分析

```
cacheBuf 实际使用层：
  [0, cacheCount-1]  → 缓存树（DoCachingVf 写入）
  [cacheCount]       → ReduceSum 临时输出（ReduceSumOnTmp0 写入）

当前校验：cacheCount × perLayerBytes ≤ 16384
实际需要：(cacheCount + 1) × perLayerBytes ≤ 16384
```

且当前 `perLayerBytes` 使用 `aUbFactorAlign × sizeof(float)`，但实际每层占用是 `cacheLevelStride × sizeof(float)`（`cacheLevelStride = CeilAlign(aUbFactorAlign, 8)`）。在 `aUbFactorAlign` 不是 8 的倍数时（如 aUbFactorAlign=1），`cacheLevelStride=8`，实际占用是校验值的 8 倍。

### 修复方案

#### 代码修改：`op_host/arch35/global_lp_pool_tiling_arch35.cpp`

`CheckCacheBufConstraint` 函数（L256-316），修改校验公式：

```cpp
ge::graphStatus CheckCacheBufConstraint(TilingCtx& tc) {
    if (tc.rLoopCntTotal <= 1) {
        return ge::GRAPH_SUCCESS;
    }

    // ... hpFindNearestPower2, hpCalLog2 lambdas unchanged ...

    int64_t bisectionPos = hpFindNearestPower2(tc.rLoopCntTotal);
    int64_t cacheCount   = hpCalLog2(bisectionPos) + 1;
    int64_t totalLayers  = cacheCount + 1;  // +1 for ReduceSum temporary dst layer
    int64_t perLayerBytes = tc.cacheLevelStride * static_cast<int64_t>(sizeof(float));
    int64_t cacheBudget   = CACHE_BUF_UB_SIZE;

    if (totalLayers * perLayerBytes > cacheBudget) {
        int64_t bsF32 = 32 / static_cast<int64_t>(sizeof(float));
        int64_t maxAElems = cacheBudget / (totalLayers * static_cast<int64_t>(sizeof(float)));
        maxAElems = FloorAlign(maxAElems, bsF32);
        if (maxAElems <= 0) {
            return ge::GRAPH_FAILED;
        }
        tc.aUbFactor = std::min(maxAElems, tc.A);
        tc.aUbFactorAlign = tc.aUbFactor;
        tc.unit = tc.aUbFactorAlign * tc.rUbFactorAlign;
        tc.aTotal = tc.aUbFactorAlign;
        tc.preReduceUbSize = CeilAlign(tc.unit * tc.dtypeSize, static_cast<int64_t>(tc.blockSize));
        tc.postReduceUbSize = CeilAlign(tc.aTotal * tc.dtypeSize, static_cast<int64_t>(tc.blockSize));
        tc.tmpBufUbSize = CeilAlign(tc.unit * static_cast<int64_t>(sizeof(float)),
                                    static_cast<int64_t>(tc.blockSize));

        // VL safety padding (same as CalcBufferSizes)
        static constexpr int64_t VL_BYTES_B16 = 128;
        static constexpr int64_t VL_BYTES_F32 = 256;
        tc.preReduceUbSize += VL_BYTES_B16;
        tc.tmpBufUbSize    += VL_BYTES_F32;

        static constexpr int64_t BLOCK_F32 = 32 / static_cast<int64_t>(sizeof(float));
        tc.cacheLevelStride = CeilAlign(tc.aTotal, BLOCK_F32);
        tc.aSplitChunkCnt = CeilDiv(tc.A, tc.aUbFactor);
        // ... multi-core split unchanged ...
    }
    return ge::GRAPH_SUCCESS;
}
```

关键变更：
1. `cacheCount` → `totalLayers = cacheCount + 1`
2. `aUbFactorAlign` → `cacheLevelStride`（精确占用）
3. 缩减分支追加 VL 安全填充（与 P1 一致）

#### 设计文档修改：`DESIGN.md`

§6.5-bis（L299-326），将硬约束公式更新为：

```
(cacheCount + 1) × cacheLevelStride × sizeof(float) ≤ cacheBufUbSize
```

并添加说明："+1 层为 ReduceSum 临时输出目标（`ReduceSumOnTmp0` 写入 `cacheBuf[treeDepth × cacheLevelStride]`）"。

---

<a id="p2"></a>
## P2 [低]: DESIGN.md §12.5 分支覆盖表 p=3.0 描述过时

### 问题

§12.5 表格（L689）：

```
| p == 3.0 | `Abs → Mul` × 2 (标准 API) | Fast path: `|x|³`, Abs 必须 (奇次幂) |
```

但 §1.4 表格（L45）已更新：

```
| p == 3.0 | `exp(p * ln(|x|))`（通用路径） | Abs→Ln→Muls→Exp，与通用路径统一。专用路径已弃用 |
```

kernel.h:347-352 的 p=3.0 分支体为空，fall through 到通用路径。

### 知识库依据

`reduce-design-pitfalls.md` #14（L268-279）：

> "发现 kernel 与 design 不一致时，第一问 = '是设计漏写还是落地照抄了过时设计'"

此处属于"§12.5 是过时设计，kernel 已跟进新方案"。

### 修复方案

#### 设计文档修改：`DESIGN.md`

将 §12.5 表格（L689）中 p=3.0 行从：

```
| p == 3.0 | `Abs → Mul` × 2 (标准 API) | Fast path: `|x|³`, Abs 必须 (奇次幂) |
```

改为：

```
| p == 3.0 | `exp(p * ln(|x|))` 通用路径 | 专用 Abs→Mul×2 路径已弃用（跨 slot VF copy 不可靠，见 §1.4） |
```

---

<a id="p5"></a>
## P5 [低]: `isFastPath_` 死代码

### 问题

`isFastPath_` 在 kernel.h:79 赋值、:783 声明，但从未被读取。

### 知识库依据

`reduce-design-pitfalls.md` #12（L253-260）：

> "VF / 函数形参被实现完全不读...必须当成接口设计与实现脱节的红色警报"

### 修复方案

#### 代码修改：`op_kernel/arch35/global_lp_pool_kernel.h`

1. 删除 L79 的赋值：`isFastPath_ = tilingData->is_fast_path;`
2. 删除 L783 的声明：`int64_t isFastPath_ = 0;`

#### 设计文档修改

无需修改。`is_fast_path` 字段在 TilingData 中保留（未来可能需要），仅删除 kernel 侧未使用的成员变量。

---

<a id="p6"></a>
## P6 [低]: p=3.0 空分支冗余

### 问题

kernel.h:347-352 的 p=3.0 分支体为空（只有注释），fall through 到通用路径。

```cpp
} else if (pVal == 3.0f) {
    // |x|³ fast path: Delegated to general exp(p*ln(|x|)) below.
    // The dedicated Abs→copy→Mul→Mul chain proved unreliable...
}
```

### 知识库依据

`reduce-design-pitfalls.md` #14 元方法论：kernel 与 design 一致性。空分支虽不影响正确性，但增加代码阅读负担。

### 修复方案

#### 代码修改：`op_kernel/arch35/global_lp_pool_kernel.h`

删除 L347-352 的 `else if (pVal == 3.0f)` 分支。修改后：

```cpp
if (pVal == 1.0f) {
    // |x|^1 = |x|
    __VEC_SCOPE__ { ... }
} else if (pVal == 2.0f) {
    // x² : square directly
    __VEC_SCOPE__ { ... }
}

if (pVal != 1.0f && pVal != 2.0f) {
    // General p: |x|^p = exp(p * ln(|x|))
    __VEC_SCOPE__ { ... }
}
```

p=3.0 自然落入 `pVal != 1.0f && pVal != 2.0f` 的通用路径。

#### 设计文档修改

无需修改。§1.4 已正确描述 p=3.0 走通用路径。

---

<a id="p7"></a>
## P7 [低]: global_lp_pool.json 与 global_lp_pool_binary.json 内容完全相同

### 问题

`op_host/config/ascend950/global_lp_pool.json` 和 `global_lp_pool_binary.json` 内容完全相同。

### 修复方案

确认两个文件的用途是否确实相同。如果 `binary.json` 应指定预编译的 `.o` 文件名（如 `GlobalLpPool_fp32_hp.o`），则需要更新。如果两者确实应该相同（某些编译流程要求），则无需修改，但建议添加注释说明原因。

---

<a id="p8"></a>
## P8 [低]: DESIGN.md §十 CMakeLists.txt OPTYPE 不一致

### 问题

DESIGN.md §十（L619）写 `OPTYPE global_lppool_fj0613`，实际 CMakeLists.txt（L6）用 `OPTYPE global_lp_pool`。

### 修复方案

#### 设计文档修改：`DESIGN.md`

将 §十（L619）的 `OPTYPE global_lppool_fj0613` 更新为 `OPTYPE global_lp_pool`，与实际 CMakeLists.txt 一致。

---

<a id="verified"></a>
## 已验证无问题项

以下项目经知识库交叉验证，确认设计文档与代码一致、实现正确：

| 项目 | 验证依据 |
|------|----------|
| TilingKey 编码 | normal=(0,1)→key=2, empty=(1,0)→key=1，与 tiling_key.h SEL 声明一致 |
| ReduceSum Pattern | AR + shape {A,R}，匹配 CopyInChunk 的 UB 排布 `[A_bundle, R_bundle]` |
| PostElewiseVf 数据流 | cache root → Reg → outQue_ 直写，遵循 euclidean_norm 模式（`reduce-design-pitfalls.md` 无相关陷阱） |
| ZeroRowTailVf | 正确处理 32B 对齐/非对齐两种情况，`windowOff = FloorAlign(tailStart, BS_F32)` 符合 `reduce-design-pitfalls.md` #14 |
| EMPTY_A/EMPTY_R | tiling 和 kernel 处理逻辑完整，符合 `reduce-normal-pattern-design.md` §十二 |
| Infershape | unknown rank + 4D/5D 校验正确 |
| 多核切分 | 大小核分配逻辑正确，`usedCoreNum` 早退条件符合 `reduce-design-pitfalls.md` #16 |
| CopyIn dstStride | 使用 `paddedRowBytes`（= `rUbFactorAlign × sizeof(D_T)`）和 `CeilAlign(blockLen, 32)` 分别计算，符合 `reduce-design-pitfalls.md` #17 |
| CopyOut | 单 burst `blockLen = aLen × sizeof(D_T), blockCount = 1`，符合 tail-R 路径 1 |
| CastTrait 扩位/缩位 | b16→f32 用 `CAST_NONE`，f32→b16 用 `CAST_RINT` + `NO_SAT`，符合 `Cast_regbase_detail.md` §3 |
| DIST_UNPACK_B16 / DIST_PACK_B32 | 加载/存储配对正确，符合 `Cast_regbase_detail.md` §4 |
| UpdateMask 自动递减 | 未手动递减 remaining，符合 `ascendc-regbase-vf-programming.md` §UpdateMask |
| VF 约束遵守 | for 循环 uint16_t、无运行时 if/else（PostElewiseVf 分支在 VEC_SCOPE 外）、无类成员访问 |
| tmpBuf 2 份分配 | `InitBuffer(tmpBuf_, bufSizeTmp_ * 2)` 符合 `reduce-bisection-algorithm.md` §2.4 |
| cacheBuf 16KB 固定 | 符合 `reduce-ub-partition-rules.md` §3.4 |
| cacheLevelStride 32B 对齐 | `CeilAlign(aTotal, 8)` 符合 `reduce-normal-pattern-design.md` §7.3.3 |
| rUbFactorAlign 双字段 | valid/padded 分字段存储，符合 `reduce-design-pitfalls.md` #10 |

---

## 修复优先级总表

| 优先级 | 编号 | 问题 | 影响 | 修改文件 | 复杂度 |
|--------|------|------|------|----------|--------|
| **P0** | PipeBarrier 在 VF scope 内 | 编译崩溃或静默错误 | kernel.h, DESIGN.md | 低（3 处替换） |
| **P1** | VL 安全填充缺失 | 小 shape VEC_ERROR | tiling_arch35.cpp | 低（加 2 行常量） |
| **P3** | cacheBuf 越界风险 | 大 R 多 chunk 场景 cache 越界 | tiling_arch35.cpp, DESIGN.md | 低（改校验公式） |
| P2 | §12.5 过时 | 维护困难 | DESIGN.md | 低（改表格 1 行） |
| P5 | isFastPath_ 死代码 | 代码清洁度 | kernel.h | 低（删 2 行） |
| P6 | p=3.0 空分支 | 代码清洁度 | kernel.h | 低（删 5 行） |
| P7 | json 文件重复 | 配置歧义 | 待确认 | — |
| P8 | OPTYPE 不一致 | 文档准确性 | DESIGN.md | 低（改 1 行） |
