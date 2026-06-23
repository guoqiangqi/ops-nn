# GlobalLpPool 算子设计文档 (Ascend950)

> **范围**: 本文档描述 GlobalLpPool 算子在 Ascend950 (arch35) 上的完整设计。
> 基于 [[reduce-normal-pattern-design]] 泛化 Reduce 模板，遵循 [[reduce-ub-partition-rules]] UB 划分规则、
> [[reduce-bisection-algorithm]] 二分累加算法、[[ascendc-op-dev-rules]] 通用开发规范。

---

## 一、算子概述

### 1.1 功能

全局 Lp 池化：对 4D 或 5D 输入沿空间维度做 Lp 范数聚合。

**计算公式（与 PyTorch LpPool 语义一致）**:

```
y = ( Σ |x|^p )^(1/p)   沿空间维度求和
```

### 1.2 输入输出

| 参数 | 类型 | 说明 |
|------|------|------|
| `input_x` | Tensor, dtype ∈ {bfloat16, float16, float32} | 4D NCHW 或 5D NCD0D1D2 |
| `p` | float attr, 默认 2.0 | Lp 范数幂次 |
| `output_y` | Tensor, 与 input_x 同 dtype | 4D→(N,C,1,1); 5D→(N,C,1,1,1) |

### 1.3 计算步骤

```
1. Cast input to fp32 (if not fp32): Reg::LoadAlign<D_T, DIST_UNPACK_B16> + Reg::Cast<float, D_T> + StoreAlign
2. Power(|x|, p): 标准 AscendC 逐元素 API (Mul/Abs/Ln/Muls/Exp) + PipeBarrier<PIPE_V>
3. ReduceSum along spatial dims (keepdims=True)
4. Power(sum, 1/p): 标准 AscendC 逐元素 API (Sqrt/Ln/Muls/Exp) + PipeBarrier<PIPE_V>
5. Cast back to original dtype: Reg::LoadAlign<float> + Reg::Cast<D_T, float> + StoreAlign<D_T>
```

### 1.4 Power 计算分支

| p 值 | 实现 | 备注 |
|------|------|------|
| p == 1.0 | `Abs` | 快路径: `\|x\|^1 = \|x\|`, 仅需 Abs |
| p == 2.0 | `Reg::Mul(vx, vx, vx, mask)` (VF内) | 快路径: `\|x\|² = x²`, Abs 不需要 (偶次幂) |
| p == 3.0 | `exp(p * ln(\|x\|))`（通用路径） | Abs→Ln→Muls→Exp，与通用路径统一。Abs→Copy→Mul→Mul 专用路径因跨 slot VF copy + PipeBarrier 同步不可靠，已弃用（真机验证 Mul 链在部分场景结果错误） |
| 其他 | `\|x\|^p = exp(p * log(\|x\|))` 使用标准 AscendC 逐元素 API: `Abs → Ln → Muls → Exp` | 通用路径, 全部在 `LocalTensor<float>` 上操作 |

> **Abs 要求**: 数学公式为 `\|x\|^p`，奇次幂 (p=1,3,5,…) 必须显式 Abs。偶次幂 (p=2,4,6,…) `\|x\|^p = x^p`，Abs 冗余但无害。

> **API 选型说明 (HYBRID 方案，ref: ascendc-regbase-vf-programming.md + Cast_regbase_detail.md)**:
> - **算术 (必须 Reg::)**: Membase `LocalTensor` 逐元素 API (`Abs/Ln/Muls/Exp/Mul/Sqrt`) 在 TBuf/VECCALC 缓冲区上为静默 no-op（数据不变化），需改为 Reg:: VF 操作（`Reg::Abs/Reg::Ln/Reg::Muls/Reg::Exp/Reg::Mul/Reg::Sqrt`），在 `__VEC_SCOPE__` 内执行。与 euclidean_norm 的 CastSquareVf 实现一致（ref: ascendc/regbase/08-tail-elements.md）。
> - **类型转换 (推荐 Reg::)**: `ascendc-regbase-vf-programming.md` 明确推荐 VF 内 `DIST_UNPACK_B16` + `Reg::Cast` 完成 b16↔f32 转换，避免 membase Cast 预转换占用额外 UB 空间。同仓 reduce_log_sum 已验证此模式在 CANN 9.1.0 编译通过 (TTK BINARY_MATCH PASS)。kNeedCast=false (fp32) 时直接用 `DataCopy`。

---

## 二、Pattern 与合轴分析

### 2.1 输入 Pattern

- 4D (N,C,H,W): axes = [2,3] → 去 1 轴 → 合轴 → A(N×C), R(H×W) → **AR pattern, tail R**
- 5D (N,C,D0,D1,D2): axes = [2,3,4] → 去 1 轴 → 合轴 → A(N×C), R(D0×D1×D2) → **AR pattern, tail R**

**两种输入都归约为 AR（2 轴），tail R。**

### 2.2 简化归一化策略

本算子采用**简化版归一化**，与 [[reduce-normal-pattern-design]] §1.1 的四步归一化存在以下裁切：

> 知识库完整归一化：去 1 轴 → 合轴 → 补 leading A → 补 ARA 增广

本算子**不执行"去 1 轴"和"补 ARA 增广"**：
- 空间维度 size=1 时**不删除该轴**，保留在 R_bundle 中（R=H×W 或 R=D0×D1×D2 ≥ 1）
- 因此 pattern 恒为 AR、isTailR 恒为 true，TilingKey 中 isTailR 硬编码为 1
- 当所有空间维均为 1 时：R=1，reduce 等价 identity，AR 路径结果正确

**裁切理由**：
1. GlobalLpPool 的空间维度乘积至少为 1（不存在 R=0），不存在"纯 A 退化"触发 补ARA 增广的场景
2. 避免引入 ARA（tail A）路径的额外 TilingKey 实例和 kernel 代码分支
3. R=1 时 DataCopyPad 的 MTE burst 性能影响可忽略（只有 1 个元素）

### 2.3 结论

| 属性 | 值 |
|------|-----|
| axisNum | 2 |
| isTailR | **true** (偶数轴, 恒为 AR) |
| aSplit | 可切的最外 A 轴 = 0 (N×C 合成) |
| rSplit | 可切的最外 R 轴 = 1 (H×W / D0×D1×D2 合成) |

---

## 三、Reducer 选择

本算子 reduce 操作为 **ReduceSum**，参数：

| 接口 | 值 | 说明 |
|------|-----|------|
| identity | `0.0f` | cacheBuf 初值 / padding |
| combine(a,b) | `a + b` | 加法 |
| pad_value | `0.0f` (InputT 表示) | DataCopyPad 行尾填充 |
| post_op | **无** | 后处理在 PostElewise 完成 |
| empty_r_output_value | `0.0f` | EMPTY_R 输出 |
| needs_bisection | **true** | fp32 累加需要二分树降误差 |
| is_fast_path | **true** | `pre_elewise(pad_value=0)` = `0^p` = `0` = identity (p > 0 时)；其它 p 值见 §12 分支覆盖 |

> **is_fast_path = true 的决定**: DataCopyPad 用 `0` 填充 padding 区，经 pre_elewise 计算 `0^p` 后: p>0 时 `0^p=0=identity`，p=0 时 `0^0` 非定义（但实际不会用 p=0）；p=1 时 identity。等价 identity，走 Fast 路径（不需 `ClearInnerBurstTailPadVf`）。

---

## 四、TilingKey 设计

```cpp
// global_lppool_tiling_key.h
ASCENDC_TPL_ARGS_DECL(
    GlobalLpPool,
    ASCENDC_TPL_BOOL_DECL(isEmptyTensor, 0, 1),
    ASCENDC_TPL_BOOL_DECL(isTailR, 0, 1),
);

ASCENDC_TPL_SEL(
    // normal 模板: isTailR=1 (AR pattern)
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_BOOL_SEL(isEmptyTensor, 0),
        ASCENDC_TPL_BOOL_SEL(isTailR, 1),
    ),
    // 空 tensor 模板
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_BOOL_SEL(isEmptyTensor, 1),
        ASCENDC_TPL_BOOL_SEL(isTailR, 0),
    ),
);
```

共 **2 个 tilingkey** (normal + empty)。dtype 走 `DTYPE_X` 编译期实例化,不进 tilingkey。
isTailR 固定为 1 (AR pattern)。

---

## 五、TilingData 设计

```cpp
struct GlobalLpPoolTilingData {
    // ─── pattern 描述 ───
    int32_t axisNum;                  // = 2
    int64_t axisShape[9];             // 合轴后: [A, R]
    int64_t axisStride[9];            // 合轴后 AR 步长: [R, 1] (= [H×W, 1] 或 [D0×D1×D2, 1])

    // ─── 多核切分 ───
    int64_t aLoopCntTotal;            // = aSplitChunkCnt (外层 A 只有一根)
    int64_t aSplitChunkCnt;           // = CeilDiv(A, aUbFactor)
    int64_t aBigCoreLoopCnt;
    int64_t aSmallCoreLoopCnt;
    int32_t aBigCoreCnt;
    int32_t usedCoreNum;

    // ─── UB 切分 ───
    int32_t aSplitAxisIdx;            // = 0 (最外 A)
    int32_t rSplitAxisIdx;            // = 1 (最外 R)
    int64_t aUbFactor;                // valid A chunk 大小
    int64_t aUbFactorAlign;           // = aUbFactor (tail-R 下 A 非 burst tail)
    int64_t rUbFactor;                // valid R chunk 大小
    int64_t rUbFactorAlign;           // padded = CeilAlign(rUbFactor, BS) (tail-R, rSplit==LastR)
    int64_t innerAProd;               // = 1 (aSplit==LastA=0)
    int64_t innerAProdAlign;          // = 1
    int64_t innerRProd;               // = 1 (rSplit==LastR=1)
    int64_t innerRProdAlign;          // = 1

    // ─── 外层 R loop ───
    int64_t rLoopCntTotal;            // = CeilDiv(R, rUbFactor)

    // ─── UB buffer 字节数 ───
    int64_t preReduceUbSize;          // CeilAlign(unit × sizeof(D_T), blockSize)
    int64_t postReduceUbSize;         // CeilAlign(aTotal × sizeof(D_T), blockSize)
    int64_t tmpBufUbSize;             // CeilAlign(unit × sizeof(float), blockSize)
    int64_t cacheBufUbSize;           // = 16 × 1024
    int64_t cacheLevelStride;         // = CeilAlign(aUbFactorAlign × innerAProdAlign, blockSize/sizeof(float))
                                      //   cacheBuf 每层物理 stride（fp32 lane 数, 32B 对齐）
                                      //   AR 下 innerAProdAlign=1, 当 aUbFactorAlign=1 时必须 CeilAlign(1,8)=8
                                      //   用于 UpdateCache VF 层偏移和 PostElewise 读树根

    // ─── 算子专有 ───
    float p;                          // Lp 范数幂次 (host 侧预存, kernel 侧用)
    float invP;                       // = 1.0f / p (post_elewise 用; p==0 时特殊处理见 §12)
};
```

> `axisNum=2, aSplitAxisIdx=0, rSplitAxisIdx=1, innerAProd=innerRProd=innerAProdAlign=innerRProdAlign=1` 均为常量, kernel 端编译期可知,可不依赖 tilingdata。
> `cacheLevelStride` 虽可从 aUbFactorAlign 派生（= CeilAlign(aUbFactorAlign, 8)），但为保 kernel 侧一致性，由 host 预计算写入 TilingData。

---

## 六、UB 划分策略

### 6.1 Buffer 分类 (N_pre_reuse=1, N_pre_parallel=0, N_out=1, N_post_extra=0)

| 类别 | 个数 | dtype | DB | 说明 |
|------|------|-------|----|------|
| preInBuf 复用槽 | 1 路 × DB=2 | D_T | 开 | 唯一输入 x, 开 DB 支持 MTE/Vector 流水 |
| preInBuf 并行槽 | 0 路 | — | — | 无 |
| tmpBuf | 2 份 | fp32 | 不开 | Phase A 主+尾配对 |
| cacheBuf | 1 份 = 16KB | fp32 | 不开 | 二分缓存树 |
| outBuf | 1 路 | D_T | 不开 | 输出 y |
| postInBuf | 0 路 | — | — | 无 (reduce 后直接 post_elewise 操作 reduce 结果) |

共 **6 份物理 buffer**: preIn ×2 (DB) + tmpBuf ×2 (主+尾) + cacheBuf ×1 + outBuf ×1。

### 6.2 UB 预算公式

本算子 N_pre_reuse=1, N_pre_parallel=0, N_out=1, N_post_extra=0。代入 [[reduce-normal-pattern-design]] §5.0.3 通用预算不等式：

```
ubAvailable = ubSize - cacheBufUbSize  (= ubSize - 16KB)

// unit: 单路 preIn 内层 padded 元素数 (ref: §5.0.3)
//   = aUbFactorAlign × innerAProdAlign × r.i × innerRProdAlign
//   本算子 AR 两轴, innerAProdAlign=innerRProdAlign=1:
unit   = aUbFactorAlign × r.i                      // padded: aUbFactorAlign 是 UB A 行 stride
aTotal = aUbFactorAlign × innerAProdAlign          // outBuf 元素数 (R 已 reduce)
       = aUbFactorAlign                             // innerAProdAlign=1

  DB × N_pre_reuse × unit × sizeof(D_T)            // preIn DB 槽 = 2 × unit × sizeof(D_T)
+ 2 × unit × sizeof(float)                         // tmpBuf 主+尾
+ N_out × aTotal × sizeof(D_T)                     // outBuf
≤ ubAvailable
```

> tail-R 下 aUbFactorAlign = aUbFactor (A 非 burst tail, §6.3)，但公式统一用 Align 版本以与知识库一致。

```cpp
bytesPerRElem = (DB × N_pre_reuse + N_pre_parallel) × sizeof(D_T) + 2 × sizeof(float)
              = 2 × sizeof(D_T) + 8
aOnlyBytes    = (N_out + N_post_extra) × sizeof(D_T) × aTotal
              = 1 × aTotal × sizeof(D_T)
r.i_max       = (ubAvailable - aOnlyBytes) / (aTotal × bytesPerRElem)
// r.i_max: R 维 padded 元素数上界。仅用于预算反解, 最终 buffer 大小由 §6.6 用 rUbFactorAlign 计算
```

### 6.3 Step 1: 定 aSplit 与 aUbFactor

aSplit = 0 (最外 A = LastA, 仅一根 A 轴)。tail-R 下 A 不是 burst tail, 用 [[reduce-normal-pattern-design]] §5.1.1 tail-R 公式:

```cpp
totalA = axisShape[0];                              // N×C 合并
atmp = min(MAX_INNER_A_INIT_ELEM, CeilDiv(totalA, coreNum));
// MAX_INNER_A_INIT_ELEM = cacheLineSize / sizeof(D_T) → fp32=128, fp16/bf16=256

innerAProd = 1; innerAProdAlign = 1;
aSplit = 0;  // LastA=0
// while 不进入 (没有更外 A): innerAProd / innerAProdAlign 保持 1
aUbFactor = min(atmp, axisShape[0]);               // = atmp
// tail-R + aSplit==LastA + isTailR=true → A 不是 burst tail:
//   不需要 CeilAlign, aUbFactorAlign = aUbFactor (chunk 计数, 不进 blockLen)
aUbFactorAlign = aUbFactor;
```

> 与泛化模板的 climb 循环一致：tail-R 下 `aSplit==LastA && isTailR` 走 else 分支 —— A 是 chunk 计数而非 burst 尾轴, 不调 CeilAlign。

### 6.4 Step 2: 定 rSplit 与 rUbFactor

rSplit = 1 (最外 R = LastR, 仅一根 R 轴)。isTailR=true。

```cpp
innerRProd = 1; innerRProdAlign = 1;
rSplit = 1;  // LastR=1
// while 不进入 (没有更外 R), 直接:
rUbFactor = r.i_max / 1;                           // = r.i_max
rUbFactor = min(rUbFactor, axisShape[1]);

// Step 2c-1: 切多 chunk 时 FloorAlign
if (rUbFactor < axisShape[1]):
    rUbFactor = FloorAlign(rUbFactor, blockSize / sizeof(D_T));
    if (rUbFactor == 0) return TILING_FAIL;         // 连一个 block 都装不下

// Step 2c-2: rSplit==LastR && isTailR → rUbFactorAlign 兜底
rUbFactorAlign = CeilAlign(rUbFactor, blockSize / sizeof(D_T));
```

### 6.5 Step 3: R 全载后扩 A

若 `rUbFactor == axisShape[1]` (R 全载, 且无更外 R 轴——AR 仅一根 R):

```cpp
atmp_new = SolveAFromUbBudget(rUbFactorAlign, 1);  // ubAvailable / coeff
atmp_new = min(atmp_new, totalA);
atmp_new = min(atmp_new, cacheBufUbSize / sizeof(float));  // cacheBuf 硬约束

if (atmp_new > aUbFactor):
    // 重做 climb 反推 aSplit / aUbFactor (本算子 aSplit=0 恒不变)
    //   判定 aSplit 位置以决定是否 FloorAlign:
    //     burst-tail: aSplit == LastA && !isTailR (tail-A) → FloorAlign
    //     非 burst-tail: 其余 (含 tail-R 下 aSplit==LastA) → 不 FloorAlign
    //   本算子 isTailR=true, aSplit=0=LastA → A 非 burst tail → 不 FloorAlign
    aTotalUb = min(atmp_new / innerAProdAlign, axisShape[aSplit]);
    //  已知 innerAProdAlign=1, 简化: aTotalUb = min(atmp_new, totalA)
    aUbFactor      = aTotalUb;                               // 非 burst-tail: 直接使用, 不 FloorAlign
    aUbFactorAlign = aUbFactor;                              // tail-R 下 A 非 burst tail, 不需 CeilAlign
```

### 6.5-bis cacheBuf 通用容量校验 (needs_bisection=true)

**Step 3 的 cacheBuf 钳制仅在 R 全载分支 (cacheCount=1) 生效。非全载 R 场景也需要校验**：

```
cacheCount = ⌊log₂(rLoopCntTotal)⌋ + 1     // = CalLog2(FindNearestPower2(rLoopCntTotal)) + 1
// 硬约束: (缓存树层数 + ReduceSum临时层) × cacheLevelStride ≤ cacheBuf 容量
// +1 层为 ReduceSumOnTmp0 的临时输出目标层（写入 cacheBuf[treeDepth × cacheLevelStride]）
totalLayers = cacheCount + 1
totalLayers × cacheLevelStride × sizeof(float) ≤ cacheBufUbSize
```

本算子 `innerAProdAlign=1`，简化为：
```
(cacheCount + 1) × cacheLevelStride × sizeof(float) ≤ cacheBufUbSize (= 16KB)
```

> **上限参考** (ref: reduce-ub-partition-rules §3.4):
> | D_T | 初始 aUbFactor | cacheBuf 单层 | 最大 cacheCount | rLoopCnt 上限 |
> |-----|---------------|---------------|-----------------|--------------|
> | fp32 | 128 | 512B | 32 | ≈ 4.3e9 |
> | fp16/bf16 | 256 | 1024B | 16 | 65536 |
>
> fp16/bf16 取 aUbFactor=256 时 rLoopCnt 上限 65536 —— R 到这量级时应走 group 模板。
> 若 tiling 计算发现约束不满足，返回 TILING_FAIL 交由上层降级。

实际校验可放在 Step 2 完成后（`rUbFactor / rUbFactorAlign / rLoopCntTotal` 均已确定），
若 `(cacheCount + 1) × cacheLevelStride × sizeof(float) > cacheBufUbSize`：
- 不扩 A（即使 R 全载），减小 aUbFactor 重试 (如 fp16 256→128)
- 若仍不满足，返回 TILING_FAIL

### 6.5-ter VL 安全填充 (VF LoadAlign Over-read Guard)

**问题**：`Reg::LoadAlign<float>` 无条件访问 256B（64 fp32 lanes），`DIST_UNPACK_B16` 访问 128B。不读取 mask，始终加载完整 VL。当 `unit = aUbFactorAlign × rUbFactorAlign < 64` 时，最后一条 LOAD 指令超出 buffer 边界 → **VEC_ERROR**。

**修复**：在 buffer 尾部追加 1 VL 的安全填充，不修改 rUbFactorAlign（行步距不变，数据布局不变）：

| buffer | 填充量 | 原因 |
|--------|--------|------|
| preIn | +128B | DIST_UNPACK_B16 LoadAlign 访问 128B |
| tmpBuf | +256B | fp32 LoadAlign 访问 256B |

```cpp
static constexpr int64_t VL_BYTES_F32 = 256;
static constexpr int64_t VL_BYTES_B16 = 128;
preReduceUbSize  = CeilAlign(unit × sizeof(D_T), blockSize) + VL_BYTES_B16;
tmpBufUbSize     = CeilAlign(unit × sizeof(float), blockSize) + VL_BYTES_F32;
```

> ⚠️ 填充仅在 `unit < 64` 时起效（小 shape），大 shape 的 unit >> 64，填充可忽略。不影响 UB 预算计算（填充在预算反解之后叠加，仅需不超过 ubSize 总上限）。

### 6.6 TilingData 填充

```cpp
rLoopCntTotal = CeilDiv(axisShape[1], rUbFactor);

// unit = aUbFactorAlign × innerAProdAlign × rUbFactorAlign × innerRProdAlign
//   本算子 AR 两轴: innerAProdAlign = innerRProdAlign = 1, 退化为:
unit = aUbFactorAlign × rUbFactorAlign;             // padded
aTotal = aUbFactorAlign;                            // = aUbFactorAlign × innerAProdAlign (=1)
preReduceUbSize  = CeilAlign(unit × sizeof(D_T), blockSize) + VL_BYTES_B16;
postReduceUbSize = CeilAlign(aTotal × sizeof(D_T), blockSize);
tmpBufUbSize     = CeilAlign(unit × sizeof(float), blockSize) + VL_BYTES_F32;
cacheBufUbSize   = 16 × 1024;
cacheLevelStride = CeilAlign(aTotal, blockSize / sizeof(float));
// cacheLevelStride: cacheBuf 每层物理 stride (fp32 lane 数, 32B 对齐)
//   当 aTotal=1 时必须 CeilAlign(1, 8) = 8, 否则 VF LoadAlign 非 32B 对齐
```

---

## 七、多核切分

遵循 [[reduce-normal-pattern-design]] §六。外层 A 只有一根 (aSplit=0), aSplitChunkCnt = CeilDiv(axisShape[0], aUbFactor)。

```cpp
aLoopCntTotal  = aSplitChunkCnt;                    // 无外层 A, = aSplitChunkCnt
usedCoreNum    = min(aLoopCntTotal, coreNum);
```

大小核均衡与 §6.2-6.3 完全一致。CopyIn: 输出 y 在 GM 上纯 A 轴 dense (无 R 维), 按 aUbFactor chunk 分核写入。

---

## 八、Kernel 骨架

### 8.1 主流程伪码 (needs_bisection=true)

```text
template <bool isEmptyTensor, bool isTailR>
__global__ __aicore__ void global_lppool_kernel(
    GM_ADDR input_x, GM_ADDR output_y, GM_ADDR workspace, GM_ADDR tiling)
{
    if (isEmptyTensor) { /* §12 空 tensor 模板 */ return; }
    // isTailR = true (AR pattern)

    ParseTilingData(tiling);
    if (blockIdx >= usedCoreNum) return;

    // blockIdx → [aLoopStart, aLoopEnd)
    UnravelBlockRange(blockIdx, aLoopStart, aLoopEnd);

    // 二分调度参数（参见 reduce-bisection-algorithm §2）
    bisectionPos  = FindNearestPower2(rLoopCntTotal);
    bisectionTail = rLoopCntTotal - bisectionPos;
    treeDepth     = CalLog2(bisectionPos) + 1;

    for aLoopIdx in [aLoopStart, aLoopEnd):
        a_off = aLoopIdx × aUbFactor;
        a_len = min(aUbFactor, axisShape[0] - a_off);

        ClearCacheTree();                            // cacheBuf 清零 (Duplicate 0.0f)

        // 主循环: [0, bisectionPos)
        //   Phase A: [0, bisectionTail) — 头尾配对，每轮处理 2 个 R chunk
        //   Phase B: [bisectionTail, bisectionPos) — 独立处理，每轮 1 个 chunk
        for rIdx in [0, bisectionPos):
            // 主段 r_len
            r_len_main = min(rUbFactor, axisShape[1] - rIdx × rUbFactor);

            if (rIdx < bisectionTail):
                // ── Phase A: 主段(rIdx) 与 尾段(rIdx+bisectionPos) 配对 ──
                // 尾段 r_len 独立计算 (尾段可能 partial chunk)
                r_len_tail = min(rUbFactor,
                    axisShape[1] - (rIdx + bisectionPos) × rUbFactor);

                CopyIn(mainGmOff, r_len_main, preIn0);     // 主段: rIdx chunk
                PreElewise(preIn0, tmpBuf[0]);
                CopyIn(tailGmOff, r_len_tail, preIn1);     // 尾段: rIdx+bisectionPos chunk
                PreElewise(preIn1, tmpBuf[1]);
                MergeTmpBuf();                              // tmpBuf[0] += tmpBuf[1] (标准 Add API)
                ReduceSum(cacheBuf, tmpBuf[0]);             // src≠dst (知识库 §6.4)
                // ReduceSum API (ref: reduce-bisection-algorithm §4):
                //   uint32_t shape[] = {aUbFactorAlign, rUbFactorAlign};
                //   ReduceSum<float, Pattern::Reduce::AR, true>(cacheBuf, tmpBuf[0], shape, true);
                //   Pattern::AR: 第一维 A (keep), 第二维 R (reduce) → UB layout [A_bundle, R_bundle] 匹配
                //   ⚠️ CopyIn 输出 UB 排布为 [A_bundle, R_bundle]，必须用 AR pattern；RA pattern 期望 [R_bundle, A_bundle] 会 transposition 错误
                //   isReuseSource=true: API 可复用 src 内存做临时空间 (Reduce 后不需 src)
            else:
                // ── Phase B: 主段独立处理 ──
                CopyIn(mainGmOff, r_len_main, preIn);
                PreElewise(preIn, tmpBuf[0]);
                ReduceSum(cacheBuf, tmpBuf[0]);             // 同上, 仅用 tmpBuf[0], tmpBuf[1] 空闲

            DoCaching(rIdx);                                // 缓存树更新

        // PostElewise: 从 cacheBuf[(cacheCount-1) × cacheLevelStride] 读树根
        //   power(result, 1/p) + cast back (标准 API)
        PostElewise(treeRoot, outBuf);
        // CopyOut
        CopyOut(outBuf, a_off, a_len);
}
```

> **Phase A GM offset**: 主段 `mainGmOff = a_off × axisStride[0] + rIdx × rUbFactor × axisStride[1]`；
> 尾段 `tailGmOff = a_off × axisStride[0] + (rIdx + bisectionPos) × rUbFactor × axisStride[1]`。
> 尾段 `r_len_tail` 可能与主段 `r_len_main` 不同（尾段可能 partial）。

### 8.2 PreElewise (Cast + Power)

方案 (ref: ascendc-regbase-vf-programming.md + ascendc/regbase/08-tail-elements.md)：
类型转换走 Reg::（寄存器内完成，不占 UB），算数同样走 Reg:: VF 操作（Membase API 在 TBuf 上为 no-op）。

```cpp
LocalTensor<float> workBuf = tmpBuf_[slot];

if constexpr (kNeedCast) {
    // ── half/bf16→float: DIST_UNPACK_B16 + Reg::Cast (ref: Cast_regbase_detail.md §3.1) ──
    __VEC_SCOPE__ {
        for each VL_F32 block (64 elements):
            Reg::LoadAlign<D_T, DIST_UNPACK_B16>(vh, ubPtr);   // 128B b16 → b16 reg
            Reg::Cast<float, D_T, kCtWiden>(vx, vh, mask);     // b16 reg → f32 reg (widen)
            Reg::StoreAlign<float>(dstAddr, vx, mask);          // f32 reg → UB
    }
} else {
    DataCopy(workBuf, preIn, totalCount);                       // fp32: 直接拷贝
}

// ── Power 计算: Reg:: VF 操作 (Membase 在 TBuf 上为 no-op) ──
// Formula: |x|^p on fp32 workBuf
// 通用路径 (p ≠ 1.0, p ≠ 2.0):
//   __VEC_SCOPE__ {
//       Abs loop → LocalMemBar<VEC_STORE, VEC_LOAD>
//       Ln loop  → LocalMemBar<VEC_STORE, VEC_LOAD>
//       Muls loop → LocalMemBar<VEC_STORE, VEC_LOAD>
//       Exp loop
//   }
// ⚠️ PipeBarrier<PIPE_V>() 禁止在 __VEC_SCOPE__ 内使用 (Membase op in VF scope → UB)
// 跨子阶段 RAW 依赖改用 Reg::LocalMemBar<VEC_STORE, VEC_LOAD>()
PipeBarrier<PIPE_V>();  // ⚠ 仅应在 VF scope 外使用
if      (pVal == 1.0f): Abs(workBuf, workBuf, n);                 // |x|^1 = |x|, 仅需 Abs
else if (pVal == 2.0f): Mul(workBuf, workBuf, workBuf, n);        // |x|² = x², Abs 不需要 (偶次幂)
else:                   Abs → Ln → Muls(p) → Exp;                 // exp(p·log(|x|)), 含 p=3.0
```

### 8.3 PostElewise (Power + Cast)

同样：算数走 Reg:: VF 操作，f32→b16 缩位走 Reg::Cast (ref: Cast_regbase_detail.md §3.2)。

**⚠️ 数据流必须走 euclidean_norm 模式（cache root → Reg → outQue tensor 直写）**：
- ❌ 禁止 `DataCopy(outBuf, workBuf, outCount)` — VECCALC → VECOUT 的 DataCopy 不可靠（可能导致静默 no-op 或 kernel crash）
- ✅ 用 `Reg::StoreAlign` 直接写入 outQue_ tensor 的物理地址 (`outBuf.GetPhyAddr()`)
- ✅ 运行时分支（`if (invPVal == 0.5f) ...`）必须在 `__VEC_SCOPE__` **外面**（VF 约束 #1：VF 内禁止运行时 if/else，否则 bisheng 编译器 segfault）
- 参考实现：`euclidean_norm PostElewiseAndCopyOut`（直接 Reg::StoreAlign 到 outPtr，不经过 DataCopy）

```cpp
// ═══ 正确模式（euclidean_norm style）：cache root → Reg::Sqrt → outQue_ 直写 ═══
__ubuf__ float* rootPtr = cacheBuf_.Get<float>().GetPhyAddr() + rootOff;
__ubuf__ D_T*   outPtr  = reinterpret_cast<__ubuf__ D_T*>(outBuf.GetPhyAddr());

// ★ 运行时分支在 __VEC_SCOPE__ 外（VF 约束 #1, #6）
if (invPVal == 1.0f) {
    __VEC_SCOPE__ {
        for each VL block:                         // repeatTime = CeilDiv(aUbFactorAlign, 64)
            LoadAlign(f32Reg, rootPtr + off);
            if constexpr (kNeedCast):              // half/bf16: Cast + DIST_PACK_B32 store
                Cast<D_T, float>(b16Reg, f32Reg, mask);
                StoreAlign<D_T, DIST_PACK_B32>(outPtr + off, b16Reg, mask);
            else:                                   // fp32: direct float store
                StoreAlign<float>(outPtr + off, f32Reg, mask);
    }
} else if (invPVal == 0.5f) {
    __VEC_SCOPE__ {
        for each VL block:
            LoadAlign(f32Reg, rootPtr + off);
            Sqrt(f32Reg, f32Reg, mask);             // sqrt(sum(x^2))
            // ... Cast + StoreAlign (同上)
    }
} else {
    __VEC_SCOPE__ {
        for each VL block:
            LoadAlign(f32Reg, rootPtr + off);
            Ln(f32Reg, f32Reg, mask);
            Muls(f32Reg, f32Reg, invPVal, mask);
            Exp(f32Reg, f32Reg, mask);
            // ... Cast + StoreAlign (同上)
    }
}
```

> **VF 内约束速查**（ref: ascendc-regbase-vf-programming.md "VF 函数约束"）：
> 1. for 循环从 0 开始，循环控制必须是 `uint16_t`
> 2. VF 内禁止运行时 `if/else`（必须用 `if constexpr`）、禁止类成员变量、禁止数组
> 3. VF 内最多 4 层 for 循环
> **违反时后果**：bisheng clang frontend 崩溃（segfault exit code 139），不带行号错误信息

> - `cacheLevelStride` 由 host tiling 预计算写入 TilingData，kernel 直接读

### 8.3-bis PreElewise 数据完整性与 ZeroRowTailVf

**问题**：PreElewise 中 `DataCopy(workBuf, preIn, totalCount)` 从 preIn 拷贝 **totalCount = aUbFactorAlign × rUbFactorAlign** 个元素到 workBuf。但 CopyInChunk 在部分 R chunk（rLen < rUbFactor）时，每行只写入 `rLen + rightPad` 个有效元素。preIn 行尾 `[rLen+rightPad, rUbFactorAlign)` 区域残留**上一 chunk 的 CopyIn 数据**，直接拷贝会导致上一 chunk 数据被重复累加。

**修复**：`ZeroRowTailVf(tmpBufIdx, rLen)` — 在 `PreElewiseVf` 之后逐行清零 workBuf 行尾：

```
对每一行 r ∈ [0, aUbFactorAlign):
    写 0.0f 到 workBuf[r × rUbFactorAlign + rLen : r × rUbFactorAlign + rUbFactorAlign - 1]
```

**StoreAlign 对齐约束**：`ZeroRowTailVf` 使用 `Reg::StoreAlign` 写零，要求写目标地址 32B 对齐。当 `rLen % 8 ≠ 0`（fp32，8 个 fp32 = 32B）时，`tailStart = rLen` 非 32B 对齐 → **VEC_ERROR**。

**缓解措施（VL 填充）**：见 §6.6-bis。VL 填充使小 shape 的 buffer 足够大，减少小 rLen 场景的触发频率。对于大 shape（rLen 通常为 8 的倍数），对齐条件自动满足。

### 8.4 CopyIn / CopyOut

**CopyIn (tail-R, K=2)**: UB 排布 `[R_bundle, A_bundle]` = `[rLen, aLen]`, burst 尾轴=R。

```cpp
blockLen   = rLen × sizeof(D_T);
blockCount = aLen;
// srcStride: GM 上 A 行之间的 gap = 整根 R 轴字节数 − 本次搬运字节 (gap 语义, ref: DataCopyPad_detail §8.3.1)
srcStride  = axisShape[1] × sizeof(D_T) - blockLen;

// dstStride: partial chunk 时 UB 行间跳过的 32B 块数
//   规范公式 (ref: reduce-design-pitfalls #17):
//     copyPadBytes = CeilAlign(blockLen, 32)           // HW 实际占行 (32B 粒度)
//     target0Bytes = rUbFactorAlign × sizeof(D_T)       // UB layout 行步距 (padded)
//     dstStride    = (target0Bytes - copyPadBytes) / 32
//   rUbFactorAlign × sizeof(D_T) 恒为 32B 倍数 (bsElem 对齐), blockLen × sizeof(D_T)
//   非 32B 对齐时 copyPadBytes > blockLen, dstStride 自动收窄
//   等价简化: (rUbFactorAlign - rLen) × sizeof(D_T) / 32 (整除下 CeilAlign 差值 < 32)
const int64_t copyPadBytes = CeilAlign(blockLen, 32);
const int64_t target0Bytes = rUbFactorAlign * sizeof(D_T);
dstStride  = (target0Bytes - copyPadBytes) / 32;    // partial chunk 时 > 0; full chunk = 0
```

**CopyOut (tail-R, 路径 1)**: UB outBuf 为 `[aLen]` dense, GM 输出纯 A 轴连续。

```cpp
blockLen   = aLen × sizeof(D_T);
blockCount = 1;
srcStride  = 0;
dstStride  = 0;
```

---

## 九、Infershape 设计

GlobalLpPool 的 reduce axes 恒为空间维度 —— 4D 输入 `[2,3]`、5D 输入 `[2,3,4]`，**不依赖 tensor 输入携带 axes**。因此 infershape 直接按输入 rank 硬编码 axes，不需要 `GetInputTensor` 或 `InputsDataDependency`。

具体实现：
- **GetInputShape(0)** → 获取输入 shape
- **Unknown rank 透传**：`IsUnknownRank` → `SetUnknownRank`
- **维度校验**：仅支持 4D 或 5D，否则 `GRAPH_FAILED`
- **axes 硬编码**：`rank==4 → [2,3]`；`rank==5 → [2,3,4]`
- **keep_dims 固定为 true**（输出保持空间维 size=1）
- **输出 shape 推导**：keepdims=True 固定，N/C 轴保留原值，空间轴置 1（等价 `ReduceDimsWithKeepDims` 语义）

> 与泛化 reduce 算子不同，本算子不需要 tensor-axes 路径、不需要 `InputsDataDependency`、不需要空 axes 展开。详见 [[reduce-op-infershape-design]] §二 两种风格的对照。

---

## 十、编译配置

编译在 nn仓（ops-nn）内通过 `add_modules_sources` 宏完成。与其他 pooling 算子（avg_pool, max_pool_v3 等）一致，使用 `aclnn_exclude` 模式：

```cmake
# CMakeLists.txt（nn仓子目录模式）
set(SUPPORT_COMPUTE_UNIT "ascend950")
set(SUPPORT_TILING_DIR "arch35")
add_modules_sources(HOSTNAME ${OPHOST_NAME} MODE PRIVATE DIR ${CMAKE_CURRENT_SOURCE_DIR}
                    OPTYPE global_lp_pool
                    ACLNNTYPE aclnn_exclude COMPUTE_UNIT ${SUPPORT_COMPUTE_UNIT}
                    TILING_DIR ${SUPPORT_TILING_DIR} DISABLE_IN_OPP TRUE)
```

- **`ACLNNTYPE aclnn_exclude`**: 与其他仓内算子一致，不使用自动生成的 ACLNN API（需要手写 `op_api/`，或将 kernel 二进制通过 vendor 目录注册）
- **`DISABLE_IN_OPP TRUE`**: 不入标准 OPP 包（作为独立 vendor 分发）
- **`fj0613` 后缀**: 避免与其他 GlobalLpPool 项目包名冲突
- 架构标志（`ASCENDC_ARCH35`、`ASCENDC_REGBASE_VF`）由 build.sh 按 `--soc=ascend950` 自动注入

---

## 十一、文件清单

| 文件 | 说明 |
|------|------|
| `op_host/arch35/global_lppool_tiling_arch35.h` | Tiling 常量/结构体声明 |
| `op_host/arch35/global_lppool_tiling_arch35.cpp` | Tiling 策略实现 |
| `op_kernel/arch35/global_lppool_tiling_data.h` | TilingData struct |
| `op_kernel/arch35/global_lppool_tiling_key.h` | TilingKey 模板声明 |
| `op_kernel/arch35/global_lppool_kernel.h` | Kernel 实现 (pre_elewise + reduce + post_elewise) |
| `op_kernel/arch35/global_lppool_empty.h` | 空 tensor 分支 |
| `op_kernel/global_lppool_apt.cpp` | APT 入口 |
| `op_host/global_lppool_infershape.cpp` | Infershape |
| `op_host/global_lppool_def.cpp` | 算子定义 (REG_OP) |
| `CMakeLists.txt` | 编译配置 |
| `tests/ut/...` | 单元测试 |

---

## 十二、空 Tensor 分支

遵循 [[reduce-normal-pattern-design]] §1.1 空 tensor 短路规则，在合轴四步之前先检测：

### 12.1 判定与分发

```
if (A == 0)           → EMPTY_A:  输出为空 tensor，不启动任何核 (usedCoreNum=0)
else if (R == 0)      → EMPTY_R:  输出每个 A entry 填入 identity (0.0f)，按 aUbFactor chunk 分核
else                  → 正常路径: 进入合轴 + tiling 流水线
```

### 12.2 TilingKey

空 tensor 共用一份 TilingKey：`isEmptyTensor=1, isTailR=0`（kernel 不读 isTailR）。

### 12.3 TilingData

| 字段 | EMPTY_A | EMPTY_R |
|------|---------|---------|
| `usedCoreNum` | 0 | 正常多核分片 (仅 A 轴) |
| `aUbFactor` | 0 | `min(MAX_INNER_A_INIT_ELEM, CeilDiv(totalA, coreNum))` |
| `aUbFactorAlign` | 0 | = aUbFactor |
| `rUbFactor / rUbFactorAlign / rLoopCntTotal` | 0 | 0（R 轴无迭代） |
| `tmpBufUbSize` | 0 | 0（不需 tmpBuf） |
| `postReduceUbSize` | 0 | `CeilAlign(aUbFactor × sizeof(D_T), blockSize)` |

### 12.4 Kernel 行为

- **EMPTY_A** (usedCoreNum==0): `Process()` 直接返回，framework 不调度任何核。
- **EMPTY_R** (usedCoreNum>0): `Process()` 进入 isEmptyTensor 分支，对每个 A chunk：
  1. `Duplicate<D_T>(outBuf, 0.0f, aLen)` — 填入 identity
  2. `CopyOut` — 写回 GM 对应位置

### 12.5 分支覆盖

| 分支 | 条件 | 说明 |
|------|------|------|
| p == 1.0 | `Abs` | Fast path: `\|x\|^1 = \|x\|` |
| p == 2.0 | `Mul` (标准 API) | Fast path (最常用): `\|x\|² = x²`, Abs 冗余但无害 |
| p == 3.0 | `Abs → Mul` × 2 (标准 API) | Fast path: `\|x\|³`, Abs 必须 (奇次幂) |
| 其他 p > 0 | `Abs → Ln → Muls → Exp` 标准 AscendC API | 通用路径, 全部在 `LocalTensor<float>` 上 |
| needCast=true | bf16/fp16 输入 | DataCopy 自动完成 D_T↔float 转换 |
| needCast=false | fp32 输入 | 跳过类型转换, 直接用 float tensor |
| EMPTY_A | A 轴有 0 | usedCoreNum=0, 不启动核 |
| EMPTY_R | R 轴有 0, A 轴全>0 | 写入 empty_r_output_value = 0.0f |

---

## 十三、约束索引

| # | 约束 | 出处 |
|---|------|------|
| 1 | 仅支持 Ascend950 (arch35) | 平台 |
| 2 | dtype ∈ {bf16, fp16, fp32} | REG_OP 注册 |
| 3 | 输入维度 = 4 或 5 | PARAM_CHECK |
| 4 | p 为 float attr | REG_OP 声明 |
| 5 | needs_bisection = true | SUM reducer |
| 6 | is_fast_path = true | pre_elewise(pad_value=0)=identity |
| 7 | 所有 InitBuffer 大小 blockSize 对齐 | [[ascendc-op-dev-rules]] §2.5 |
| 8 | half/bf16↔float 类型转换使用 Reg::LoadAlign + Reg::Cast，禁止 membase DataCopy 跨 dtype | ascendc-regbase-vf-programming.md, reduce_log_sum 验证 |
| 9 | 算数运算必须使用 Reg:: VF 操作 (Membase 在 TBuf 上为 no-op)，参照 euclidean_norm CastSquareVf | ascendc/regbase/08-tail-elements.md, 真机验证 Membase Mul/Muls/Sqrt 不生效 |
| 10 | Reg::Cast 扩位/缩位 Trait 必须不同：b16→f32 用 CAST_NONE，f32→b16 用 CAST_RINT | Cast_regbase_detail.md §3 |
| 11 | CopyIn K=2 不需要 Loop 模式 | [[DataCopyPad_detail]] |
| 12 | CopyOut 单 burst (tail-R 路径 1) | design §8.4 |
| 13 | tmpBuf 必须 2 份 | [[reduce-bisection-algorithm]] §2.4 |
| 14 | cacheBuf 固定 16KB | [[reduce-ub-partition-rules]] §3.4 |
| 15 | rUbFactorAlign 与 rUbFactor 分存 | [[reduce-design-pitfalls]] #10 |
| 16 | dstStride 计算用 paddedSize + CeilAlign(blockLen, 32) | [[reduce-design-pitfalls]] #17 |
| 17 | cacheLevelStride = CeilAlign(aTotal, blockSize/sizeof(float))，UpdateCache 层偏移和 PostElewise 树根读取必须用 cacheLevelStride | [[reduce-normal-pattern-design]] §7.3.3 |
| 18 | (cacheCount+1) × cacheLevelStride × sizeof(float) ≤ cacheBufUbSize（+1 为 ReduceSum 临时层），非全载 R 也须校验 | [[reduce-ub-partition-rules]] §3.4, design §6.5-bis |
| 19 | pattern 恒为 AR (isTailR=1)，采用简化归一化（不去 1 轴、不补 ARA） | design §2.2 |
| 20 | aUbFactor=1 时 cacheLevelStride=8，禁止直接用 aUbFactorAlign 做 cacheBuf 寻址 | [[reduce-normal-pattern-design]] §7.3.3 |
| 21 | preIn +128B, tmpBuf +256B VL 安全填充，防 LoadAlign 越界（unit < 64 场景） | design §6.5-ter |
| 22 | PipeBarrier<PIPE_V> 禁止在 __VEC_SCOPE__ 内使用，改用 Reg::LocalMemBar | [[ascendc-regbase-vf-programming]], design §8.2 |
| 23 | ZeroRowTailVf 依赖 rLen 32B 对齐；非对齐场景由 VL 填充缓解 | design §8.3-bis |
