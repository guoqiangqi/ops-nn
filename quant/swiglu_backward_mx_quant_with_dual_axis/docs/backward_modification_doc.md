# SwigluBackwardMxQuantWithDualAxis 反向算子改造文档

## 1. 概述

本文档记录了将正向算子 `SwigluMxQuantWithDualAxis` 改造为反向算子 `SwigluBackwardMxQuantWithDualAxis` 的全部修改内容。

### 1.1 正向 vs 反向对比

| 项目 | 正向 | 反向 |
|------|------|------|
| 输入 | x[M, 2N] | x[M, 2N] + yGrad[M, N] |
| 计算 | y = SiLU(A) × B | grad_B = dy × A × sigmoid(A)<br>grad_A = dy × B × sigmoid(A) × (1+A-A×sigmoid(A)) |
| 量化输入 | y[M, N] | grad_A[M, N] 和 grad_B[M, N] 分别量化 |
| 输出 | y1, mxscale1, y2, mxscale2 | x_grad1, mxscale1, x_grad2, mxscale2 |

### 1.2 数学公式

正向 SwiGLU：
```
A = x[..., :N],  B = x[..., N:]
y = SiLU(A) × B = A × sigmoid(A) × B
```

反向 SwiGLU：
```
sigmoid(A) = 1 / (1 + exp(-A))
grad_B = dy × A × sigmoid(A)
grad_A = dy × B × sigmoid(A) × (1 + A - A × sigmoid(A))
```

其中 dy = yGrad，shape 为 [M, N]。

---

## 2. 修改文件清单

| 文件 | 修改类型 | 阶段 |
|------|----------|------|
| op_host/swiglu_backward_..._def.cpp | 接口定义 | Phase 1 |
| op_kernel/swiglu_backward_..._apt.cpp | kernel 签名 | Phase 1 |
| op_kernel/arch35/..._tilingdata.h | TilingData 结构 | Phase 1 |
| op_kernel/arch35/..._regbase.h | kernel 实现 | Phase 1/2/3 |
| op_host/arch35/..._tiling_arch35.cpp | Tiling 逻辑 | Phase 1/2 |
| op_host/config/ascend950/..._binary.json | 算子配置 | Phase 1 |
| tests/ut/op_host/arch35/test_..._tiling.cpp | UT 测试 | Phase 1 |
| tests/ut/op_host/CMakeLists.txt | UT 构建 | Phase 1 |
| op_host/CMakeLists.txt | 构建配置 | Phase 1 |

---

## 3. 各文件详细修改

### 3.1 op_host/swiglu_backward_mx_quant_with_dual_axis_def.cpp

**修改方式**：新增 `y_grad` 输入，重命名输出

**具体改动**：
- 新增输入 `y_grad`（REQUIRED，dtype 与 x 一致，所有 8 个 dtype 分支都添加）
- 输出重命名：`y1` → `x_grad1`，`mx_scale1` → `mxscale1`，`y2` → `x_grad2`，`mx_scale2` → `mxscale2`

**原因**：反向算子需要额外的梯度输入 yGrad，输出语义从"量化结果"变为"梯度量化结果"。

---

### 3.2 op_kernel/swiglu_backward_mx_quant_with_dual_axis_apt.cpp

**修改方式**：kernel 函数签名新增 `GM_ADDR y_grad` 参数

**具体改动**：
```cpp
// 修改前
__global__ __aicore__ void swiglu_backward_mx_quant_with_dual_axis(
    GM_ADDR x, GM_ADDR group_index, GM_ADDR x_grad1, ...)

// 修改后
__global__ __aicore__ void swiglu_backward_mx_quant_with_dual_axis(
    GM_ADDR x, GM_ADDR y_grad, GM_ADDR group_index, GM_ADDR x_grad1, ...)
```

**原因**：kernel 入口参数顺序必须与 binary.json 中 inputs 的 index 顺序一致。y_grad 是 index=1 的输入。

---

### 3.3 op_kernel/arch35/swiglu_backward_mx_quant_with_dual_axis_tilingdata.h

**修改方式**：新增 `yGradRowStride` 字段

**具体改动**：
```cpp
struct SwigluBackwardMxQuantWithDualAxisTilingData {
    // ... 原有字段 ...
    int64_t yGradRowStride;  // 新增：yGrad 的行步长 = dimN
};
```

**原因**：kernel 侧 CopyInYGrad 需要知道 yGrad 在 GM 中的行步长来计算搬运参数。

---

### 3.4 op_kernel/arch35/swiglu_backward_mx_quant_with_dual_axis_regbase.h

这是改动最大的文件，涵盖 Phase 1/2/3 三个阶段。

#### 3.4.1 Phase 1：接口层（Init）

**修改方式**：新增 yGrad 相关成员和初始化

**具体改动**：
```cpp
// 新增成员
GlobalTensor<xDtype> yGradGm_;

// Init 签名新增参数
void Init(GM_ADDR x, GM_ADDR yGrad, GM_ADDR groupIndex, ...)

// Init 实现中新增
yGradGm_.SetGlobalBuffer((__gm__ xDtype *)(yGrad));
yGradGm_.SetL2CacheHint(CacheMode::CACHE_MODE_NORMAL);
```

**原因**：kernel 需要访问 yGrad 的 GM 地址。

#### 3.4.2 Phase 2：UB 空间分配

**修改方式**：新增 `yGradBuf_` buffer（16KB）

**具体改动**：
```cpp
// 新增成员
TBuf<TPosition::VECCALC> yGradBuf_;

// Init 中新增 buffer 分配
pipe_->InitBuffer(yGradBuf_, inBufferSize);  // 16KB = 64×256×2B / 2
```

**原因**：
- 反向计算需要同时访问 x（在 inQueue_ 中）和 yGrad
- yGrad 每次处理的块大小 = splitBlockH × blockW = 64×256 个元素 × sizeof(xDtype) = 32KB
  - 实际是 64×(blockW/2) 因为 yGrad shape 是 [M, N] 而 N = x尾轴/2... 
  - 更正：yGrad 的列数 = dimN = blockW = 256（tiling 按 blockW 切列），所以 yGradBuf = inBufferSize = inHalfSize_ × sizeof(xDtype) = 64×256×2B = 32KB
- UB 总预算：正向 ~115KB + yGradBuf 32KB = ~147KB < 192KB，空间充裕
- 使用 `TBuf`（非 `TQue`）：不需要 double buffer，因为 CopyInYGrad 和后续计算是串行的，MTE2 通道只有一个无法并行

#### 3.4.3 Phase 3：计算逻辑

**新增函数 `CopyInYGrad`**：
```cpp
void CopyInYGrad(int64_t absRowStart, int64_t colOffset, int64_t calcRow, int64_t calcCol)
{
    // 从 yGradGm_ 搬入 yGrad[absRowStart, colOffset..colOffset+calcCol] 到 yGradBuf_
    // yGrad 行步长 = dimN_（不是 2*dimN_，因为 yGrad shape 是 [M, N]）
    DataCopyPad(yGradLocal, yGradGm_[gmOffset], copyParams, padParams);
}
```

**原因**：反向计算需要 yGrad 数据在 UB 中。搬运模式与 CopyInSwiglu 类似，但只搬一份（不分左右半）。

---

**新增函数 `ComputeSwigluBackwardGradB`**：
```
grad_B = dy × A × sigmoid(A)
```

实现步骤（VEC_SCOPE regbase 编程）：
1. Load A → vregAct，Load dy → vregDy
2. Cast to fp32
3. negReg = -A
4. expReg = exp(-A)
5. addsReg = 1 + exp(-A)
6. siluReg = A / (1 + exp(-A))  // = A × sigmoid(A) = SiLU(A)
7. outFReg = dy × siluReg       // = dy × A × sigmoid(A)
8. Cast back to fp16/bf16，Store to outAddr

**原因**：grad_B 的计算只需要 A 和 dy，不需要 B。复用了正向 ComputeSwiglu 的 sigmoid 计算模式。

---

**新增函数 `ComputeSwigluBackwardGradA`**：
```
grad_A = dy × B × sigmoid(A) × (1 + A - A×sigmoid(A))
```

实现步骤：
1. Load A → vregAct，Load B → vregGate，Load dy → vregDy
2. Cast to fp32
3. 计算 sigmoid(A) = 1 / (1 + exp(-A))
4. tmpReg = 1 - sigmoid(A)
5. tmpReg = A × tmpReg           // A×(1-sigmoid)
6. tmpReg = 1 + tmpReg           // 1 + A×(1-sigmoid) = 1 + A - A×sigmoid
7. tmpReg = sigmoid × tmpReg     // sigmoid×(1+A-A×sigmoid) = swish_deriv
8. outFReg = dy × B
9. outFReg = outFReg × tmpReg    // dy × B × swish_deriv
10. Cast back，Store

**原因**：grad_A 需要 A、B、dy 三个输入。寄存器数量（13个 RegTensor）在硬件限制内。

---

**修改 Process 循环为两轮**：

```
原来（正向）：
  CopyIn x → ComputeSwiglu → FreeTensor → 量化 → CopyOut

改为（反向）：
  CopyInYGrad → CopyIn x →
  Round 1: ComputeSwigluBackwardGradB → 量化 → CopyOut xGrad2
  Round 2: ComputeSwigluBackwardGradA → FreeTensor → 量化 → CopyOut xGrad1
```

**关键设计决策**：
- `inQueue_.FreeTensor(xLocal)` 延迟到 Round 2 计算完之后，因为 grad_A 需要 A 和 B（都在 xLocal 中）
- 两轮量化代码完全复用正向的 ComputeScale + ComputeY1/Y2 + Interleave 逻辑
- yGrad 只搬一次（Round 1 和 Round 2 共用 yGradBuf_ 中的数据）

---

### 3.5 op_host/arch35/swiglu_backward_mx_quant_with_dual_axis_tiling_arch35.cpp

#### 3.5.1 Phase 1：接口适配

**修改方式**：新增 `INDEX_INPUT_Y_GRAD`，调整 `INDEX_INPUT_GROUP_INDEX`

```cpp
constexpr int64_t INDEX_INPUT_X = 0;
constexpr int64_t INDEX_INPUT_Y_GRAD = 1;      // 新增
constexpr int64_t INDEX_INPUT_GROUP_INDEX = 2;  // 从 1 改为 2
```

**原因**：y_grad 插入为第二个输入，group_index 顺延。

---

**修改方式**：`SetTilingData` 中新增 `yGradRowStride`

```cpp
tilingData_->yGradRowStride = tilingParams_.dimN;
```

**原因**：kernel 侧 CopyInYGrad 需要此参数计算 GM 偏移。

---

#### 3.5.2 Phase 2：UB 校验

**修改方式**：`ComputeTilingParams` 中 UB 校验新增 yGradBuf

```cpp
int64_t yGradUb = swigluUb;  // 新增：与 swigluBuf 同大小
int64_t allNeedUb = xUb + swigluUb + yGradUb + y1Ub + y2Ub + ...;
```

**原因**：确保 UB 空间能容纳新增的 yGradBuf。实测 allNeedUb ≈ 147KB < 192KB。

---

#### 3.5.3 GetPlatformInfo 改造

**修改方式**：优先从 compile info 获取硬件参数

```cpp
auto compileInfo = context_->GetCompileInfo<...CompileInfo>();
if (compileInfo != nullptr && compileInfo->coreNum > 0 && compileInfo->ubSize > 0) {
    // 从 compile info 获取（UT 环境）
} else {
    // 从 PlatformAscendC API 获取（真实硬件环境）
}
```

**原因**：UT 环境下 `PlatformAscendC` API 不可用，需要从 compile info 获取硬件参数以支持 UT 测试。

---

#### 3.5.4 CheckScaleShape 修正

**修改方式**：`CeilDiv(dimM, SPLIT_BLOCK_H)` → `dimM / SPLIT_BLOCK_H + 1`

**原因**：mxScale2 的 dim0 计算方式修正，确保 shape 校验与实际输出一致。

---

### 3.6 op_host/config/ascend950/swiglu_backward_mx_quant_with_dual_axis_binary.json

**修改方式**：每个 op_list 条目新增 `y_grad` 输入

**具体改动**（8 个条目都改）：
```json
{
  "name": "y_grad",
  "index": 1,
  "dtype": "float16",  // 与 x 一致
  "format": "ND",
  "paramType": "required",
  "shape": [-2]
}
```
- `group_index` 的 index 从 1 改为 2
- 输出 name 改为 `x_grad1`/`mxscale1`/`x_grad2`/`mxscale2`

**原因**：binary.json 定义了算子的输入输出接口，构建系统据此生成 kernel 函数签名。

---

### 3.7 tests/ut/op_host/arch35/test_..._tiling.cpp

**修改方式**：所有 test case 新增 yGrad 参数

**具体改动**：
- `ExecuteTestCase` 签名新增 `ge::DataType yGradDtype` 和 `gert::StorageShape yGradShape`
- `TilingContextFaker` 中 `NodeIoNum(1, 4)` → `NodeIoNum(2, 4)`
- `IrInstanceNum({1})` → `IrInstanceNum({1, 1})`
- `InputShapes({&xShape})` → `InputShapes({&xShape, &yGradShape})`
- 新增 `.NodeInputTd(1, yGradDtype, ge::FORMAT_ND, ge::FORMAT_ND)`
- 每个 test case 新增 `yGradShape = {{M, N/2}, {M, N/2}}`

**原因**：UT 需要模拟完整的算子输入，包括新增的 y_grad。

---

### 3.8 tests/ut/op_host/CMakeLists.txt

**修改方式**：添加子目录扫描

```cmake
file(GLOB CURRENT_SOURCE_DIRS LIST_DIRECTORIES true ${CMAKE_CURRENT_SOURCE_DIR}/*)
foreach(SUB_DIR ${CURRENT_SOURCE_DIRS})
    if(EXISTS "${SUB_DIR}/CMakeLists.txt")
        add_subdirectory(${SUB_DIR})
    endif()
endforeach()
```

**原因**：UT 文件在 `arch35/` 子目录下，需要递归扫描才能编译到。

---

### 3.9 op_host/CMakeLists.txt

**修改方式**：删除 `DISABLE_IN_OPP TRUE`

**原因**：反向算子需要正常编译出包，不应被禁用。

---

## 4. 待修复问题

### 4.1 CopyOut 函数需要拆分（严重）

**现状**：正向的 `CopyOut` 同时写 4 个输出（y1/y2/mxScale1/mxScale2）。反向两轮都调用同一个 `CopyOut`，导致：
- Round 1 错误地同时写了 xGrad1 和 xGrad2
- Round 2 再次覆盖，最终 xGrad2 的数据被 Round 2 的 grad_A 覆盖

**修复方案**：
- 方案 A：拆分为 `CopyOutXGrad1()` 和 `CopyOutXGrad2()`
- 方案 B：添加参数 `int round` 控制只写哪一组

### 4.2 缺少 yGrad shape 校验（中等）

**现状**：`CheckShape()` 中没有校验 y_grad 的 shape。

**修复方案**：在 `CheckShape()` 中新增：
```cpp
auto yGradShapePtr = context_->GetInputShape(INDEX_INPUT_Y_GRAD);
OP_CHECK_NULL_WITH_CONTEXT(context_, yGradShapePtr);
auto yGradShape = yGradShapePtr->GetStorageShape();
OP_CHECK_IF(yGradShape.GetDimNum() != DIGIT_TWO, ...);
OP_CHECK_IF(yGradShape.GetDim(0) != xShape.GetDim(0), ...);  // M 一致
OP_CHECK_IF(yGradShape.GetDim(1) != tilingParams_.dimN, ...); // N/2 一致
```

---

## 5. 设计决策总结

| 决策 | 选择 | 原因 |
|------|------|------|
| yGradBuf 是否开 double buffer | 否（TBuf） | MTE2 通道只有一个，CopyInYGrad 和计算串行，DB 无收益 |
| 是否减小 splitBlockH | 否（保持 64） | UB 空间充裕（147KB < 192KB），无需缩减基本块 |
| grad_A 和 grad_B 是否 concat 后统一量化 | 否，分别量化 | 输出接口定义为 xGrad1[M,N] 和 xGrad2[M,N]，各自独立量化 |
| 两轮是否共享 sigmoid 计算 | 否，各自独立计算 | VEC 计算极快（相比 MTE2），多算一次 sigmoid 开销可忽略；代码结构更清晰 |
| FreeTensor(xLocal) 时机 | Round 2 计算完之后 | grad_A 需要 A 和 B，都在 xLocal 中 |
| yGrad 搬运次数 | 每块只搬一次 | yGradBuf_ 在两轮之间不被覆盖，Round 1 和 Round 2 共用 |

---

## 6. 方案演进记录

### 6.1 初始方案（v1）：所有 Queue 开 DB=2 + yGradBuf_

**UB 计算**：
```
splitBlockH = 64, blockW = 256, dtypeSize = 2, DB = 2

inHalfSize = 256 × 64 = 16384

xUb      = 16384 × 2 × 2(DB) × 2(左右半) = 128KB
swigluUb = 16384 × 2 = 32KB
yGradUb  = 32KB
y1Ub     = 16384 × 2(DB) = 32KB
y2Ub     = 32KB
scale1Ub = 64 × 32 × 2(DB) = 4KB
scale2Ub = 256 × 2 × 2(DB) = 1KB
tmpScale1Ub = 2KB
tmpScale2Ub = 1KB

allNeedUb = 128 + 32 + 32 + 32 + 32 + 4 + 1 + 2 + 1 = 264KB
```

**问题**：264KB > 248KB（UB_SIZE = 253952B），**超出 16KB**！

UT `test_tiling_scale_alg_1` 会在 `ComputeTilingParams` 的 UB 校验处失败。

---

### 6.2 方案 v2：inQueue DB=1，outQueue DB=1

**思路**：所有 Queue 都改为 DB=1，彻底不开 double buffer。

**UB 计算**：
```
xUb      = 32KB × 2 × 1 = 64KB
swigluUb = 32KB
yGradUb  = 32KB
y1Ub     = 16KB
y2Ub     = 16KB
scale1Ub = 2KB
scale2Ub = 0.5KB
tmpScale1Ub = 2KB
tmpScale2Ub = 1KB

allNeedUb = 64 + 32 + 32 + 16 + 16 + 2 + 0.5 + 2 + 1 = 165.5KB < 248KB ✓
```

**分析**：
- 正向的 Process 循环是完全串行的（CopyIn → Compute → CopyOut），没有跨迭代流水
- 因此 inQueue 的 DB=2 在当前代码结构下**没有实际流水收益**
- 改为 DB=1 性能损失为零

**结论**：可行，但放弃了所有流水优化的可能性。

---

### 6.3 方案 v3（最终采用）：inQueue DB=1 + outQueue DB=2 + sigmoidBuf_

**优化点 1：outQueue 开 DB=2**

反向有两轮计算+量化+CopyOut。如果 outQueue 开 DB=2：
- Round 1 的 CopyOut（MTE3 通道）可以和 Round 2 的 Compute（VEC 通道）流水重叠
- 这是真正有收益的流水——两个不同硬件通道并行工作

inQueue 保持 DB=1 的原因：
- 每个迭代只 CopyIn 一次 x，没有跨迭代的 CopyIn/Compute 重叠机会
- 省下 64KB 给其他 buffer

**优化点 2：sigmoid 只算一次**

初始方案中 GradB 和 GradA 各自独立计算 sigmoid(A)（exp + div），重复了一次昂贵的超越函数。

优化后：
- 新增 `sigmoidBuf_`（32KB），GradB 中计算 sigmoid(A) 后存入（fp16 格式）
- GradA 直接从 sigmoidBuf_ load sigmoid(A)，cast to fp32 后使用
- 省掉一次 Muls + Exp + Adds + Div（4 条 VEC 指令 × 每个元素）
- GradA 的寄存器从 13 个减少到 11 个（去掉 negReg、expReg、addsReg）

**最终 UB 布局**：
```
xUb       = 32KB × 2 × 1(DB) = 64KB     (inQueue_, DB=1)
swigluUb  = 32KB                          (swigluBuf_, TBuf)
yGradUb   = 32KB                          (yGradBuf_, TBuf)
sigmoidUb = 32KB                          (sigmoidBuf_, TBuf, 新增)
y1Ub      = 16KB × 2(DB) = 32KB          (outQueue1_, DB=2)
y2Ub      = 32KB                          (outQueue2_, DB=2)
scale1Ub  = 2KB × 2(DB) = 4KB            (mxScaleQueue1_, DB=2)
scale2Ub  = 0.5KB × 2(DB) = 1KB          (mxScaleQueue2_, DB=2)
tmpScale1Ub = 2KB                          (mxScale1ReciprocalBuf_, TBuf)
tmpScale2Ub = 1KB                          (mxScale2ReciprocalBuf_, TBuf)

allNeedUb = 64 + 32 + 32 + 32 + 32 + 32 + 4 + 1 + 2 + 1 = 232KB < 248KB ✓
剩余空间 = 16KB（安全余量）
```

**性能对比**：

| 方案 | UB 占用 | 流水能力 | sigmoid 计算次数 | 评价 |
|------|---------|----------|-----------------|------|
| v1（全 DB=2） | 264KB ❌ | 理论最优 | 2次 | UB 超限，不可行 |
| v2（全 DB=1） | 165KB | 无流水 | 2次 | 可行但无优化 |
| v3（混合 DB） | 232KB ✓ | Round1 CopyOut ∥ Round2 Compute | 1次 | **最优平衡** |

---

### 6.4 被否决的替代方案

#### 方案 A：减小 splitBlockH 从 64 到 48

```
splitBlockH = 48, 全 DB=2:
allNeedUb ≈ 200KB < 248KB ✓
```

**否决原因**：
- 循环次数从 M/64 增加到 M/48（+33%），每次迭代的 CopyIn 次数增加
- MTE2 搬运次数增加导致总耗时增加
- 不如 v3 方案（保持 splitBlockH=64，只调整 DB 策略）

#### 方案 B：去掉 yGradBuf_，复用 inQueue_ 的 double buffer slot

**思路**：把 yGrad 也 EnQue 到 inQueue_（利用 DB=2 的两个 slot）

**否决原因**：
1. inQueue_ 每个 slot = 64KB（为 x 的左右半设计），yGrad 只需 32KB，浪费空间
2. 两次 EnQue 占满两个 slot 后，下一迭代的 CopyIn 必须等 FreeTensor，流水完全断裂
3. TQue 的 DeQue 是 FIFO，顺序约束导致 yGrad 必须先 Free，但 Round 2 还需要 dy
4. 实际上正向本身也没有利用 inQueue_ 的 DB 做跨迭代流水

#### 方案 C：复用 swigluBuf_ 存 yGrad

**思路**：CopyInYGrad 写入 swigluBuf_，省掉 yGradBuf_

**否决原因**：
- GradB 的输出也要写入 swigluBuf_（量化代码从 swigluBuf_ 读取）
- 如果 yGrad 在 swigluBuf_ 中，GradB 计算完后 dy 被覆盖
- Round 2 的 GradA 还需要 dy，无法复用

---

## 7. 当前代码状态总结

### 7.1 kernel 侧 buffer 配置

```cpp
constexpr int64_t DB_BUFFER = 1;      // inQueue 不开 DB
constexpr int64_t DB_OUT_BUFFER = 2;  // outQueue 开 DB=2

pipe_->InitBuffer(inQueue_, DB_BUFFER, inBufferSize * DIGIT_TWO);      // 64KB
pipe_->InitBuffer(swigluBuf_, inBufferSize);                            // 32KB
pipe_->InitBuffer(yGradBuf_, inBufferSize);                             // 32KB
pipe_->InitBuffer(sigmoidBuf_, inBufferSize);                           // 32KB
pipe_->InitBuffer(outQueue1_, DB_OUT_BUFFER, inHalfSize_);             // 32KB
pipe_->InitBuffer(outQueue2_, DB_OUT_BUFFER, inHalfSize_);             // 32KB
pipe_->InitBuffer(mxScaleQueue1_, DB_OUT_BUFFER, mxScale1BufferSize);  // 4KB
pipe_->InitBuffer(mxScaleQueue2_, DB_OUT_BUFFER, mxScale2BufferSize);  // 1KB
```

### 7.2 tiling 侧 UB 校验

```cpp
constexpr int64_t DB = 1;      // inQueue DB
constexpr int64_t DB_OUT = 2;  // outQueue DB

int64_t xUb      = swigluUb * DIGIT_TWO * DB;       // 64KB
int64_t yGradUb  = swigluUb;                         // 32KB
int64_t sigmoidUb = swigluUb;                        // 32KB
int64_t y1Ub     = inHalfSize * DB_OUT;              // 32KB
int64_t y2Ub     = y1Ub;                             // 32KB
int64_t scale1Ub = splitBlockH * BLOCK_SIZE * DB_OUT; // 4KB
int64_t scale2Ub = blockW * DIGIT_TWO * DB_OUT;      // 1KB
```

### 7.3 计算函数签名

```cpp
// GradB: 计算 sigmoid 并存入 sigmoidBuf_
void ComputeSwigluBackwardGradB(dataLen, blockCount, actAddr, dyAddr, outAddr, sigmoidOutAddr, alignDim1Out);

// GradA: 从 sigmoidBuf_ 读取 sigmoid，不重新计算
void ComputeSwigluBackwardGradA(dataLen, blockCount, actAddr, gateAddr, dyAddr, outAddr, sigmoidInAddr, alignDim1Out);
```

### 7.4 Process 循环数据流

```
每个基本块 [splitBlockH × blockW] = [64 × 256]:

1. CopyInYGrad → yGradBuf_ (32KB)
2. CopyInSwiglu → inQueue_ (64KB, 含 A[64×256] + B[64×256])
3. DeQue xLocal

Round 1 (grad_B → xGrad2):
4. ComputeSwigluBackwardGradB(A, dy) → swigluBuf_ + sigmoidBuf_
5. 量化 swigluBuf_ → outQueue1_(y1) + outQueue2_(y2) + mxScale
6. CopyOut → xGrad2_Gm + mxscale2_Gm

Round 2 (grad_A → xGrad1):
7. ComputeSwigluBackwardGradA(A, B, dy, sigmoid_from_buf) → swigluBuf_
8. FreeTensor(xLocal)
9. 量化 swigluBuf_ → outQueue1_(y1) + outQueue2_(y2) + mxScale
10. CopyOut → xGrad1_Gm + mxscale1_Gm

流水重叠: Step 6 的 MTE3 CopyOut 与 Step 7 的 VEC Compute 并行执行（outQueue DB=2）
```
