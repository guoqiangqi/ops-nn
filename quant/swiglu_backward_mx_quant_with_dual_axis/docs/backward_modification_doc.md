# SwigluBackwardMxQuantWithDualAxis 反向算子改造文档

## 1. 概述

本文档记录了将正向算子 `SwigluMxQuantWithDualAxis` 改造为反向算子 `SwigluBackwardMxQuantWithDualAxis` 的全部修改内容。

### 1.1 正向 vs 反向对比

| 项目 | 正向 | 反向 |
|------|------|------|
| 输入 | x[M, 2N] | x[M, 2N] + yGrad[M, N] |
| 计算 | y = SiLU(A) × B | grad_B = dy × A × sigmoid(A)<br>grad_A = dy × B × sigmoid(A) × (1+A-A×sigmoid(A)) |
| 量化输入 | y[M, N] | concat(gradA, gradB) = gradX[M, 2N]，统一做一次双轴量化 |
| 输出 | y1, mxscale1, y2, mxscale2 | y1_out, mxscale1_out, y2_out, mxscale2_out |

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
- 输出命名：`y1_out`、`mxscale1_out`、`y2_out`、`mxscale2_out`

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

**修改 Process 循环为单轮 + 条件分支**：

```
原来（正向）：
  CopyIn x → ComputeSwiglu → FreeTensor → 量化 → CopyOut

改为（反向）：
  dimN = 2N（x 的最后一维），列循环遍历 2N/blockW 次
  每次迭代：
    判断 colOffset < N → 算 gradA，否则 → 算 gradB
    CopyInYGrad(srcColOffset) → CopyIn x(srcColOffset) →
    ComputeSwigluBackwardGradA 或 GradB → FreeTensor → 量化 → CopyOut
```

**关键设计决策**：
- dimN = 2N（x 的最后一维），不是 N。量化输入是 concat(gradA, gradB) = [dimM, 2N]
- 列循环前半（colOffset < N）计算 gradA，后半计算 gradB
- CopyIn 使用 `srcColOffset = colOffset < N ? colOffset : colOffset - N` 来定位 x 和 yGrad 中的对应列
- 每次迭代只做一次量化+CopyOut（和正向完全一致）
- yGrad 只搬一次（每次迭代搬对应的 [64×256] 块）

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
- 输出 name：`y1_out`/`mxscale1_out`/`y2_out`/`mxscale2_out`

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

## 4. 已修复问题

### 4.1 CopyOut 问题（已解决）

**原问题**：两轮模式下 CopyOut 同时写 4 个输出，导致地址混乱。

**解决方式**：改为单轮模式。每次迭代只计算一个 grad（A 或 B），量化一次，CopyOut 一次。列循环前半写 gradA 的量化结果，后半写 gradB 的量化结果，最终在 GM 上形成 concat(gradA, gradB) 的布局。

### 4.2 yGrad shape 校验（已解决）

**解决方式**：在 `CheckShape()` 中新增完整的 yGrad 校验：
- 维度数与 x 一致
- 前 N-1 维逐维与 x 比较
- 最后一维 = x 最后一维 / 2

---

## 5. 设计决策总结

| 决策 | 选择 | 原因 |
|------|------|------|
| yGradBuf 是否开 double buffer | 否（TBuf） | MTE2 通道只有一个，CopyInYGrad 和计算串行，DB 无收益 |
| 是否减小 splitBlockH | 否（保持 64） | UB 空间充裕（147KB < 192KB），无需缩减基本块 |
| grad_A 和 grad_B 是否 concat 后统一量化 | 是，concat 后统一量化 | 输出 y1_out/y2_out shape = [dimM, 2N]，对 gradX[M,2N] 做一次双轴量化 |
| 两轮 vs 单轮 | 单轮 + 条件分支 | 列循环前半算 gradA，后半算 gradB，每次迭代只做一次量化+CopyOut |
| sigmoid 是否共享 | GradB 计算后存入 sigmoidBuf_，GradA 复用 | 省掉一次 exp+div，但注意前半和后半列块各自独立计算 sigmoid |
| FreeTensor(xLocal) 时机 | 每次迭代计算完后立即释放 | 单轮模式下不需要延迟释放 |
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
dimN_ = 2N（x 的最后一维），列循环遍历 dimN_/blockW 次
每个基本块 [splitBlockH × blockW] = [64 × 256]:

1. 判断 colOffset < halfDimN(=N) → isGradARegion
2. srcColOffset = isGradARegion ? colOffset : (colOffset - halfDimN)
3. CopyInYGrad(srcColOffset) → yGradBuf_ (32KB)
4. CopyInSwiglu(srcColOffset) → inQueue_ (64KB, 含 A[64×256] + B[64×256])
5. DeQue xLocal

6. if isGradARegion:
     ComputeSwigluBackwardGradA(A, B, dy, sigmoidAddr) → swigluBuf_
   else:
     ComputeSwigluBackwardGradB(A, dy, sigmoidAddr) → swigluBuf_

7. FreeTensor(xLocal)
8. 量化 swigluBuf_ → outQueue1_(y1) + outQueue2_(y2) + mxScale
9. CopyOut → y1_out_Gm[absRowStart, colOffset] + mxscale_Gm

注意: colOffset 是在 gradX[dimM, 2N] 中的实际列偏移，
      前半 [0, N) 对应 gradA 的量化结果，后半 [N, 2N) 对应 gradB 的量化结果
```

---

## 8. 评审接口对齐（已实施）

### 8.1 命名规范

框架要求 binary.json 中使用 snake_case，def.cpp 也统一为 snake_case。

| 位置 | 最终命名 |
|------|---------|
| 输入1 | `x` |
| 输入2 | `y_grad` |
| 输入3 | `group_index_optional` |
| 输出1 | `y1_out` |
| 输出2 | `mxscale1_out` |
| 输出3 | `y2_out` |
| 输出4 | `mxscale2_out` |
| 属性 | `activate_left`, `round_mode`, `scale_alg`, `dst_type`, `max_dtype_value` |

### 8.2 tiling 拦截收窄

- `dst_type`：仅支持 {36}（FLOAT8_E4M3FN）
- `scale_alg`：仅支持 {1}（cuBLAS）
- `max_dtype_value`：仅支持 0

### 8.3 输出 shape 修正

反向输出 y1_out/y2_out 的 shape = [dimM, 2N]（与 x 展平后一致），不是 [dimM, N]。

原因：gradA[M,N] 和 gradB[M,N] concat 回 gradX[M,2N] 后做一次双轴量化。

---

## 9. 多维泛化（已实施）

### 9.1 需求

支持 x 为 3-5 维输入（如 [B1, B2, M, 2N]），kernel 侧不改动，tiling 侧折叠前维。

### 9.2 方案：纯折叠

x 在 GM 中是连续存储的（def.cpp 中 `.AutoContiguous()`），所以 x[B1, B2, M, 2N] 在内存中等价于 [B1*B2*M, 2N]。tiling 侧只需计算 `dimM = 前N-1维乘积`，kernel 按 [dimM, dimN] 访问即可。

### 9.3 输入输出 shape 规则

| Tensor | 多维 shape | 折叠后等效 shape |
|--------|-----------|-----------------|
| x | [B1, B2, ..., M, 2N] | [G*M, 2N] 其中 G=B1*B2*... |
| yGrad | [B1, B2, ..., M, N] | [G*M, N]（前维同 x，尾轴=N） |
| y1_out | [G*M, 2N] | 展平为 2D |
| y2_out | [G*M, 2N] | 展平为 2D |

### 9.4 修改内容

**文件**: `op_host/arch35/swiglu_backward_mx_quant_with_dual_axis_tiling_arch35.cpp`

1. **CheckShape**：`dimNum == 2` → `2 <= dimNum <= 5`，y1 仍要求 2D
2. **CheckYShape**：`dimM = xShape.GetDim(0)` → `dimM = 前N-1维乘积`
3. **新增 yGrad shape 校验**：前维与 x 一致，尾轴 = lastDim/2
4. **SetTilingData**：`yGradRowStride = dimN / 2`（yGrad 行步长 = N）

**不需要修改的文件**：
- kernel（regbase.h）：只看 dimM/dimN，不关心原始维度数
- def.cpp：FORMAT_ND 已支持任意维度
- binary.json：shape=[-2] 已支持动态维度

### 9.5 为什么 kernel 不需要改

kernel 中 CopyIn 的 GM 偏移计算：
- x 的行步长 = `dimN_`（= 2N = x 的最后一维）→ 多维折叠后仍然正确
- yGrad 的行步长 = `dimN_ / 2`（= N = yGrad 的最后一维）→ 多维折叠后仍然正确

因为 `.AutoContiguous()` 保证了数据在 GM 中是按最后一维连续排列的，前面的维度只影响总行数（dimM），不影响行内布局。

---

## 10. 当前实施状态总结

| 阶段 | 内容 | 状态 |
|------|------|------|
| Phase 1 | 接口层改造（def/apt/tilingdata/regbase Init/binary.json） | ✅ 已完成 |
| Phase 2 | UB 空间分配（yGradBuf_ + sigmoidBuf_ + DB 策略） | ✅ 已完成 |
| Phase 3 | Kernel 计算逻辑（GradB/GradA + Process 单轮条件分支循环） | ✅ 已完成 |
| 评审对齐 | 命名 snake_case + tiling 拦截收窄 + 输出 shape=[dimM,2N] | ✅ 已完成 |
| 多维泛化 | tiling 侧折叠前维，支持 2-5D 输入 | ✅ 已完成 |
| UT 多维 case | 新增 3D/4D 输入的 test case | 🔲 待实施 |
