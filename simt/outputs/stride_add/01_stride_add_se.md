# AscendC SIMT 算子需求设计文档

## 文档信息

| 项目     | 内容        |
| -------- | ----------- |
| 算子名称 | stride_add  |
| 文档版本 | v2.1        |
| 创建日期 | 2026-06-09  |
| 芯片类型 | ascend950   |

---

## 1. 算子功能概述

### 1.1 功能描述与数学表达式

StrideAdd 是 Ascend NPU 侧用于 NC1HWC0/5HD 格式的局部逐元素加法算子。

输入 x1、x2 的物理 shape 分别为：
- x1: `[N, C1_x1, H, W, C0]`
- x2: `[N, C1_x2, H, W, C0]`

算子从 x1 的 C1 维 `x1_c1_offset` 位置、x2 的 C1 维 `x2_c1_offset` 位置开始，各取 `c1_len` 个 C1 块进行逐元素加法。

**元素级语义**：

```
y[n, c, h, w, c0] =
    x1[n, x1_c1_offset + c, h, w, c0]
  + x2[n, x2_c1_offset + c, h, w, c0]

其中 c = 0 ... c1_len - 1
```

**输出物理 shape（NC1HWC0）**：

```
y: [N, c1_len, H, W, C0]
```

若映射为逻辑 NCHW shape，则逻辑通道数：

```
C_logical = c1_len × C0
y_logical: [N, c1_len * C0, H, W]
```

> **关键区分**：本算子在 NC1HWC0 物理 5D shape 下操作。物理 shape 中 dim[1] = c1_len（C1 块数），而非逻辑 C 通道数。逻辑 NCHW shape 中 dim[1] = c1_len × C0。全文统一区分"NC1HWC0 物理 5D shape"和"逻辑 NCHW shape"，不混用。

> **C0 说明**：本算子当前实现按 C0=16 设计；C0 与微架构相关，不同芯片的 C0 值可能不同。以下文档中 C0 默认取 16。

### 1.2 计算逻辑说明

1. **偏移定位**：在 NC1HWC0 格式的线性存储中，每个输入张量的起始元素偏移计算为：
   - `x1_offset(batch) = x1_c1_offset × (H × W × C0) + batch × C1_x1 × (H × W × C0)`
   - `x2_offset(batch) = x2_c1_offset × (H × W × C0) + batch × C1_x2 × (H × W × C0)`
   
   完整元素级地址公式（element offset）：
   ```
   x1_idx = (((n * C1_x1 + (x1_c1_offset + c)) * H + h) * W + w) * C0 + c0
   x2_idx = (((n * C1_x2 + (x2_c1_offset + c)) * H + h) * W + w) * C0 + c0
   y_idx  = (((n * c1_len + c) * H + h) * W + w) * C0 + c0
   ```
   > 注：以上是 element offset；若用于 byte 地址，需再乘 sizeof(dtype)。

2. **切片提取**：从偏移位置开始，连续读取 `c1_len × H × W × C0` 个元素。每个 C1 块包含 H×W×C0 个元素，取出 c1_len 个 C1 块，对应逻辑通道数为 c1_len × C0。

3. **逐元素加法**：对提取的两段数据做 vec_add（支持 fp16/fp32/bf16）

4. **bfloat16 处理**：bf16 输入内部使用 fp32 中间计算（类型提升），输出转回 bf16。这是单次逐元素加法，不涉及累加器，类型提升的效果仅体现为计算过程的中间精度更高。

### 1.3 功能示例

```python
# 示例1：基本 stride_add 操作（NC1HWC0 物理 shape）
import numpy as np
# x1: (N=2, C1=4, H=1, W=1, C0=16) → 逻辑 C = 4*16 = 64
# x2: (N=2, C1=6, H=1, W=1, C0=16) → 逻辑 C = 6*16 = 96
x1 = np.random.randn(2, 4, 1, 1, 16).astype(np.float32)
x2 = np.random.randn(2, 6, 1, 1, 16).astype(np.float32)
# x1_c1_offset=1, x2_c1_offset=2, c1_len=2
# 从 x1 的 C1 维度第1块开始取2块: x1[:, 1:3, :, :, :]
# 从 x2 的 C1 维度第2块开始取2块: x2[:, 2:4, :, :, :]
y = stride_add(x1, x2, x1_c1_offset=1, x2_c1_offset=2, c1_len=2)
# y 物理 shape = (2, 2, 1, 1, 16), 逻辑 C = 2*16 = 32
```

```python
# 示例2：torch.add 非连续路径可能调用 StrideAdd（伪代码示意）
# 注意：仅在特定 torch_npu/op-plugin 版本、特定 5D/format/shape/offset 条件满足时，
# add 的 NPU 路径可能调用 StrideAdd，并非所有 torch.add 非连续场景都会触发。
# 以下仅为伪代码示意，不作为确定触发示例。
import torch
import torch_npu  # 假设已安装特定版本
x = torch.randn(2, 64, 8, 8).npu()  # 逻辑 shape (N, C, H, W)
x_slice = x[:, :32, :, :]           # 切片后变为非连续
# 在特定条件下，torch.add(x_slice, x_slice) 可能走 StrideAdd 路径
# 但具体触发条件取决于 torch_npu/op-plugin 版本和内部判断逻辑
```

### 1.4 边界条件处理

| 条件                                      | 处理方式                                                               |
| ----------------------------------------- | ---------------------------------------------------------------------- |
| x1_c1_offset + c1_len > C1_x1            | 参数校验：c1_len 必须 ≤ (C1_x1 - x1_c1_offset)，否则运行时报错       |
| x2_c1_offset + c1_len > C1_x2            | 参数校验：c1_len 必须 ≤ (C1_x2 - x2_c1_offset)，否则运行时报错       |
| x1_c1_offset < 0 或 x2_c1_offset < 0     | 参数校验：offset 必须 ≥ 0（Int 类型本身允许负数，需显式校验）         |
| c1_len = 0                                | 暂不支持（是否支持0长度输出需以 runtime/op_proto/kernel 实测为准，当前暂不支持 c1_len=0） |
| 空 tensor（N/H/W 维度为0）                 | 支持：当 total_count = N × c1_len × H × W × C0 = 0 时，Host tiling 阶段设置 needCoreNum=1、perCoreElements=0，Device kernel 内 fast return（不执行计算循环，输出为空张量） |
| NaN 输入                                   | NaN → NaN（NaN 参与加法，结果为 NaN）                                 |
| +Inf + -Inf                               | NaN（遵循 IEEE 754）                                                  |
| Inf 与有限值相加                           | Inf（遵循 IEEE 754）                                                  |
| x1 与 x2 dtype 不一致                     | 不支持，根据 API 语义和实现约束，x1、x2、y dtype 必须一致              |

### 1.5 应用场景

StrideAdd 主要用于以下场景：
1. **NC1HWC0 格式通道切片加法**：对 5D 张量的特定 C1 通道范围做加法运算，无需先切片再 add
2. **非连续 5D 张量加法优化**：在特定 torch_npu/op-plugin 版本和条件满足时，`torch.add` 的 NPU 路径可能调用 StrideAdd，避免额外的 contiguous() 拷贝和格式转换开销
3. **5HD 格式直接计算**：在昇腾芯片的 NC1HWC0 格式下直接进行 stride-based 加法，减少数据搬运

---

## 2. 输入输出规格

### 2.1 典型网络用例

> 注：以下用例为人为构造的覆盖用例，并非从真实网络 profiling 提取。

| 用例名           | x1 物理 shape/dtype (NC1HWC0) | x2 物理 shape/dtype (NC1HWC0) | y 物理 shape/dtype (NC1HWC0)  | 属性值                                 | 用例类型        |
| ---------------- | ----------------------------- | ----------------------------- | ----------------------------- | -------------------------------------- | --------------- |
| 小 shape 覆盖    | (1,4,7,7,16) float16         | (1,4,7,7,16) float16         | (1,2,7,7,16) float16         | x1_c1_offset=1, x2_c1_offset=0, c1_len=2 | 构造用例       |
| N/C1 覆盖      | (8,8,7,7,16) float32         | (8,12,7,7,16) float32        | (8,4,7,7,16) float32         | x1_c1_offset=2, x2_c1_offset=4, c1_len=4 | 构造用例       |
| 大 shape 覆盖    | (2,4,56,56,16) float16       | (2,4,56,56,16) float16       | (2,2,56,56,16) float16       | x1_c1_offset=0, x2_c1_offset=0, c1_len=2 | 构造用例       |

> 注：NC1HWC0 物理 shape 下 dim[1] 为 C1（通道块数），dim[4] = C0 = 16。逻辑 NCHW shape 中 dim[1] = C1 × C0。

### 2.2 完整输入规格

| 输入名 | Shape (NC1HWC0 物理 5D) | Dtype                    | Layout   | 说明                                          |
| ------ | ----------------------- | ------------------------ | -------- | --------------------------------------------- |
| x1     | (N, C1_x1, H, W, C0)   | float16 / float32 / bfloat16 | NC1HWC0 | 第一个输入张量，C1_x1 为 C1 通道块数，C0 与微架构相关（当前为16） |
| x2     | (N, C1_x2, H, W, C0)   | float16 / float32 / bfloat16 | NC1HWC0 | 第二个输入张量，C1_x2 可与 x1 不同，dtype 必须与 x1 一致 |

> **约束**：x1 和 x2 的 N、H、W、C0 维度必须相同；C1 维度可以不同（但 c1_len + offset 不能超过各自的 C1）；根据 API 语义和实现约束，x1、x2、y 的 dtype 必须一致。

### 2.3 完整输出规格

| 输出名 | Shape (NC1HWC0 物理 5D) | Dtype                    | Layout   | 说明                                    |
| ------ | ----------------------- | ------------------------ | -------- | --------------------------------------- |
| y      | (N, c1_len, H, W, C0)  | float16 / float32 / bfloat16 | NC1HWC0 | 输出张量，dtype 与 x1 一致，dim[1] = c1_len（C1 块数） |

> **关键说明**：
> - NC1HWC0 物理 5D shape 下，y.shape[1] = c1_len（是 C1 块数，不是逻辑 C 通道数）。
> - 逻辑 NCHW shape 下，y_logical.shape = [N, c1_len × C0, H, W]，逻辑 C = c1_len × 16。
> - 在 PyTorch/op-plugin 适配层，Python 暴露的 base shape 按逻辑 NCHW 表示，因此存在 `output_size[1] = c1_len × C0` 的逻辑 shape 推导。但 SIMT kernel 和 NC1HWC0 物理 5D 规格中，输出 dim[1] 必须为 c1_len。

### 2.4 算子属性

| 属性名        | 类型 | 取值范围               | 默认值 | 说明                                              |
| ------------- | ---- | ---------------------- | ------ | ------------------------------------------------- |
| x1_c1_offset  | Int  | [0, C1_x1 - c1_len]   | 无（必选） | x1 在 C1 维度的偏移（单位：C1 块），必须 ≥ 0    |
| x2_c1_offset  | Int  | [0, C1_x2 - c1_len]   | 无（必选） | x2 在 C1 维度的偏移（单位：C1 块），必须 ≥ 0    |
| c1_len        | Int  | [1, min(C1_x1-x1_c1_offset, C1_x2-x2_c1_offset)] | 无（必选） | 输出 y 的 C1 维度长度（单位：C1 块） |

> **约束**：
> - c1_len 必须 ≤ (C1_x1 - x1_c1_offset) 且 ≤ (C1_x2 - x2_c1_offset)，否则运行时报错。
> - x1_c1_offset ≥ 0, x2_c1_offset ≥ 0（Int 类型本身允许负数，必须显式校验）。
> - c1_len > 0（暂不支持 c1_len=0）。
> - 属性单位均为 C1 块数，不是 C0 块数。每个 C1 块包含 H×W×C0 个元素。

---

## 3. 竞品实现分析（框架等价实现与适配路径） ⭐

> 详细分析见独立文档：
>
> - 竞品源码解析：`01_stride_add_competitor_analysis.md`

### 3.1 竞品源码位置

| 框架       | 源码链接                                                                                      |
| ---------- | --------------------------------------------------------------------------------------------- |
| PyTorch    | 无直接对应算子；torch.add 在特定条件下通过 op-plugin 调用 StrideAdd：https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/TensorMath.cpp |
| TensorFlow | 无对应算子                                                                                    |

> StrideAdd 是昇腾特有内部算子，PyTorch 标准接口中没有 `torch.stride_add`。最接近的是 `torch.add`，其在特定 torch_npu/op-plugin 版本和条件满足时（非连续 5D 张量、5D match 条件、相同 shape 等）可能走 StrideAdd 路径。op-plugin 提供 `torch.npu_stride_add` 扩展接口。

### 3.2 调用链摘要

> 以下为竞品调用链的摘要，完整逐层分析见 `01_stride_add_competitor_analysis.md`。

```mermaid
graph TD
    L1["L1: torch.add dispatch<br/>aten/src/ATen/native/TensorMath.cpp"]
    L2["L2: op-plugin AddKernelNpu<br/>op_plugin/ops/aclops/AddKernelNpu.cpp"]
    L3["L3: torch.npu_stride_add<br/>op_plugin/ops/aclops/StrideAddKernelNpu.cpp"]
    L1 --> L2 --> L3
```

| 层级              | 函数名           | 文件路径                                  | 关键逻辑                                         |
| ----------------- | ---------------- | ----------------------------------------- | ------------------------------------------------ |
| 1. torch.add      | add.Tensor       | aten/src/ATen/native/TensorMath.cpp      | 标准逐元素加法，特定条件下 NPU 路径可能走 StrideAdd |
| 2. op-plugin      | add (NPU路径)    | op_plugin/ops/aclops/AddKernelNpu.cpp    | 特定条件下（非连续5D + 5d_match + same_size）→ 调用 npu_stride_add |
| 3. npu_stride_add | npu_stride_add   | op_plugin/ops/aclops/StrideAddKernelNpu.cpp | OpCommand 调用 REG_OP(StrideAdd)               |

### 3.3 关键实现细节

> **注意**：StrideAdd 是昇腾内部算子，无独立 CUDA 实现。以下分析基于 op-plugin 中 `torch.add` → StrideAdd 的转换路径。

#### 关键调用入口

```cpp
// torch.add 在特定条件下的 StrideAdd 路径入口（伪代码示意）
// 文件：op-plugin/op_plugin/ops/aclops/AddKernelNpu.cpp
// 注意：仅在特定 torch_npu/op-plugin 版本和条件满足时才走此路径
if ((!(self.is_contiguous() && other.is_contiguous())) &&
    (npu_utils::check_5d_5d_match(self) || npu_utils::check_5d_5d_match(other)) && check_size(self, other)) {
    int64_t c0_len = 16;
    at::Scalar self_c1_offset(self.storage_offset() / (self.size(2) * self.size(3) * c0_len));
    at::Scalar other_c1_offset(other.storage_offset() / (other.size(2) * other.size(3) * c0_len));
    at::Scalar stride_len(self.size(1) / c0_len);
    at::Tensor result = acl_op::npu_stride_add(self_use, other_use, self_c1_offset, other_c1_offset, stride_len);
    return result;
}
```

#### 关键函数实现

```cpp
// torch.npu_stride_add 的核心实现
// 文件：op-plugin/op_plugin/ops/aclops/StrideAddKernelNpu.cpp
at::Tensor npu_stride_add(
    const at::Tensor& self, const at::Tensor& other,
    const c10::Scalar& offset1, const c10::Scalar& offset2, const c10::Scalar& c1_len)
{
    auto output_size = op_infer::infersize_stride_add(self.sizes(), other.sizes());
    output_size[1] = c1_len.toInt() * 16;  // 输出逻辑 C 维度 = c1_len * C0
    // 注：此代码从逻辑 NCHW 视角操作，output_size[1] 是逻辑 NCHW shape 的 dim[1]
    // NC1HWC0 物理 shape 下 dim[1] 应为 c1_len（C1块数），而非 c1_len * 16
    at::Tensor result = npu_preparation::apply_tensor(self, output_size);
    stride_add_out_npu_nocheck(result, self, other, offset1, offset2, c1_len);
    return result;
}
```

> ⚠️ **重要说明**：op-plugin 中 `output_size[1] = c1_len.toInt() * 16` 是从逻辑 NCHW 视角计算的。op-plugin 操作的是逻辑 NCHW shape（NPU 张量在 Python 层面暴露的 shape 是逻辑 NCHW），而非 NC1HWC0 物理 5D shape。在 NC1HWC0 物理 shape 下，dim[1] 应为 c1_len（C1块数）。

#### 3.3.1 Tiling 切分策略（Host 侧）

| 检查项                             | 竞品实现（Ascend TBE）                                               |
| ---------------------------------- | -------------------------------------------------------------------- |
| 数据如何分块？                     | TBE 旧版按 N 维度（batch）分配到不同 AI Core；SIMT 新版建议优先按 total elements/block 粒度切分，N 维分核仅作为特殊优化分支 |
| 切分维度与粒度？                   | TBE 旧版按 N 维度切分，每个 batch 内按 UB 容量分 loop；SIMT 新版建议更灵活的 element 级切分 |
| 是否使用 shared memory？           | 使用 UB（Unified Buffer），fp16/fp32 时 3 等分分配给 x1/x2/y；bf16 时 4 等分（含 tmp_bf16_ub） |
| 空 tensor（shape 含0维）如何切分？ | 未显式处理空 tensor                                                  |

#### 3.3.2 Kernel 计算策略（Device 侧）

| 检查项                                     | 竞品实现（Ascend TBE）                                      |
| ------------------------------------------ | ----------------------------------------------------------- |
| 是否需要 workspace/临时显存？              | 需要 UB 缓冲区：fp16/fp32 时 x1_ub + x2_ub + y_ub；bf16 时额外需 tmp_bf16_ub。aclnn 外部 workspace 预计为 0（StrideAdd 是简单逐元素算子，UB 是 kernel 内部 on-chip buffer，workspaceSize 是 host 侧外部 workspace） |
| 是否使用其他特殊接口？                     | bf16 使用 vconv 进行 bf16↔fp32 格式转换                     |
| 支持哪些场景，哪些会明确报错？             | 仅支持 NC1HWC0 格式 5D 张量；c1_len 超范围报错；C0 != 16 报错 |
| 都有哪些分支，是单kernel实现还是多kernel？ | 单 kernel 实现，按 batch 和 UB 循环展开                    |
| 当前接口支持哪些数据类型？                 | float16、float32、bfloat16                                  |
| 计算过程是否为确定性？                     | 确定性（逐元素加法，无并行累加冲突）                        |
| 空 tensor 如何处理？是否支持？             | 支持：当 total_count=0 时 Host tiling 设置 needCoreNum=1/perCoreElements=0，Device kernel fast return |
| 边界值如何处理？                           | NaN→NaN，+Inf + -Inf → NaN，Inf + 有限值 → Inf（遵循 IEEE 754） |

#### 3.3.3 累加方式

| 检查项                           | 竞品实现       |
| -------------------------------- | -------------- |
| 是否使用 atomicAdd？             | 不使用         |
| 累加操作是否支持 deterministic？ | 确定性         |
| 累加的顺序是否固定？             | 固定（逐元素） |

#### 3.3.4 索引处理

| 检查项             | 竞品实现                                               |
| ------------------ | ------------------------------------------------------ |
| 是否检查索引越界？ | 隐式检查：c1_len 必须 ≤ (C1 - offset)，否则报错       |
| 越界索引如何处理？ | 运行时报错                                             |
| 负索引如何处理？   | Int 类型本身允许负数，必须显式校验 offset ≥ 0；当前实现无负偏移语义 |

#### 3.3.5 特殊值处理

##### 单元素特殊值 I/O 映射

| 输入值   | 输出值     | 说明                     |
| -------- | ---------- | ------------------------ |
| `+inf` | `+inf`   | inf + inf = inf          |
| `-inf` | `-inf`   | -inf + -inf = -inf       |
| `nan`  | `nan`    | NaN 参与计算结果均为 NaN |

> 不强制验收 signed zero（-0.0）的 I/O 映射。特殊值验收强制项仅：NaN 传播、+Inf + -Inf = NaN、Inf 与有限值相加保持 Inf。

##### 组合场景特殊值 I/O 映射（二元算子）

| 输入1    | 输入2    | 输出值     | 说明                   |
| -------- | -------- | ---------- | ---------------------- |
| `+inf` | `+inf` | `+inf`   | inf + inf = inf        |
| `+inf` | `-inf` | `nan`    | inf + (-inf) = nan     |
| `+inf` | `0.0`  | `+inf`   | inf + 0 = inf          |
| `nan`  | 任意值   | `nan`    | NaN 参与计算结果为 NaN |
| `+inf` | `-1.0` | `+inf`   | inf + (-1) = inf       |

##### 其他特殊处理

| 检查项                       | 竞品实现                                       |
| ---------------------------- | ---------------------------------------------- |
| 是否有特殊的 padding 处理？  | 无（NC1HWC0 格式自带 C0 padding）             |
| 是否有 clamp/saturate 逻辑？ | 无                                             |

#### 3.3.6 精度相关

| 检查项                                  | 竞品实现（Ascend TBE）                                      |
| --------------------------------------- | ----------------------------------------------------------- |
| 是否使用高精度中间变量？                | bf16 输入转为 fp32 计算，fp16/fp32 直接计算                 |
| 计算低精度tensor时是否做了类型提升？    | bf16 → fp32 提升（类型提升），fp16 不提升                  |
| float16 和 float32 的计算路径是否不同？ | 计算路径相同（vec_add），仅 dtype 和 UB 分配策略不同       |
| 是否有精度补偿逻辑？                    | bf16 使用 fp32 中间计算后转回 bf16（round 模式）           |

---

## 4. Ascend 已有实现分析

> 详细分析见独立文档：
>
> - Ascend 实现解析：`01_stride_add_ascend_analysis.md`

### 4.1 交付件覆盖总览

| 序号 | 交付件类型                | 状态 | 路径                                                                  | 一句话说明                                         |
|------|---------------------------|------|-----------------------------------------------------------------------|----------------------------------------------------|
| 1    | 算子原型（REG_OP）        | ✅  | canndev/ops/built-in/op_proto/inc/elewise_calculation_ops.h           | 注册 StrideAdd，声明 x1/x2/y 及 3 个 Int 属性     |
| 2    | OpDef                     | ❌  | —                                                                     | 未找到独立 OpDef 文件（含在聚合头文件中）          |
| 3    | 信息库（binary_config）   | ✅  | canndev/ops/built-in/kernel/binary_config/ascend910/StrideAdd/stride_add.json | 配置 fp16/fp32 的 dtype/format 与二进制映射（不含 bf16） |
| 4    | aclnn 接口                | ✅ (SIMT新增) | ops-math 自定义                                       | SIMT 开发新增 aclnnStrideAdd 接口（ACLNNTYPE aclnn），对外暴露标准 aclnn API，支持新式适配    |
| 5    | Shape/Dtype 推导          | ✅  | canndev/ops/built-in/op_proto/runtime/stride_add.cc                   | InferShape 中 dim[1] = c1_len × 16（PyTorch/op-plugin 逻辑 shape 适配层口径），dtype 与 x1 一致 |
| 6    | Tiling                    | ✅  | canndev/ops/built-in/op_tiling/runtime/stride_add.cc + stride_add.h   | TBE 版按 N 维度切分 AI Core，传递完整 5D shape + 属性 |
| 7    | Kernel                    | ✅  | canndev/ops/built-in/tbe/impl/stride_add.py + dynamic/stride_add.py   | TBE/TIK 实现，vec_add + bfloat16 转换              |
| 8    | TF 适配（tf_plugin）      | ❌  | —                                                                     | 无 TF 适配                                         |
| 9    | PyTorch 适配（op-plugin） | ✅  | op-plugin/op_plugin/ops/aclops/StrideAddKernelNpu.cpp                 | aclops 旧式适配，OpCommand 调用                    |

### 4.2 Ascend 调用链摘要

#### PyTorch 适配链路

```mermaid
graph TD
    P1["1. pytorch dispatch<br/>torch_npu/csrc/aten/npu_native_functions.yaml"]
    P2["2. op-plugin aclops<br/>op_plugin/ops/aclops/StrideAddKernelNpu.cpp"]
    P3["3. canndev REG_OP<br/>ops/built-in/op_proto/inc/elewise_calculation_ops.h"]
    P4["4. canndev tbe kernel<br/>ops/built-in/tbe/impl/stride_add.py"]
    P1 --> P2 --> P3 --> P4
```

| 层级 | 仓库名      | 函数/接口          | 文件路径                                                | 关键逻辑                               |
| ---- | ----------- | ------------------ | ------------------------------------------------------- | -------------------------------------- |
| 1    | pytorch     | npu_stride_add     | torch_npu/csrc/aten/npu_native_functions.yaml          | NPU 扩展算子注册                       |
| 2    | op-plugin   | npu_stride_add     | op_plugin/ops/aclops/StrideAddKernelNpu.cpp            | OpCommand 调用 REG_OP(StrideAdd)       |
| 3    | canndev     | REG_OP(StrideAdd)  | ops/built-in/op_proto/inc/elewise_calculation_ops.h    | 原型定义，输入/输出/属性声明            |
| 4    | canndev     | stride_add TBE     | ops/built-in/tbe/impl/stride_add.py                    | vec_add 计算，按 batch 分 AI Core      |

#### TensorFlow 适配链路

无 TensorFlow 适配链路。

### 4.3 与竞品实现的关键差异

| 差异维度       | 竞品实现（torch.add）                  | Ascend 实现（StrideAdd）                 | 影响分析                                     |
| -------------- | -------------------------------------- | ---------------------------------------- | -------------------------------------------- |
| 算子定位       | 通用逐元素加法，支持任意 shape 和广播  | 专用 NC1HWC0 stride 加法，不支持广播     | StrideAdd 是 Ascend 对特定条件下非连续 add 的优化路径 |
| 数据格式       | ND 格式，任意维度                      | 仅 NC1HWC0 5D 格式                       | SIMT 开发必须支持 NC1HWC0 格式               |
| 输出 C 维度    | 由输入 shape 和广播规则决定            | 由 c1_len 属性显式控制                   | NC1HWC0 物理 shape dim[1] = c1_len（C1块数），逻辑 NCHW dim[1] = c1_len × C0 |
| bf16 精度策略  | torch.add bf16 直接计算                | bf16 输入内部使用 fp32 中间计算（类型提升），输出转回 bf16 | SIMT 实现需保留此类型提升策略；单次逐元素加法，不做"精度优于直接bf16"的断言 |
| 适配路径       | 标准 PyTorch dispatch                  | 旧式 aclops OpCommand（无 aclnn）        | SIMT 开发已设计 aclnn 接口（aclnnStrideAdd），ACLNNTYPE aclnn 对外暴露    |
| 分核策略       | —                                      | TBE 旧版按 N 维度分核；SIMT 新版建议优先按 total elements/block 粒度切分 | SIMT 实现不应被 TBE 的"按N分核"策略限制 |

---

## 5. 算子原型定义 ⭐

### 5.1 原型来源

| 项目         | 内容                                                       |
| ------------ | ---------------------------------------------------------- |
| 原型来源     | canndev 已有原型（从 Ascend 链路提取）                     |
| 原型文件路径 | canndev/ops/built-in/op_proto/inc/elewise_calculation_ops.h |
| 注册算子名   | StrideAdd（与规范化算子名 stride_add 转换的 PascalCase 一致） |
| Ascend 原始注册名 | StrideAdd（与规范名一致，无差异）                    |

### 5.2 REG_OP 定义

```cpp
REG_OP(StrideAdd)
    .INPUT(x1, TensorType({ DT_FLOAT, DT_FLOAT16, DT_BF16 }))
    .INPUT(x2, TensorType({ DT_FLOAT, DT_FLOAT16, DT_BF16 }))
    .OUTPUT(y, TensorType({ DT_FLOAT, DT_FLOAT16, DT_BF16 }))
    .REQUIRED_ATTR(x1_c1_offset, Int)
    .REQUIRED_ATTR(x2_c1_offset, Int)
    .REQUIRED_ATTR(c1_len, Int)
    .OP_END_FACTORY_REG(StrideAdd)
```

> **说明**：REG_OP 中 x1、x2、y 三者允许的 dtype 集合相同（DT_FLOAT, DT_FLOAT16, DT_BF16）。根据 API 语义和实现约束，x1、x2、y 的 dtype 必须一致（不支持跨 dtype 计算），REG_OP 的 TensorType 约束表达了三者共享同一类型集合，但 dtype 一致性约束需在 kernel 实现中显式保证。

### 5.3 实现约束

| 约束项                             | 竞品实现（torch.add）           | 本算子实现策略            |
| ---------------------------------- | -------------------------------- | ------------------------- |
| 是否支持空 tensor（shape 含0维）？ | 支持：total_count=0 时 Host tiling fast return，Device kernel 不执行计算循环 | 由 N/H/W=0 自然推导输出为空 |
| 是否支持非连续 tensor？            | 支持（StrideAdd 即为此设计）    | 支持（核心功能）          |
| 确定性保证                         | 确定性                           | 确定性                    |
| 数据格式                           | 仅 NC1HWC0                      | 仅 NC1HWC0               |
| x1/x2/y dtype 必须一致             | torch.add 支持跨 dtype          | 根据 API 语义和实现约束，dtype 必须一致 |
| c1_len > 0                         | —                                | c1_len 必须 > 0（暂不支持0） |
| offset 必须 ≥ 0                    | —                                | x1_c1_offset ≥ 0, x2_c1_offset ≥ 0（显式校验） |

### 5.4 输出 Shape 推导规则

**推导逻辑说明**：

输出 y 的 NC1HWC0 物理 shape 与 x1 的物理 shape 基本一致，仅 C1 维度（dim[1]）由 c1_len 属性决定：
- NC1HWC0 物理 5D shape：y.shape = [N, c1_len, H, W, C0]，dim[1] = c1_len（C1 块数）
- 逻辑 NCHW shape：y_logical.shape = [N, c1_len × C0, H, W]，逻辑 C = c1_len × 16

> **与 runtime InferShape 的关系**：Ascend runtime2.0 InferShape 中 `output_size[1] = c1_len × C0_LEN = c1_len × 16`，这是 PyTorch/op-plugin 逻辑 shape 适配层口径（对应的是逻辑 NCHW shape 的 dim[1]），而非 NC1HWC0 物理 5D shape 的 dim[1]。SIMT kernel 和 NC1HWC0 物理 5D 规格中，输出 dim[1] 必须为 c1_len。

**推导伪代码**：

```
# NC1HWC0 物理 5D shape
y.shape = copy(x1.shape)
y.shape[1] = c1_len  # C1 维度 = c1_len 个 C1 块，不是逻辑 C 通道数

# 逻辑 NCHW shape
y_logical.shape = [N, c1_len * C0, H, W]  # 逻辑 C = c1_len × 16
```

### 5.5 输出 Dtype 推导规则

| 条件                    | 输出 Dtype | 说明                     |
| ----------------------- | ---------- | ------------------------ |
| x1.dtype = float16      | float16    | 与 x1 dtype 一致         |
| x1.dtype = float32      | float32    | 与 x1 dtype 一致         |
| x1.dtype = bfloat16     | bfloat16   | 与 x1 dtype 一致         |

**推导伪代码**：

```
y.dtype = x1.dtype
# x1、x2、y dtype 必须一致
```

### 5.6 aclnn 接口定义 ⭐

#### 接口来源

| 项目         | 内容                                                     |
| ------------ | -------------------------------------------------------- |
| 接口来源     | SIMT 新增自定义（Ascend 原无 aclnn 接口，现已通过 ACLNNTYPE aclnn 对外暴露） |
| 接口文件路径 | 编译时自动生成（autogen/aclnn_stride_add.h/cpp）                             |

> 当前 Ascend 使用旧式 aclops（OpCommand）路径调用 StrideAdd，原无 aclnn 接口。SIMT 开发已新增 aclnnStrideAdd 接口（ACLNNTYPE aclnn），对外暴露标准 aclnn API，支持新式适配。

#### GetWorkspaceSize 接口签名

```cpp
aclnnStatus aclnnStrideAddGetWorkspaceSize(
    const aclTensor* x1,
    const aclTensor* x2,
    int64_t x1C1Offset,
    int64_t x2C1Offset,
    int64_t c1Len,
    const aclTensor* out,
    uint64_t* workspaceSize,
    aclOpExecutor** executor
);
```

#### Execute 接口签名

```cpp
aclnnStatus aclnnStrideAdd(
    void* workspace,
    uint64_t workspaceSize,
    aclOpExecutor* executor,
    const aclrtStream stream
);
```

#### 参数说明

| 参数名        | 类型             | 方向 | 说明                                              |
| ------------- | ---------------- | ---- | ------------------------------------------------- |
| x1            | const aclTensor* | in   | 第一个输入张量，NC1HWC0 格式                       |
| x2            | const aclTensor* | in   | 第二个输入张量，NC1HWC0 格式，dtype 与 x1 一致     |
| x1C1Offset    | int64_t          | in   | x1 在 C1 维度的偏移（单位：C1 块，必须 ≥ 0） |
| x2C1Offset    | int64_t          | in   | x2 在 C1 维度的偏移（单位：C1 块，必须 ≥ 0） |
| c1Len          | int64_t          | in   | 输出 y 的 C1 维度长度（单位：C1 块，必须 > 0） |
| out            | const aclTensor* | out  | 输出张量，NC1HWC0 格式，dtype 与 x1 一致           |
| workspaceSize | uint64_t*        | out  | 外部 workspace 大小（StrideAdd 为简单逐元素算子，预计为 0；UB 是 kernel 内部 on-chip buffer，与 workspaceSize 是不同的概念） |
| executor      | aclOpExecutor**  | out  | op 执行器                                         |

> **参数顺序说明**：aclnn 接口参数顺序采用"inputs → attrs → output → workspace/executor"，属性参数为 int64_t（非 aclScalar*，因为 REG_OP 中 x1_c1_offset/x2_c1_offset/c1_len 为 REQUIRED_ATTR Int 类型，autogen 自动映射为 int64_t）。与 REG_OP 的声明顺序（INPUT → OUTPUT → ATTR）不完全一致；最终以 autogen 生成的 aclnn_stride_add.h 为准。

#### Inplace 接口

StrideAdd 无 inplace 接口（输出 shape 与输入不同，无法 inplace）。

### 5.7 数据类型组合 ⭐

#### 数据类型组合来源

| 项目         | 内容                                                                   |
| ------------ | ---------------------------------------------------------------------- |
| 组合来源     | REG_OP TensorType 推导 + 动态版 TBE 实现确认（binary_config 旧版不含 bf16） |
| 组合文件路径 | canndev/ops/built-in/kernel/binary_config/ascend910/StrideAdd/stride_add.json（仅 fp16/fp32） |

#### 数据类型组合表格

| # | x1 dtype | x2 dtype | y dtype | 说明                                           |
| - | -------- | -------- | ------- | ---------------------------------------------- |
| 1 | float16  | float16  | float16 | fp16 直接计算，vec_add                          |
| 2 | float32  | float32  | float32 | fp32 直接计算，vec_add                          |
| 3 | bfloat16 | bfloat16 | bfloat16 | bf16 输入 → fp32 中间计算（类型提升）→ bf16 输出 |

> **注意**：
> - 根据 API 语义和实现约束，x1 和 x2 的 dtype 必须一致，不支持跨类型计算（如 fp16 + fp32）。REG_OP 的 TensorType 约束表明三个输入输出共享同一类型集合，dtype 一致性需在 kernel 实现中显式保证。
> - **bf16 类型提升**：根据动态版 TBE 实现分析，bfloat16 输入先转为 float32 在 UB 上计算，结果再转回 bfloat16。这是类型提升策略，适用于单次逐元素加法；不做"输出精度必须优于直接 bf16 计算"的过度断言。
> - binary_config 旧版（ascend910）不含 bf16 组合，但动态版 TBE 和 REG_OP 已支持 bf16，SIMT 实现需包含 bf16 组合。

---

## 6. Golden 计算（算法验收标杆）

> ⚠️ Golden 函数直接写在下方代码块中，不单独输出 golden.py 文件。

```python
import numpy as np

def nchw_to_nc1hwc0(x, c0=16):
    """
    NCHW → NC1HWC0 格式转换（正确的 transpose 方式）
    注意：直接 reshape(N, C1, H, W, C0) 不等价于 NCHW 到 NC1HWC0，
    当 H/W > 1 时数据顺序会错乱。必须先 reshape 为 (N, C1, C0, H, W)
    再 transpose 为 (N, C1, H, W, C0)。
    """
    n, c, h, w = x.shape
    assert c % c0 == 0, f"C must be divisible by C0={c0}, got C={c}"
    c1 = c // c0
    return x.reshape(n, c1, c0, h, w).transpose(0, 1, 3, 4, 2)


def nc1hwc0_to_nchw(x):
    """
    NC1HWC0 → NCHW 格式转换（正确的 transpose 方式）
    """
    n, c1, h, w, c0 = x.shape
    return x.transpose(0, 1, 4, 2, 3).reshape(n, c1 * c0, h, w)


def golden_stride_add(x1, x2, x1_c1_offset, x2_c1_offset, c1_len):
    """
    StrideAdd 的 Golden 计算函数（NC1HWC0 物理 5D shape 输入）
    
    参数：
        x1: numpy.ndarray, shape (N, C1_x1, H, W, C0), NC1HWC0 物理 5D 格式
        x2: numpy.ndarray, shape (N, C1_x2, H, W, C0), NC1HWC0 物理 5D 格式
        x1_c1_offset: int, x1 在 C1 维度的偏移（单位：C1 块），必须 ≥ 0
        x2_c1_offset: int, x2 在 C1 维度的偏移（单位：C1 块），必须 ≥ 0
        c1_len: int, 输出 y 的 C1 维度长度（单位：C1 块），必须 > 0
    
    返回：
        y: numpy.ndarray, shape (N, c1_len, H, W, C0), NC1HWC0 物理 5D 格式
    """
    # 参数校验
    C0 = 16  # 当前实现按 C0=16 设计，C0 与微架构相关
    assert x1.shape[-1] == C0, f"x1 C0 dimension must be {C0}, got {x1.shape[-1]}"
    assert x2.shape[-1] == C0, f"x2 C0 dimension must be {C0}, got {x2.shape[-1]}"
    assert x1_c1_offset >= 0, f"x1_c1_offset must be >= 0, got {x1_c1_offset}"
    assert x2_c1_offset >= 0, f"x2_c1_offset must be >= 0, got {x2_c1_offset}"
    assert c1_len > 0, f"c1_len must be > 0, got {c1_len}"
    assert x1_c1_offset + c1_len <= x1.shape[1], \
        f"x1_c1_offset({x1_c1_offset}) + c1_len({c1_len}) > x1 C1({x1.shape[1]})"
    assert x2_c1_offset + c1_len <= x2.shape[1], \
        f"x2_c1_offset({x2_c1_offset}) + c1_len({c1_len}) > x2 C1({x2.shape[1]}"
    assert x1.shape[0] == x2.shape[0], "x1 and x2 must have same N dimension"
    assert x1.shape[2] == x2.shape[2], "x1 and x2 must have same H dimension"
    assert x1.shape[3] == x2.shape[3], "x1 and x2 must have same W dimension"
    
    # 从 x1 的 C1 维度切片
    x1_slice = x1[:, x1_c1_offset : x1_c1_offset + c1_len, :, :, :]
    
    # 从 x2 的 C1 维度切片
    x2_slice = x2[:, x2_c1_offset : x2_c1_offset + c1_len, :, :, :]
    
    # 逐元素加法
    y = x1_slice + x2_slice
    
    return y


def golden_stride_add_from_nd(x1_nd, x2_nd, x1_c1_offset, x2_c1_offset, c1_len):
    """
    从逻辑 NCHW 格式 (N, C, H, W) 输入计算 StrideAdd 的 Golden
    
    参数：
        x1_nd: numpy.ndarray, shape (N, C1_x1*C0, H, W), 逻辑 NCHW 格式
        x2_nd: numpy.ndarray, shape (N, C1_x2*C0, H, W), 逻辑 NCHW 格式
        x1_c1_offset: int, x1 在 C1 维度的偏移（单位：C1 块），必须 ≥ 0
        x2_c1_offset: int, x2 在 C1 维度的偏移（单位：C1 块），必须 ≥ 0
        c1_len: int, 输出 y 的 C1 维度长度（单位：C1 块），必须 > 0
    
    返回：
        y_nd: numpy.ndarray, shape (N, c1_len*C0, H, W), 逻辑 NCHW 格式
    """
    C0 = 16
    
    # 逻辑 NCHW → NC1HWC0 转换（使用正确的 transpose 方式）
    x1_5hd = nchw_to_nc1hwc0(x1_nd, c0=C0)
    x2_5hd = nchw_to_nc1hwc0(x2_nd, c0=C0)
    
    # 调用 NC1HWC0 版本的 golden
    y_5hd = golden_stride_add(x1_5hd, x2_5hd, x1_c1_offset, x2_c1_offset, c1_len)
    
    # NC1HWC0 → 逻辑 NCHW 转换（使用正确的 transpose 方式）
    y_nd = nc1hwc0_to_nchw(y_5hd)
    
    return y_nd
```

---

## 7. 精度要求

### 7.1 精度标准

| 对比基准    | Dtype    | rtol    | atol    | 说明                                  |
| ----------- | -------- | ------- | ------- | ------------------------------------- |
| numpy CPU   | float32  | 1e-5    | 1e-6    | fp32 精度充足                         |
| numpy CPU   | float16  | 1e-3    | 1e-3    | fp16 有效位数限制                     |
| numpy CPU   | bfloat16 | 1e-2    | 1e-2    | BF16 Golden 建议使用 `ml_dtypes.bfloat16`（需安装 `pip install ml_dtypes`），或使用 uint16 位级模拟 BF16 round/truncate；不能只依赖 numpy CPU bfloat16 而不指定依赖 |

### 7.2 精度对齐要求

1. **float32**：逐元素加法精度对齐，rtol=1e-5, atol=1e-6
2. **float16**：逐元素加法精度对齐，rtol=1e-3, atol=1e-3（fp16 的有效位数限制）
3. **bfloat16**：bf16 输入内部使用 fp32 中间计算（类型提升），输出转回 bf16。这是类型提升策略，不做"输出精度优于直接 bf16 计算"的断言。初始验收阈值 rtol=1e-2, atol=1e-2，具体阈值根据硬件实测结果可收紧。BF16 Golden 建议使用 `ml_dtypes.bfloat16`（需安装 `pip install ml_dtypes`），或使用 uint16 位级模拟 BF16 round/truncate。
4. **特殊值**：NaN 传播和 Inf 加法规则必须严格对齐 IEEE 754 标准。强制验收项仅：
   - NaN 参与计算 → 输出 NaN
   - +Inf + -Inf → NaN
   - Inf + 有限值 → Inf
   - 不强制验收 signed zero（-0.0）的 I/O 映射

---

## 8. 参考资料

1. Ascend REG_OP 定义：`canndev/ops/built-in/op_proto/inc/elewise_calculation_ops.h`
2. Ascend InferShape 实现：`canndev/ops/built-in/op_proto/runtime/stride_add.cc`
3. Ascend Tiling 实现：`canndev/ops/built-in/op_tiling/runtime/stride_add.cc` + `stride_add.h`
4. Ascend TBE 静态版实现：`canndev/ops/built-in/tbe/impl/stride_add.py`
5. Ascend TBE 动态版实现：`canndev/ops/built-in/tbe/impl/dynamic/stride_add.py`
6. op-plugin 适配实现：`op-plugin/op_plugin/ops/aclops/StrideAddKernelNpu.cpp`
7. op-plugin add 的 StrideAdd 路径：`op-plugin/op_plugin/ops/aclops/AddKernelNpu.cpp`
8. Ascend binary_config：`canndev/ops/built-in/kernel/binary_config/ascend910/StrideAdd/stride_add.json`
9. PyTorch torch.add 文档：https://pytorch.org/docs/stable/generated/torch.add.html
10. IEEE 754 浮点标准

---

## 9. 确认清单

- [ ] 功能描述与数学公式已确认（元素级语义 + NC1HWC0/逻辑NCHW shape 区分明确）
- [ ] 输入输出规格已确认（物理 5D shape dim[1] = c1_len 为 C1 块数，逻辑 NCHW dim[1] = c1_len×C0）
- [ ] 框架等价实现与适配路径分析已确认（torch.add 特定条件下可能走 StrideAdd，非绝对断言）
- [ ] Ascend 已有实现分析已确认（交付件覆盖、调用链、差异分析）
- [ ] 算子原型定义已确认（REG_OP 定义完整，dtype 一致性由 API 语义和实现约束保证）
- [ ] 实现约束已确认（c1_len>0、offset≥0 显式校验、dtype 必须一致）
- [ ] 输出 Shape/Dtype 推导规则已确认（区分物理 NC1HWC0 和逻辑 NCHW）
- [x] aclnn 接口定义已确认（参数顺序：inputs → attrs(int64_t) → output → workspace/executor，与 autogen aclnn_stride_add.h 签名一致）
- [ ] 数据类型组合已确认（fp16/fp32/bf16 三种组合，bf16 为类型提升策略）
- [ ] Golden 计算已确认（NCHW↔NC1HWC0 使用正确的 transpose 方式）
- [ ] 精度要求已确认（完整容差表：fp32 1e-5/1e-6, fp16 1e-3/1e-3, bf16 1e-2/1e-2）
- [ ] 边界条件处理已确认（c1_len>0、offset≥0、特殊值仅强制 NaN/Inf 规则）