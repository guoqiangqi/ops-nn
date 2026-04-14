# Relu6 算子需求分析文档

## 1. 算子概述

### 1.1 功能描述

Relu6 是一种常用的激活函数，计算公式为 `min(max(x, 0), 6)`，将输入张量中的每个元素值限制在 `[0, 6]` 区间内。

该算子是逐元素（element-wise）计算，输出张量的 shape 和 dtype 与输入张量保持一致。

### 1.2 应用场景

- **MobileNet 系列模型**：Relu6 是 MobileNet V1/V2/V3 等轻量级网络的标准激活函数，用于替代传统 Relu，在低精度推理场景下表现更好。
- **量化友好**：由于输出被限制在 [0, 6] 的有限区间内，Relu6 更适合 INT8/FP8 等低精度量化场景。
- **嵌入式和端侧部署**：在资源受限的端侧设备上广泛使用。

### 1.3 数学公式

```
y = min(max(x, 0), 6)
```

等价于：

```
y = { 0,   if x < 0
    { x,   if 0 <= x <= 6
    { 6,   if x > 6
```

---

## 2. 运行环境

| 项目 | 值 |
|-----|-----|
| **目标服务器** | 基于 Ascend950 的服务器产品（Atlas A5 训练/推理系列） |
| **芯片号** | Ascend950DT / Ascend950PR |
| **架构编译宏** | DAV_3510 |
| **CANN 版本** | CANN 9.0.0 |

---

## 3. 调用方式

| 调用方式 | 支持状态 | 说明 |
|---------|---------|------|
| ACLNN 调用 | 支持 | ACLNN 两段式接口调用 |
| torch_npu 单算子 | 不支持 | - |
| torch.compile 入图 | 不支持 | - |
| GE 图模式-静态 shape | 不支持 | - |
| GE 图模式-动态 shape | 不支持 | - |

---

## 4. 算子规格

### 4.1 基本信息

| 项目 | 值 |
|-----|-----|
| **算子名称** | Relu6 |
| **数学公式** | `y = min(max(x, 0), 6)` |
| **算子类别** | 逐元素激活函数（Element-wise Activation） |
| **难度评估** | Level 1（单输入单输出，逐元素计算） |

### 4.2 输入规格

| 项目 | 值 |
|-----|-----|
| **输入名称** | x |
| **输入类型** | Tensor |
| **Shape** | 支持任意维度（1D ~ 8D） |
| **支持数据类型** | float16, float, int32, bfloat16 |

### 4.3 输出规格

| 项目 | 值 |
|-----|-----|
| **输出名称** | y |
| **输出类型** | Tensor |
| **Shape** | 与输入 x 相同 |
| **支持数据类型** | 与输入 x 一致 |

### 4.4 数据类型支持矩阵

| 数据类型 | Ascend950 (DAV_3510) | 说明 |
|---------|---------------------|------|
| float16 (half) | 支持 | Mins/Maxs API 原生支持 |
| float | 支持 | Mins/Maxs API 原生支持 |
| int32 | 支持 | Mins/Maxs API 原生支持 |
| bfloat16 | 支持 | Ascend950 特有，Mins/Maxs API 原生支持 |

### 4.5 精度要求

Relu6 是逐元素比较运算（clamp 操作），不涉及浮点乘加等数值计算，输出精度与输入精度保持一致。

| 数据类型 | 精度标准 |
|---------|---------|
| float16 | 逐元素比较，输出与输入精度一致 |
| float | 逐元素比较，输出与输入精度一致 |
| int32 | 逐元素比较，输出与输入精度一致（整数无误差） |
| bfloat16 | 逐元素比较，输出与输入精度一致 |

### 4.6 Shape 支持

- 支持任意维度张量（最高 8 维）
- 支持 0 元素张量（空 tensor，直接返回）
- 不涉及广播（单输入单输出，输出 shape 始终等于输入 shape）

---

## 5. ACLNN API 接口定义

### 5.1 接口名称

`aclnnRelu6`

### 5.2 函数原型

#### 第一段：计算 workspace 大小

```cpp
aclnnStatus aclnnRelu6GetWorkspaceSize(
    const aclTensor* x,
    const aclTensor* y,
    uint64_t* workspaceSize,
    aclOpExecutor** executor);
```

#### 第二段：执行计算

```cpp
aclnnStatus aclnnRelu6(
    void* workspace,
    uint64_t workspaceSize,
    aclOpExecutor* executor,
    aclrtStream stream);
```

### 5.3 参数说明

| 参数 | 类型 | 输入/输出 | 说明 |
|-----|------|----------|------|
| x | const aclTensor* | 输入 | 输入张量，支持 float16/float/int32/bfloat16 |
| y | const aclTensor* | 输入 | 输出张量，数据类型与输入一致 |
| workspaceSize | uint64_t* | 输出 | 返回所需 workspace 大小 |
| executor | aclOpExecutor** | 输出 | 返回执行器（第一段）/ aclOpExecutor* 输入（第二段） |
| workspace | void* | 输入 | workspace 内存地址（第二段） |
| stream | aclrtStream | 输入 | ACL 运行流（第二段） |

### 5.4 参数约束

| 约束项 | 说明 |
|-------|------|
| 数据类型 | 输入 x 和输出 y 的数据类型必须一致 |
| Shape | 输入 x 和输出 y 的 shape 必须相同 |
| 维度限制 | 最高支持 8 维张量 |
| 空 Tensor | 输入为 0 元素张量时，workspaceSize 返回 0，直接成功返回 |

### 5.5 边界情况处理

| 场景 | 处理方式 |
|-----|---------|
| 输入为 0 元素张量 | 快速返回，不执行 Kernel 计算，workspaceSize = 0 |
| 输入包含 NaN | 输出保持 NaN（逐元素比较不改变 NaN） |
| 指针为空 | 返回 ACLNN_ERR_PARAM_NULLPTR |
| 数据类型不支持 | 返回 ACLNN_ERR_PARAM_INVALID |

---

## 6. 图模式 IR 定义

> **说明**：本算子当前阶段仅支持 ACLNN 调用方式，图模式 IR 定义暂不实现。后续如需支持 GE 图模式，需补充以下内容。

| 项目 | 值 |
|-----|-----|
| IR 算子名称 | Relu6 |
| 输入规格 | x: 任意 shape，float16/float/int32/bfloat16 |
| 输出规格 | y: 与 x 相同 shape 和 dtype |
| 属性定义 | 无 |
| 动态 shape 支持 | 是（输出 shape 与输入一致） |

---

## 7. 性能要求

| 项目 | 说明 |
|-----|------|
| AI Core 利用率 | 建议 > 60%（逐元素算子以 Memory Bound 为主） |
| 内存带宽利用率 | 建议 > 70% |
| 性能对标 | 无特定对标要求，逐元素计算为 Memory Bound 操作 |

> **说明**：Relu6 是典型的 Memory Bound 算子，性能主要取决于 GM 到 UB 的数据搬运效率。作为 Level 1 难度的算子，以功能正确性为主要目标，性能为优化项。

---

## 8. 约束与要求

| 约束项 | 说明 |
|-------|------|
| 地址对齐 | LocalTensor 起始地址需要 32 字节对齐（Ascend C API 通用约束） |
| 地址重叠 | 输入和输出 GM 地址不可重叠（通用约束） |
| 内存管理 | 利用 UB 作为中间缓冲，GM -> UB -> GM 数据搬运 |
| 并行策略 | 使用 GetBlockDim() 动态获取 AI Core 数量，禁止写死核数 |
| 确定性计算 | 逐元素计算，天然支持确定性 |
| 特殊约束 | 无 |

---

## 9. 技术方案概述

### 9.1 实现思路

Relu6 的计算逻辑 `min(max(x, 0), 6)` 可通过 Ascend C 矢量计算 API 组合实现：

- **方案一（推荐）**：使用 `Maxs` API（与 0 比较取大）+ `Mins` API（与 6 比较取小），两个矢量 API 串联完成计算
  - `Maxs` 在 Ascend950 上原生支持 float16/float/int32/bfloat16
  - `Mins` 在 Ascend950 上原生支持 float16/float/int32/bfloat16

### 9.2 API 验证预览

| API | Ascend950 支持 | float16 | float | int32 | bfloat16 |
|-----|---------------|---------|-------|-------|----------|
| Maxs | 支持 | 支持 | 支持 | 支持 | 支持 |
| Mins | 支持 | 支持 | 支持 | 支持 | 支持 |

> **注意**：详细的 API 验证将在方案设计阶段完成，此处为预览。

---

## 10. 需求追溯

本需求文档为初始需求分析，无上游需求追溯。
