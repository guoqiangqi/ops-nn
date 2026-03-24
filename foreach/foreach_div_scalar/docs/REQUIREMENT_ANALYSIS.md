# ForeachDivScalar 需求文档

## 修订记录

| 版本 | 修订内容 | 修订时间 | 修订人(gitId) |
|-----|---------|---------|-------|
| v1.0 | 初始版本 | 2026-03-18 | CANNBot |

## 1. 需求背景

- **需求来源**: 基于 AscendC 框架开发 ForeachDivScalar 自定义算子，用于实现张量列表（TensorList）中每个张量除以同一个标量张量的批量除法运算。该算子广泛应用于深度学习优化器（如 Adam、SGD）中对参数梯度的批量缩放操作，可通过单次 kernel 调用处理多个张量，减少 kernel launch 开销，提升整体训练性能。
- **基线对齐**:
  - [x] 框架 API（PyTorch `torch._foreach_div(TensorList, Scalar)` 语义，对标 TensorList 除以标量场景）
  - [ ] 论文公式
  - [ ] 用户给定公式

**算子场景**: 单算子场景（非融合算子），但操作对象为 TensorList 而非单个 Tensor。

## 2. 运行环境

- **服务器型号**: Atlas A2 训练/推理系列 / Atlas 800 训练系列 / Atlas 900 训练系列
- **芯片号**: Ascend910B（含 910B1/910B2/910B3/910B4）
- **编译宏架构**: DAV_2201
- **目录标识**: arch32
- **CANN 版本**: cann-9.0.0

## 3. 调用方式

| 调用方式 | 是否支持 |
|---------|---------|
| ACLNN 调用 | [x] |
| torch_npu 单算子 | [ ] |
| torch.compile 入图 | [ ] |
| GE 图模式-静态 shape | [ ] |
| GE 图模式-动态 shape | [ ] |

## 4. 算子规格

### 4.1 基本信息

- **算子名称**: ForeachDivScalar
- **数学公式**:

$$
x = [x_0, x_1, \ldots, x_{n-1}]
$$

$$
y = [y_0, y_1, \ldots, y_{n-1}]
$$

$$
y_i = \frac{x_i}{\text{scalar}} \quad (i = 0, 1, \ldots, n-1)
$$

其中：
- `x` 是输入张量列表，包含 n 个张量
- `scalar` 是标量张量（元素个数为 1）
- `y` 是输出张量列表，与 `x` 等长，每个输出张量的 shape 和 dtype 与对应输入张量一致
- 每个张量 `x_i` 的所有元素逐元素除以 `scalar` 的值

- **仓规划**: 自定义算子包（Custom Operator Package）

### 4.2 输入输出规格

#### 输入

| 参数名 | 类型 | 数据类型 | 数据格式 | 描述 |
|-------|------|---------|---------|------|
| x | TensorList | FLOAT32, FLOAT16, BFLOAT16 | ND | 输入张量列表，包含 n 个张量。列表中所有 Tensor 的数据类型保持一致。每个张量的 shape 可以不同，但维度数不超过 8。 |
| scalar | Tensor | FLOAT32, FLOAT16, DOUBLE | ND | 标量张量，元素个数为 1（即 shape 为 [1] 或标量 shape）。数据类型与 x 存在对应关系（详见 4.4 数据类型约束）。 |

#### 输出

| 参数名 | 类型 | 数据类型 | 数据格式 | 描述 |
|-------|------|---------|---------|------|
| y | TensorList | FLOAT32, FLOAT16, BFLOAT16 | ND | 输出张量列表，包含 n 个张量。数据类型和数据格式与输入 x 的数据类型和数据格式保持一致。每个输出张量 y_i 的 shape size 大于等于对应输入张量 x_i 的 shape size。 |

### 4.3 数据类型支持

- [x] FLOAT32 (fp32)
- [x] FLOAT16 (fp16)
- [x] BFLOAT16 (bf16)

### 4.4 数据类型约束

x 的数据类型与 scalar 的数据类型存在以下对应关系：

| x 的数据类型 | scalar 支持的数据类型 |
|-------------|---------------------|
| FLOAT32 | FLOAT32, DOUBLE |
| FLOAT16 | FLOAT16, DOUBLE |
| BFLOAT16 | FLOAT32, DOUBLE |

**说明**：
- x 中所有 Tensor 的数据类型必须保持一致
- y 中所有 Tensor 的数据类型与 x 保持一致
- 当 scalar 的 dtype 与 x 的 dtype 不同时，kernel 内部需要将 scalar 值转换为 x 的 dtype 后再进行除法运算

### 4.5 精度要求

| 数据类型 | 精度标准 |
|---------|---------|
| FLOAT32 | 双万分之一（RelErr < 1e-4 且 AbsErr < 1e-4） |
| FLOAT16 | 双千分之一（RelErr < 1e-3 且 AbsErr < 1e-3） |
| BFLOAT16 | 双千分之一（RelErr < 1e-3 且 AbsErr < 1e-3） |

## 5. ACLNN API 接口定义

### 5.1 接口声明

```cpp
// 第一段接口：计算 workspace 大小
aclnnStatus aclnnForeachDivScalarGetWorkspaceSize(
    const aclTensorList* x,
    const aclTensor* scalar,
    aclTensorList* y,
    uint64_t* workspaceSize,
    aclOpExecutor** executor);

// 第二段接口：执行计算
aclnnStatus aclnnForeachDivScalar(
    void* workspace,
    uint64_t workspaceSize,
    aclOpExecutor* executor,
    aclrtStream stream);
```

### 5.2 参数说明

| 参数名 | 类型 | 输入/输出 | 说明 |
|-------|------|----------|------|
| x | const aclTensorList* | 输入 | 输入张量列表，包含 n 个张量。列表中所有 Tensor 的数据类型保持一致。 |
| scalar | const aclTensor* | 输入 | 标量张量，元素个数为 1。数据类型与 x 的数据类型具有对应关系（见 4.4 数据类型约束）。 |
| y | aclTensorList* | 输出 | 输出张量列表，包含 n 个张量。数据类型和数据格式与 x 保持一致。 |
| workspaceSize | uint64_t* | 输出 | 返回所需 workspace 大小 |
| executor | aclOpExecutor** | 输出 | 返回算子执行器 |
| workspace | void* | 输入 | workspace 内存起址 |
| stream | aclrtStream | 输入 | ACL stream 流 |

### 5.3 约束与限制

**TensorList 约束**：
- x 中 Tensor 个数 n >= 1
- x 中所有 Tensor 的数据类型必须一致
- y 中 Tensor 个数必须与 x 一致（即 y.size() == x.size()）
- y_i 的 shape size 大于等于 x_i 的 shape size

**scalar 约束**：
- scalar 必须是单元素张量（numel == 1）
- scalar 的数据类型必须符合 4.4 中的对应关系
- scalar 值不能为 0（除以零行为未定义，由调用方保证）

**shape 约束**：
- x 中每个 Tensor 的维度数不超过 8
- x 中各 Tensor 的 shape 可以不同（各张量形状独立）
- 无广播规则（每个张量独立进行标量除法，不涉及张量间广播）

**边界情况处理**：
- 空 TensorList（n == 0）：直接返回成功，不执行计算
- TensorList 中包含空 Tensor（某个 x_i 的 numel == 0）：跳过该 Tensor 的计算
- scalar 为 inf/nan：按 IEEE 754 标准处理除法

## 6. 图模式 IR 定义

本算子暂不支持图模式，无需定义 IR。

## 7. 性能要求

本需求未提出明确性能指标。开发时应遵循以下一般性能原则：

- 使用 `GetBlockDim()` 动态获取核数，禁止写死核数
- 合理利用多核并行（按 TensorList 中各张量拆分任务）
- 对于大张量采用分块处理（Tiling），充分利用 UB 缓存

## 8. 约束与要求

### 8.1 计算约束

- 除法运算按 IEEE 754 浮点标准执行
- 中间计算结果精度不低于输入数据精度
- 当 scalar 的 dtype 与 x 的 dtype 不同时，需先将 scalar 值转换为合适的计算精度再执行除法

### 8.2 资源约束

- 仅支持 Ascend910B 芯片（DAV_2201 架构，arch32）
- 内存对齐要求：32 字节对齐
- UB 容量：192KB（Ascend910B）

### 8.3 确定性计算

本算子为逐元素除法运算，不涉及 Reduce 操作或矩阵运算，天然满足确定性计算要求：相同输入必然产生相同输出。

### 8.4 特殊约束

- **TensorList 处理模式**：本算子输入输出均为 TensorList，Kernel 需要循环处理列表中的每个 Tensor。Tiling 策略需考虑跨 Tensor 的任务分配。
- **标量复用**：scalar 的值在所有 Tensor 的除法运算中复用，只需读取一次。
- **dtype 转换**：当 scalar 的数据类型与 x 不同时（如 scalar 为 DOUBLE，x 为 FLOAT16），需要在 Host 端或 Kernel 端进行类型转换。建议在 Tiling 阶段将 scalar 值读取并转换为 float 类型传入 TilingData，Kernel 端再根据需要转换为目标 dtype。

## 9. 可行性评估

### 9.1 技术可行性

| 评估项 | 结论 | 说明 |
|-------|------|------|
| 数学运算可行性 | 可行 | 逐元素除法是基础浮点运算，Ascend C 的 Vector 计算单元原生支持 Div 操作 |
| 数据类型支持 | 可行 | Ascend910B（DAV_2201）支持 FLOAT32/FLOAT16/BFLOAT16 的向量运算 |
| TensorList 处理 | 可行 | 通过 Tiling 参数传递各 Tensor 的地址偏移和大小信息，Kernel 端循环处理 |
| 精度要求 | 可行 | 逐元素除法精度损失主要来自浮点表示精度，fp32 双万分之一和 fp16/bf16 双千分之一均可满足 |

### 9.2 开发难度评估

| 评估维度 | 级别 | 说明 |
|---------|------|------|
| 算子复杂度 | Level 2 | 计算逻辑简单（逐元素除法），但 TensorList 增加了 Tiling 设计复杂度 |
| 预估开发周期 | 3-5 天 | 含 TensorList 处理逻辑、多 dtype 支持、UT/ST 测试 |

### 9.3 关键技术点

1. **TensorList Tiling 策略**：需要设计合理的 TilingData 结构，传递 TensorList 中每个 Tensor 的地址偏移、元素数量等信息。TilingData 可能需要支持变长 Tensor 列表。
2. **多 dtype 分支**：通过 TilingKey 模板编程区分 FLOAT32/FLOAT16/BFLOAT16 三种数据类型路径。
3. **scalar 类型转换**：scalar 可能为 DOUBLE/FLOAT32/FLOAT16 类型，需在 Tiling 阶段统一转换为计算所需精度的标量值。
4. **Kernel 核函数参数**：核函数参数中 x 和 y 分别是 TensorList 的 GM 地址，需通过 TilingData 中的偏移信息定位到每个 Tensor 的数据区域。
