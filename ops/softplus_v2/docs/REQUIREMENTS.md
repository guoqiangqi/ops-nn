# SoftplusV2 需求文档

## 修订记录

| 版本 | 修订内容 | 修订时间 | 修订人(gitId) |
|-----|---------|---------|-------|
| v1.0 | 初始版本 | 2026-04-01 | CANNBot |

## 1. 需求背景

- **需求来源**: 基于 AscendC 框架，在 Ascend 910B 平台实现 SoftplusV2 算子，对标 PyTorch `torch.nn.Softplus`。Softplus 是一种平滑的 ReLU 近似激活函数，广泛用于深度学习模型中需要平滑非线性变换的场景。
- **基线对齐**:
  - [x] 框架 API(PyTorch, 版本: torch.nn.Softplus)
  - [ ] 论文公式
  - [ ] 用户给定公式

## 2. 运行环境

- **服务器型号**: Atlas A2 训练系列产品
- **芯片号**: Ascend 910B3
- **编译宏架构**: DAV_C220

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

- **算子名称**: SoftplusV2
- **数学公式**:

  $$
  y_i = \begin{cases} \frac{1}{\beta} \cdot \ln(1 + e^{\beta \cdot x_i}) & \text{when } \beta \cdot x_i \leq threshold \\ x_i & \text{when } \beta \cdot x_i > threshold \end{cases}
  $$

  其中 $\beta$ 为缩放因子（默认值 1.0），$threshold$ 为线性化阈值（默认值 20.0）。当 $\beta \cdot x$ 超过阈值时，输出直接等于输入，避免数值溢出。

- **仓规划**: 自定义算子仓 `ops/softplus_v2`

### 4.2 输入输出规格

#### 输入

| 参数 | 类型 | 说明 |
|------|------|------|
| x | Tensor | 输入张量，支持任意 shape，支持非连续 Tensor |
| beta | Float 属性 | 缩放因子，默认值 1.0 |
| threshold | Float 属性 | 线性化阈值，默认值 20.0 |

#### 输出

| 参数 | 类型 | 说明 |
|------|------|------|
| y | Tensor | 输出张量，shape 与输入 x 相同，dtype 与输入 x 相同 |

### 4.3 数据类型支持

- [x] fp16 (DT_FLOAT16)
- [x] fp32 (DT_FLOAT)
- [x] bfloat16 (DT_BF16)

### 4.4 精度要求

| 数据类型 | atol | rtol | 说明 |
|----------|------|------|------|
| fp16 | 0.001 | 0.001 | 双千分之一 |
| fp32 | 0.0001 | 0.0001 | 双万分之一 |
| bf16 | 0.001 | 0.001 | 双千分之一 |

精度比对方法：使用 `numpy.allclose(expected, actual, rtol=rtol, atol=atol)` 进行精度验证，期望值（标杆）使用 PyTorch CPU FP32 计算结果。

## 5. ACLNN API 接口定义

### 5.1 接口声明

```cpp
// GetWorkspaceSize
aclnnStatus aclnnSoftplusV2GetWorkspaceSize(
    const aclTensor *x,
    float beta,
    float threshold,
    aclTensor *y,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);

// 执行接口
aclnnStatus aclnnSoftplusV2(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream);
```

### 5.2 参数说明

| 参数名 | 类型 | 输入/输出 | 说明 |
|-------|------|----------|------|
| x | const aclTensor* | 输入 | 输入张量，对应公式中 $x$ |
| beta | float | 输入 | 缩放因子，对应公式中 $\beta$，默认值 1.0 |
| threshold | float | 输入 | 线性化阈值，对应公式中 $threshold$，默认值 20.0 |
| y | aclTensor* | 输出 | 输出张量，对应公式中 $y$ |
| workspaceSize | uint64_t* | 输出 | 返回需要在 Device 侧申请的 workspace 大小 |
| executor | aclOpExecutor** | 输出 | 返回 op 执行器 |

### 5.3 约束与限制

- **数据类型约束**: 输入 x 和输出 y 的 dtype 必须一致，支持 FLOAT、FLOAT16、BFLOAT16
- **shape 约束**: 输出 y 的 shape 必须与输入 x 的 shape 一致
- **属性约束**: beta 不能为 0（会导致除零错误）
- **空 Tensor**: 支持空 Tensor 输入（元素数为 0），输出为同 shape 空 Tensor
- **非连续 Tensor**: 支持非连续 Tensor 输入
- **确定性**: aclnnSoftplusV2 默认确定性实现

## 6. 算子分类与可行性评估

### 6.1 算子分类

SoftplusV2 属于 **element-wise 计算型算子**：
- 逐元素计算，输出 shape 与输入 shape 完全一致
- 无 reduce 操作，无跨元素依赖
- 计算密度低，属于访存密集型算子

### 6.2 计算分析

核心计算涉及：
1. 乘法: `beta * x`
2. 指数: `exp(beta * x)`
3. 加法: `1 + exp(beta * x)`
4. 对数: `ln(1 + exp(beta * x))`
5. 乘法: `(1/beta) * ln(...)`
6. 条件选择: 根据 `beta * x > threshold` 选择输出

Ascend C 提供的 Exp、Log、Adds、Muls、Select 等向量计算 API 可完全覆盖上述计算需求。

### 6.3 可行性结论

| 评估项 | 结论 |
|--------|------|
| API 覆盖 | Ascend C 向量计算 API 完全覆盖所需计算 |
| 数据类型 | fp32 原生支持；fp16/bf16 需考虑中间结果精度（可能需要提升到 fp32 计算） |
| 性能预期 | element-wise 算子，访存密集型，性能瓶颈在搬运带宽 |
| 风险点 | fp16/bf16 下 exp 计算容易溢出，需注意 threshold 分支保护；beta=0 需要特殊处理或拦截 |

## 7. 性能要求(可选)

无明确性能指标要求。

## 8. 约束与要求

### 8.1 计算约束

- 当 `beta * x` 较大时（超过 threshold），直接返回 x，避免 exp 溢出
- fp16/bf16 精度下，中间计算（exp、log）可能需要提升到 fp32 进行，以保证精度
- beta 不能为 0

### 8.2 特殊约束

- 无
