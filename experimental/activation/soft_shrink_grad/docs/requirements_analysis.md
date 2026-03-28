# SoftShrinkGrad 算子需求分析

## 1. 算子概述

| 项目 | 说明 |
|------|------|
| 算子名称 | SoftShrinkGradCustom |
| 算子类别 | Elementwise（逐元素） |
| 对应前向算子 | SoftShrink |
| 对标内置算子 | aclnnSoftshrinkBackward |
| 目标芯片 | Ascend 910B (arch32) |
| 数据格式 | ND |

## 2. 数学定义

### 2.1 前向公式 (SoftShrink)

```
SoftShrink(x, λ) = x - λ,  if x > λ
                 = x + λ,  if x < -λ
                 = 0,       otherwise
```

### 2.2 反向公式 (SoftShrinkGrad)

```
SoftShrinkGrad(grad_output, self, λ) = grad_output,  if self > λ  或 self < -λ
                                      = 0,            otherwise
```

等价形式：`grad_input = grad_output * 1(|self| > λ)`，其中 `1(·)` 为指示函数。

### 2.3 关键数学特性

- 导数只有 0 和 1 两个值（二值掩码），无需中间浮点计算
- 比较基于 `|self|` 与 `λ` 的大小关系
- 不涉及除法、乘加等复杂运算，精度损失极小
- fp16 无需提升到 fp32 进行计算（与 HardSwishGrad 不同）

## 3. 接口规格

### 3.1 aclnn 接口（内置对标）

来源：`aclnn_softshrink_backward.h`

```c
aclnnSoftshrinkBackwardGetWorkspaceSize(
    const aclTensor* gradOutput,   // 上游梯度
    const aclTensor* self,         // 前向输入
    const aclScalar* lambda,       // 收缩阈值
    aclTensor* gradInput,          // 输出梯度
    uint64_t* workspaceSize,
    aclOpExecutor** executor
);
```

### 3.2 输入输出规格

| 参数 | 方向 | 类型 | 数据类型 | 格式 | 约束 |
|------|------|------|---------|------|------|
| grad_output | 输入 | Tensor | FLOAT, FLOAT16 | ND | shape 与 self 相同 |
| self | 输入 | Tensor | FLOAT, FLOAT16 | ND | 前向输入原始数据 |
| lambd | 属性 | Scalar | FLOAT | - | ≥ 0，默认 0.5 |
| grad_input | 输出 | Tensor | FLOAT, FLOAT16 | ND | shape 与 grad_output 相同 |

### 3.3 数据类型支持

| dtype | 内置支持 | 自定义目标 | 说明 |
|-------|---------|-----------|------|
| FLOAT (fp32) | Yes | Yes | 主要类型 |
| FLOAT16 (fp16) | Yes | Yes | 推理场景常用 |
| BF16 | Yes (kernel binary) | 可选（优先级低） | 训练场景 |
| DOUBLE | API 声明支持 | No | NPU 不原生支持 |

### 3.4 lambd 参数约束

- 类型：float32 标量
- 取值范围：`lambd ≥ 0`（PyTorch 约束）
- 默认值：0.5
- 传递方式：作为算子 Attr 定义，通过 TilingData 传入 Kernel

## 4. 内置实现分析

### 4.1 内置 Kernel 元信息

来源：`SoftShrinkGrad_fp32_high_performance.json`

| 属性 | 值 |
|------|-----|
| pattern | ElemWise（纯逐元素） |
| coreType | VectorCore |
| opParaSize | 36 字节 |
| _ub_block_size | 32 |
| _ub_factor_align | 128 |
| _is_pure_elewise | true |

### 4.2 内置 TilingKey 结构

```
变量列表: _dim_0_0, _block_factor_0, _ub_factor_0, lambd
```

- `_dim_0_0`：元素总数
- `_block_factor_0`：多核切分因子
- `_ub_factor_0`：UB 切分因子
- `lambd`：阈值参数（float32）

### 4.3 支持的 TilingKey

| Key | 含义 |
|-----|------|
| 210000000 | 标准路径（多核 + UB 切分） |
| 210010000 | 备选路径 |
| 2147483647 | 边界/默认路径 |

## 5. 与 HardSwishGrad 的对比

| 维度 | HardSwishGrad | SoftShrinkGrad |
|------|--------------|----------------|
| 导数类型 | 分段线性 (0, x/3+0.5, 1) | 二值 (0, 1) |
| Attr | 无 | lambd (float, default=0.5) |
| 计算复杂度 | Muls+Adds+2×Compares+2×Select+Mul | Abs+Compares+Select |
| fp16 是否需要 Cast | 是（中间计算需 fp32 精度） | 否（仅比较+掩码，无精度损失） |
| 临时 Buffer 数 | fp32:1(deriv)+1(mask); fp16:2(fp32 tmp)+1(mask) | 1(abs tmp)+1(mask)，fp16/fp32 相同 |
| PipeBarrier 数 | fp32:3; fp16:5 | 2（所有 dtype 相同） |

## 6. 特殊值行为分析

### 6.1 IEEE 754 特殊值

| self 值 | |self| | |self| > λ | 预期 grad_input |
|---------|--------|-----------|----------------|
| +inf | +inf | True | grad_output |
| -inf | +inf | True | grad_output |
| NaN | NaN | False (IEEE 754) | 0 |
| ±0 | 0 | False (λ=0.5>0) | 0 |

### 6.2 NaN 行为说明

NPU 的 Compares 指令遵循 IEEE 754：所有 NaN 比较返回 FALSE。
- `Abs(NaN)` = NaN
- `Compares(NaN, λ, GT)` = FALSE
- `Select(FALSE, gradOut, 0)` = 0

因此 `self=NaN` 时 `grad_input=0`，与 PyTorch CPU 行为一致（PyTorch 中 `NaN > λ` 也为 False）。

### 6.3 grad_output 特殊值

| grad_output | self (|self|>λ) | grad_input |
|-------------|-----------------|------------|
| +inf | 正常值 | +inf |
| NaN | 正常值 | NaN |
| 任意值 | |self|≤λ | 0 |

## 7. 设计约束与前置条件

### 7.1 硬件约束

- UB 大小：~256KB per core
- AIV 核数：64 (Ascend 910B)
- 向量指令对齐：256 字节（fp32: 64 元素, fp16: 128 元素）
- Compares/Select 要求 256 字节对齐的操作长度

### 7.2 框架约束

- 自定义算子名：`SoftShrinkGradCustom`（避免与内置冲突）
- TilingData 结构需 host/device 布局一致
- lambd 通过 Attr 定义，在 Tiling 阶段读取并写入 TilingData

### 7.3 精度要求

| dtype | rtol | atol |
|-------|------|------|
| fp32 | 1e-5 | 1e-5 |
| fp16 | 1e-3 | 1e-3 |

由于仅涉及比较和选择（无浮点运算），实际精度应为 bit-exact（输出即 grad_output 或 0）。

## 8. 可行性评估

### 8.1 技术可行性

- **计算逻辑简单**：Abs + Compares + Select，3 条向量指令即可完成
- **无精度风险**：不涉及浮点运算，输出为原始 grad_output 或精确 0
- **fp16 无需类型提升**：比 HardSwishGrad 更简单
- **参考实现充分**：HardSwishGrad 已验证完整的算子开发流程

### 8.2 预期性能

- 计算量极小（3 条向量指令 vs HardSwishGrad 的 7+ 条），预期 MTE-bound
- Buffer 占用更少，ubFactor 更大，核利用率更高
- 预期性能优于内置实现（基于 HardSwishGrad 的 1.45x 加速经验）

### 8.3 开发工作量评估

| 模块 | 文件数 | 复杂度 | 说明 |
|------|--------|--------|------|
| Kernel | 3 | 低 | 比 HardSwishGrad 更简单 |
| Tiling | 2 | 低 | 结构相同，增加 lambd 字段 |
| Host (def/infershape) | 2 | 低 | 模板化，增加 Attr 定义 |
| 构建系统 | 3 | 低 | 照搬 HardSwishGrad |
| UT | 3 | 中 | 需要覆盖 lambd 不同取值 |
| ST | 2 | 中 | 需要覆盖特殊值 + 非对齐 |
| **合计** | ~15 | **低** | |

## 9. 总结

SoftShrinkGrad 是一个典型的二值掩码型 Elementwise 算子，计算逻辑比 HardSwishGrad 更简单。核心实现仅需 `Abs + Compares + Select` 三条向量指令，且 fp16 路径无需类型提升。主要新增点是 `lambd` 属性的处理（Attr 定义 → TilingData 传递 → Kernel 使用）。基于 HardSwishGrad 的完整开发经验，预计可快速完成。
