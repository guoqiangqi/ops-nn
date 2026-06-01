# aclnnGemmaRmsNormCust

> broadcast phase_minus2 流程门必填工件（6 段）。本 API 为 cust 工程版本，独立于上游 `aclnnGemmaRmsNorm`；命名 `Cust` 后缀避免符号冲突。

## §1 产品支持情况

| 产品 | 是否支持 |
|------|---------|
| **Ascend 950PR / Ascend 950DT** | **√（本 cust 工程提供）** |
| 其他平台 | ✗（cust 工程不覆盖，请用上游 aclnnGemmaRmsNorm） |

## §2 功能说明

- 接口功能：GemmaRmsNorm 是大模型常用归一化，相比 RmsNorm 在 gamma 上执行 +1 操作。
- 计算公式：

  $$y_i = \frac{1}{\operatorname{Rms}(\mathbf{x})} \cdot x_i \cdot (1 + \gamma_i), \quad \operatorname{Rms}(\mathbf{x}) = \sqrt{\frac{1}{n} \sum_{i=1}^n x_i^2 + \varepsilon}$$

## §3 函数原型（两段式接口）

```cpp
aclnnStatus aclnnGemmaRmsNormCustGetWorkspaceSize(
  const aclTensor *x,
  const aclTensor *gamma,
  double           epsilon,
  const aclTensor *yOut,
  const aclTensor *rstdOut,
  uint64_t        *workspaceSize,
  aclOpExecutor  **executor);

aclnnStatus aclnnGemmaRmsNormCust(
  void          *workspace,
  uint64_t       workspaceSize,
  aclOpExecutor *executor,
  aclrtStream    stream);
```

## §4 参数说明

| 参数 | I/O | dtype | shape | format | 非连续 | 空 Tensor |
|------|-----|-------|-------|--------|--------|----------|
| `x` | in | FP16/BF16/FP32 | rank 1-8 | ND | √ | √ |
| `gamma` | in | 同 `x` | `x.shape[n:]` (n<rank) | ND | √ | √ |
| `epsilon` | in | double | scalar | - | - | - |
| `yOut` | out | 同 `x` | 同 `x` | ND | √ | √ |
| `rstdOut` | out | FP32 | `x.shape[:n]` | ND | √ | √ |

返回码：

- `ACLNN_ERR_PARAM_NULLPTR` (161001)：必选入参 / 输出指针为空。
- `ACLNN_ERR_PARAM_INVALID` (161002)：dtype 不在支持范围。
- `ACLNN_ERR_INNER_TILING_ERROR` (561002)：shape 不满足约束（如 gamma.shape ≠ x.shape[n:]）。

## §5 约束说明

- dtype：x/gamma/y 支持 FP32/FP16/BF16；rstd 恒 FP32。
- format：ND。
- 不支持：DOUBLE。
- 边界（CONFLICT-1 决议）：
  - x 含 ±Inf：Inf 位 y=Inf 透传，同 R 群其他位 y=0，rstd=0。
  - x 含 NaN：IEEE 754 传播 → y=NaN，rstd=NaN。
  - 空 Tensor：直接返回空 Tensor。
- 确定性：默认 true。

## §6 调用示例

参考上游 `aclnnGemmaRmsNorm` 调用样例，符号换 `Cust` 后缀（`aclnnGemmaRmsNormCust` / `aclnnGemmaRmsNormCustGetWorkspaceSize`），头文件改为 `aclnnop/aclnn_gemma_rms_norm_cust.h`。
