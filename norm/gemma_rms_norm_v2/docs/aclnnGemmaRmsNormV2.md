# aclnnGemmaRmsNormV2

> 自定义算子 gemma_rms_norm_v2（OpType=GemmaRmsNormV2）aclnn 接口文档。
> 两段式接口；目标平台 Ascend950（arch35/RegBase）。

## 产品支持情况

| 产品 | 是否支持 |
|------|---------|
| Atlas 950PR / Ascend 950PR（自定义算子新增支持） | √ |
| Atlas 950DT / Ascend 950DT | √（同 arch35，待验证） |
| Atlas A3 训练/推理系列（Ascend 910_93） | √（build.sh 已含 ascend910_93） |
| Atlas A2 训练/推理系列 / Ascend 910B | √（build.sh 已含 ascend910b） |
| Atlas 推理系列 / Atlas 训练系列 | × |

> 说明：官方 aclnnGemmaRmsNorm 标注 950PR/950DT 不支持（仅 A2/A3）；本自定义算子目标即 Ascend950 + arch35/RegBase，属新增支持，按实测 NpuArch=3510 落地。

## 功能说明

- 算子功能：GemmaRmsNorm 大模型归一化，相比 RmsNorm 在计算时对 gamma 执行 +1（用 `1+gamma` 缩放）。
- 计算公式：`GemmaRmsNorm(x_i) = (1/Rms(x)) * x_i * (1 + gamma_i)`，`Rms(x) = sqrt((1/n) * Σ x_i² + epsilon)`。

## 函数原型

每个算子分为两段式接口，必须先调用 `aclnnGemmaRmsNormV2GetWorkspaceSize` 获取入参并计算 workspace 大小，再调用 `aclnnGemmaRmsNormV2` 执行计算。

```c
aclnnStatus aclnnGemmaRmsNormV2GetWorkspaceSize(
    const aclTensor *x,
    const aclTensor *gamma,
    double           epsilon,
    const aclTensor *yOut,
    const aclTensor *rstdOut,
    uint64_t        *workspaceSize,
    aclOpExecutor  **executor);

aclnnStatus aclnnGemmaRmsNormV2(
    void          *workspace,
    uint64_t       workspaceSize,
    aclOpExecutor *executor,
    aclrtStream    stream);
```

## 参数说明

### aclnnGemmaRmsNormV2GetWorkspaceSize

| 参数 | 方向 | 类型 | shape | dtype | 数据格式 | 说明 |
|------|------|------|-------|-------|---------|------|
| x | 输入 | aclTensor* | ND，rank 1–8，支持空 Tensor | FLOAT32 / FLOAT16 / BFLOAT16 | ND | 需归一化的输入张量，对应公式 `x` |
| gamma | 输入 | aclTensor* | ND，rank 1–8；`gamma_shape = x_shape[n:]`，`n < x.dims()` | 与 x 一致（FLOAT32/FLOAT16/BFLOAT16） | ND | 缩放因子，对应公式 `gamma`；计算时用 `1+gamma`。支持空 Tensor |
| epsilon | 输入 | double | 标量 | double | - | 加到方差避免除零，对应 `epsilon`，建议 1e-6 |
| yOut | 输出 | aclTensor* | = x 的 shape | = x 的 dtype | ND | 归一化输出，对应 `GemmaRmsNorm(x)`。支持空 Tensor |
| rstdOut | 输出 | aclTensor* | = x 前几维（`x.dims() - gamma.dims()` 的非 norm 维） | **FLOAT32**（恒定） | ND | Rms(x) 的倒数。支持空 Tensor |
| workspaceSize | 输出 | uint64_t* | - | - | - | 返回 Device 侧需申请的 workspace 大小 |
| executor | 输出 | aclOpExecutor** | - | - | - | 返回 op 执行器，含算子计算流程 |

### aclnnGemmaRmsNormV2

| 参数 | 方向 | 类型 | 说明 |
|------|------|------|------|
| workspace | 输入 | void* | Device 侧 workspace 内存地址 |
| workspaceSize | 输入 | uint64_t | workspace 大小，由第一段接口获取 |
| executor | 输入 | aclOpExecutor* | op 执行器 |
| stream | 输入 | aclrtStream | 指定执行任务的 Stream |

## 返回值

aclnnStatus：返回状态码。

第一段接口完成入参校验，出现以下场景报错：

| 返回码 | 错误码 | 描述 |
|--------|--------|------|
| ACLNN_SUCCESS | 0 | 成功 |
| ACLNN_ERR_PARAM_NULLPTR | 161001 | 必选输入/输出/必选属性为空指针 |
| ACLNN_ERR_PARAM_INVALID | 161002 | 输入或输出的数据类型不在支持范围之内 |
| ACLNN_ERR_INNER_TILING_ERROR | 561002 | 参数不满足参数说明中的要求（如 gamma_shape 与 x 后缀不符、rstd shape 不符） |

## 约束说明

- **shape 约束**：x/gamma/y rank 1–8；`gamma_shape = x_shape[n:]` 且 `n < x.dims()`（gamma 维严格小于 x 维）；`rstd_shape = x_shape[:n]`（非 norm 维）；支持空 Tensor。
- **dtype 约束**（同 REQUIREMENTS §4）：
  - x、gamma、yOut ∈ {FLOAT32, FLOAT16, BFLOAT16} 且三者一致；
  - rstdOut 恒为 FLOAT32；
  - 不支持 DOUBLE（指令不支持）。
- **inplace / 别名约束**：默认禁 alias（y、rstd 为独立输出，不与 x/gamma 共址）。
- **边界值场景**：输入 Inf → 输出 Inf；输入 NaN → 输出 NaN（端到端真值以 spec 阶段 fp64 实测为准，复合 reduce 下可能整行 rstd 受污染）。
- **确定性计算**：默认确定性实现（reduce 累加顺序固定，相同输入相同输出）。
- **平台**：Ascend950（arch35/RegBase，NpuArch=3510）；CANN ≥ 9.1.0。

## 调用示例

<TODO: ops-math 框架自动生成 aclnn C API 后回填；本 skill 不提供 PyTorch binding。接口形态与官方 aclnnGemmaRmsNorm 调用示例一致，仅接口名替换为 aclnnGemmaRmsNormV2 / aclnnGemmaRmsNormV2GetWorkspaceSize，头文件替换为 aclnnop/aclnn_gemma_rms_norm_v2.h。>
