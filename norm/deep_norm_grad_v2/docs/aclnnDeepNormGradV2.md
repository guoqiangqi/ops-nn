# aclnnDeepNormGradV2

> 自定义算子 DeepNormGradV2（DeepNorm 反向）的 aclnn 两段式接口文档。
> 平台目标：Ascend950PR / Ascend950DT（arch35）。dtype/shape/语义参照 ops-nn deep_norm_grad，平台支持矩阵按本自定义算子 950 目标重声明。

## 产品支持情况

| 产品 | 是否支持 |
|------|---------|
| Ascend 950PR / Ascend 950DT | **√（本自定义算子目标平台）** |
| Atlas A2 训练·推理系列 / Ascend 910B | 非本次目标（不声明） |
| Atlas A3 训练·推理系列 | 非本次目标（不声明） |

> 注：原 ops-nn deep_norm_grad 文档将 950PR/950DT 标为「×」；本自定义算子 deep_norm_grad_v2 即为在 950 上自行适配，故重声明支持矩阵。详见 REQUIREMENTS.md §5 偏差①。

## 功能说明

- 算子功能：DeepNorm 前向融合算子的反向传播，完成对张量 `x`、`gx`、`gamma` 的梯度计算，以及对 `dy` 的求和计算，输出 `dx`、`dgx`、`dbeta`、`dgamma`。
- 计算公式（N=SizeOf(gamma)，i 遍历 norm 轴，sum_i 沿 norm 轴）：
  - `oneDiv = -1/N`
  - `tmpone_i = dy_i * gamma_i`（gamma 沿非 norm 维广播）
  - `tmptwo_i = alpha*x_i + gx_i - mean`（mean 沿 norm 维广播）
  - `dvar = oneDiv * sum_i(tmpone_i * tmptwo_i * rstd^3)`
  - `dmean = oneDiv * sum_i(tmpone_i * rstd)`
  - `dgx_i = tmpone_i * rstd + dvar * tmptwo_i + dmean`
  - `dx_i = alpha * dgx_i`
  - `dbeta = sum over 非norm维(dy)`（shape=gamma）
  - `dgamma = sum over 非norm维(dy * rstd * tmptwo)`（shape=gamma）

## 函数原型

每个算子分为两段式接口，必须先调用 `aclnnDeepNormGradV2GetWorkspaceSize` 获取计算所需 workspace 大小及执行器，再调用 `aclnnDeepNormGradV2` 执行计算。

```Cpp
aclnnStatus aclnnDeepNormGradV2GetWorkspaceSize(
    const aclTensor *dy,
    const aclTensor *x,
    const aclTensor *gx,
    const aclTensor *gamma,
    const aclTensor *mean,
    const aclTensor *rstd,
    double           alpha,
    const aclTensor *dxOut,
    const aclTensor *dgxOut,
    const aclTensor *dbetaOut,
    const aclTensor *dgammaOut,
    uint64_t        *workspaceSize,
    aclOpExecutor  **executor);

aclnnStatus aclnnDeepNormGradV2(
    void          *workspace,
    uint64_t       workspaceSize,
    aclOpExecutor *executor,
    aclrtStream    stream);
```

## 参数说明

### aclnnDeepNormGradV2GetWorkspaceSize

| 参数 | 方向 | 类型 | shape (维度) | dtype | 格式 | 说明 |
|------|------|------|-------------|-------|------|------|
| dy        | in  | aclTensor* | 2-8 | FP32/FP16/BF16 | ND | 主 grad 输入；dtype+shape 与 x 一致；支持空 Tensor；支持非连续 |
| x         | in  | aclTensor* | 2-8 | FP32/FP16/BF16 | ND | 正向输入张量；支持空 Tensor；支持非连续 |
| gx        | in  | aclTensor* | 2-8 | FP32/FP16/BF16 | ND | 正向输入张量；dtype+shape 与 x 一致；支持空 Tensor |
| gamma     | in  | aclTensor* | 1-7 | FP32/FP16/BF16 | ND | x 后几维（norm 维）；dtype 与 x 一致；支持空 Tensor |
| mean      | in  | aclTensor* | 2-8 | FP32 | ND | x 前几维（非 norm 维）均值；支持空 Tensor |
| rstd      | in  | aclTensor* | 2-8 | FP32 | ND | 与 mean shape 一致；支持空 Tensor |
| alpha     | in  | double | — | — | — | 权重标量参数 |
| dxOut     | out | aclTensor* | 2-8 | FP32/FP16/BF16 | ND | x 的梯度；dtype+shape 与 x 一致；支持空 Tensor |
| dgxOut    | out | aclTensor* | 2-8 | FP32/FP16/BF16 | ND | gx 的梯度；dtype+shape 与 x 一致；支持空 Tensor |
| dbetaOut  | out | aclTensor* | 1-7 | FP32 | ND | beta 梯度；shape 与 gamma 一致；支持空 Tensor |
| dgammaOut | out | aclTensor* | 1-7 | FP32 | ND | gamma 梯度；shape 与 gamma 一致；支持空 Tensor |
| workspaceSize | out | uint64_t* | — | — | — | 返回 Device 侧需申请的 workspace 大小 |
| executor  | out | aclOpExecutor** | — | — | — | 返回 op 执行器 |

### aclnnDeepNormGradV2

| 参数 | 方向 | 类型 | 说明 |
|------|------|------|------|
| workspace     | in | void* | Device 侧 workspace 内存地址 |
| workspaceSize | in | uint64_t | 由第一段接口获取的 workspace 大小 |
| executor      | in | aclOpExecutor* | 第一段接口产出的 op 执行器 |
| stream        | in | aclrtStream | 执行任务的 Stream |

## 返回值

aclnnStatus：返回状态码。

第一段接口完成入参校验，出现以下场景报错：

| 返回码 | 错误码 | 描述 |
|--------|--------|------|
| ACLNN_ERR_PARAM_NULLPTR | 161001 | 必选输入/输出/必选属性传入空指针 |
| ACLNN_ERR_PARAM_INVALID | 161002 | 输入/输出数据类型不在支持范围；输入/输出 shape 不匹配或不在支持维度范围；数据类型不满足约束 |

第二段接口返回 ACLNN_SUCCESS 表示执行成功。

## 约束说明

- **shape 约束**：dy/x/gx/dx/dgx 同 shape，2-8 维；gamma/dbeta/dgamma 同 shape（= x 后几维 norm 维），1-7 维；mean/rstd 同 shape（= x 前几维非 norm 维）。
- **dtype 约束**：dy/x/gx/gamma/dx/dgx 同 dtype ∈ {FP32, FP16, BF16}；mean/rstd/dbeta/dgamma 恒 FP32；DOUBLE 不支持（指令不支持）。
- **inplace / 别名约束**：无 inplace 语义；输出 tensor 独立，不与输入 alias。
- **空 Tensor**：所有输入输出支持空 Tensor。
- **边界值**：输入 Inf → 输出 Inf；输入 NaN → 输出 NaN（reduce 复合后端到端真值以 spec fp64 实测为准）。
- **确定性计算**：默认非确定性实现，不支持通过 aclrtCtxSetSysParamOpt 开启确定性。

## 调用示例

<TODO: ops-math 框架自动生成 aclnn C API 后回填；本 skill 不提供 PyTorch binding。两段式调用流程可参考 ops-nn deep_norm_grad 文档调用示例，接口名替换为 aclnnDeepNormGradV2GetWorkspaceSize / aclnnDeepNormGradV2。>
