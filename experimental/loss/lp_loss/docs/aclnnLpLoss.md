# aclnnLpLoss

## 产品支持情况

| 产品 | 是否支持 |
| :---| :---: |
| <term>Atlas A2 训练系列产品</term> | √ |
| <term>Atlas 200I/500 A2推理产品</term> |  |

## 功能描述

- 算子功能：计算预测值与标签值之间的 Lp 范数损失。
- 计算公式：
  $$loss = |predict - label|^p$$
  (当前仅支持 p=1)

## 实现原理

调用 `Ascend C` 的 `API` 接口实现。对于 float16/bfloat16 类型，内部转换为 float32 进行高精度计算。

## 函数原型

每个算子分为[两段式接口]，必须先调用“aclnnLpLossGetWorkspaceSize”接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用“aclnnLpLoss”接口执行计算。

```Cpp
aclnnStatus aclnnLpLossGetWorkspaceSize(
    const aclTensor *predict,
    const aclTensor *label,
    int64_t p,
    const char *reduction,
    const aclTensor *out,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);

aclnnStatus aclnnLpLoss(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    const aclrtStream stream);