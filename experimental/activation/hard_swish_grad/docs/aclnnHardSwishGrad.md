# aclnnHardSwishGrad

## 产品支持情况

| 产品 | 是否支持 |
| :--- | :---: |
| Atlas A2 训练系列产品 | √ |
| Atlas A3 系列产品 | √ |

## 功能描述

`aclnnHardSwishGrad` 提供 HardSwishGrad 算子的两段式 ACLNN L2 接口。接口根据前向输入 `x` 所在区间计算局部梯度系数，并与上游梯度 `grad` 相乘得到输出 `y`。

```text
y = 0                         , x <= -3
y = grad * (x / 3 + 0.5)      , -3 < x < 3
y = grad                      , x >= 3
```

## 函数原型

```cpp
aclnnStatus aclnnHardSwishGradGetWorkspaceSize(
    const aclTensor *grad,
    const aclTensor *x,
    const aclTensor *y,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);
```

```cpp
aclnnStatus aclnnHardSwishGrad(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream);
```

## aclnnHardSwishGradGetWorkspaceSize 参数说明

| 参数名 | 输入/输出 | 描述 | 数据类型 | 数据格式 | shape |
| :--- | :---: | :--- | :--- | :--- | :--- |
| grad | 输入 | 上游梯度 Tensor | FLOAT16、FLOAT、BFLOAT16 | ND、NC1HWC0、FRACTAL_NZ | 任意合法 shape |
| x | 输入 | HardSwish 前向输入 Tensor | 与 `grad` 一致 | 与 `grad` 一致 | 与 `grad` 一致 |
| y | 输出 | 反向梯度结果 Tensor | 与 `grad` 一致 | 与 `grad` 一致 | 与 `grad` 一致 |
| workspaceSize | 输出 | 返回 device workspace 大小 | - | - | - |
| executor | 输出 | 返回执行器，供第二段接口使用 | - | - | - |

## aclnnHardSwishGrad 参数说明

| 参数名 | 输入/输出 | 描述 |
| :--- | :---: | :--- |
| workspace | 输入 | device 侧 workspace 地址；当 `workspaceSize` 为 0 时可传空指针 |
| workspaceSize | 输入 | workspace 大小，由第一段接口返回 |
| executor | 输入 | 第一段接口返回的执行器 |
| stream | 输入 | 执行任务的 ACL stream |

## 返回值

| 返回值 | 说明 |
| :--- | :--- |
| ACL_SUCCESS | 执行成功 |
| 非 0 | 参数校验、资源申请或算子执行失败 |

## 约束与限制

- `grad`、`x` 和 `y` 的数据类型及数据格式必须一致。
- `grad` 和 `x` 的 shape 必须一致，不支持广播。
- 支持 FLOAT16、FLOAT、BFLOAT16。
- 支持 ND、NC1HWC0、FRACTAL_NZ。
- 支持动态 shape、动态 rank 和空 Tensor。

## 调用示例

参考 [test_aclnn_hard_swish_grad.cpp](../examples/test_aclnn_hard_swish_grad.cpp)。
