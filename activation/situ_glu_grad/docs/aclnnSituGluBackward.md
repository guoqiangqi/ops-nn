# aclnnSituGluBackward

[📄 查看源码](https://gitcode.com/cann/ops-nn/tree/master/activation/situ_glu_grad)

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>     |     √    |
|  <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>   |     √    |
|  <term>Ascend 950PR/Ascend 950DT</term>   |    √    |

## 功能说明

- 接口功能：SiTU 门控线性单元反向梯度计算。根据上游梯度 grad_y 和前向输入 x，计算输入梯度 grad_x。

- 计算公式：

  详见 [README.md](../README.md) 中的计算流程。

## 函数原型

```Cpp
aclnnStatus aclnnSituGluBackwardGetWorkspaceSize(
    const aclTensor *grad_y,
    const aclTensor *x,
    int64_t          dim,
    double           beta,
    double           linear_beta,
    bool             activate_left,
    const aclTensor *grad_x,
    uint64_t        *workspaceSize,
    aclOpExecutor   **executor)
```

```Cpp
aclnnStatus aclnnSituGluBackward(
    void          *workspace,
    uint64_t       workspaceSize,
    aclOpExecutor *executor,
    aclrtStream    stream)
```

## 参数说明

| 参数名 | 输入/输出 | 描述 | 数据类型 | 维度(shape) |
|:---|:---|:---|:---|:---|
| grad_y | 输入 | 上游梯度 | FLOAT/FLOAT16/BFLOAT16 | [..., h] (h = x[dim]//2) |
| x | 输入 | 前向输入 | FLOAT/FLOAT16/BFLOAT16 | [..., 2h] |
| dim | 输入 | 切分维度 | int64_t | - |
| beta | 输入 | SiTU 缩放系数 | double | - |
| linear_beta | 输入 | up路径tanh缩放 | double | - |
| activate_left | 输入 | gate是否为前半 | bool | - |
| grad_x | 输出 | 输入梯度 | FLOAT/FLOAT16/BFLOAT16 | [..., 2h] (同x) |
