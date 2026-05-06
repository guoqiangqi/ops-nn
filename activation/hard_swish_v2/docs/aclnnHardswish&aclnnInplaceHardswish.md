# aclnnHardSwishV2 & aclnnHardSwishV2 in-place

[📄 查看源码](https://gitcode.com/cann/ops-nn/tree/master/activation/hard_swish_v2)

## 产品支持情况

| 产品 | 是否支持 |
| :--- | :---: |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> | √ |

## 功能说明

- 接口功能：对输入 tensor 逐元素计算 HardSwishV2，输出 shape 与输入一致。
- 计算公式：

$$
\mathrm{HardSwishV2}(x)=
\begin{cases}
0, & x \le -3 \\
x, & x \ge 3 \\
\frac{x \cdot (x + 3)}{6}, & \text{otherwise}
\end{cases}
$$

## 函数原型

- `aclnnHardSwishV2` 需要单独的输出张量。
- `aclnnInplaceHardSwishV2` 直接在输入张量上原地写回结果。
- 两个接口都采用两段式调用：先获取 `workspaceSize` 和 `executor`，再执行计算。

```Cpp
aclnnStatus aclnnHardSwishV2GetWorkspaceSize(
    const aclTensor* self,
    const aclTensor* out,
    uint64_t* workspaceSize,
    aclOpExecutor** executor);
```

```Cpp
aclnnStatus aclnnHardSwishV2(
    void* workspace,
    uint64_t workspaceSize,
    aclOpExecutor* executor,
    const aclrtStream stream);
```

```Cpp
aclnnStatus aclnnInplaceHardSwishV2GetWorkspaceSize(
    const aclTensor* self,
    uint64_t* workspaceSize,
    aclOpExecutor** executor);
```

```Cpp
aclnnStatus aclnnInplaceHardSwishV2(
    void* workspace,
    uint64_t workspaceSize,
    aclOpExecutor* executor,
    const aclrtStream stream);
```

## 参数约束

- `self`、`out` 支持 `FLOAT16`、`FLOAT32`，在 `Ascend 910B` 及以上额外支持 `BFLOAT16`。
- `self` 与 `out` 的 shape 必须一致。
- 支持空 tensor。
- 支持非连续 tensor，接口内部会先做 contiguous 再执行计算。

## 返回码

第一段接口会完成参数校验，常见返回码如下：

| 返回码 | 错误码 | 说明 |
| :--- | :---: | :--- |
| `ACLNN_ERR_PARAM_NULLPTR` | `161001` | `self`、`out`、`workspaceSize` 或 `executor` 为空指针。 |
| `ACLNN_ERR_PARAM_INVALID` | `161002` | dtype 不支持，或输入输出 shape 不一致。 |

## 样例

参考 [examples/test_aclnn_hard_swish_v2.cpp](../examples/test_aclnn_hard_swish_v2.cpp)。
