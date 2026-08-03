# Heaviside

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------- |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> | √        |

## 功能说明

`Heaviside` 对两个同形 Tensor 逐元素执行阶跃函数：

$$
\operatorname{heaviside}(x, values) =
\begin{cases}
1, & x > 0 \\
0, & x < 0 \\
values, & \text{otherwise}
\end{cases}
$$

目录 `experimental/activation/heaviside` 导出两段式 ACLNN 接口 `aclnnHeaviside`。

## ACLNN 接口

```cpp
aclnnStatus aclnnHeavisideGetWorkspaceSize(
    const aclTensor *x,
    const aclTensor *values,
    const aclTensor *out,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);

aclnnStatus aclnnHeaviside(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    const aclrtStream stream);
```

## 参数与约束

| 参数 | 输入/输出 | 数据类型 | 格式 |
| :--- | :--- | :--- | :--- |
| `x` | 输入 | FLOAT、FLOAT16、BFLOAT16、INT8、INT32、INT64 | ND |
| `values` | 输入 | FLOAT、FLOAT16、BFLOAT16、INT8、INT32、INT64 | ND |
| `out` | 输出 | FLOAT、FLOAT16、BFLOAT16、INT8、INT32、INT64 | ND |

- 三个 Tensor 的 dtype 和 shape 必须完全一致，不支持广播。
- 支持 0 至 8 维、标量、空 Tensor 与非连续 Tensor。
- BFLOAT16 仅在 Ascend910B 及后续同代 SoC 上支持。
- `+0`、`-0` 和 NaN 均选择对应位置的 `values`。

## 验证

```bash
source /usr/local/Ascend/cann-9.0.0/set_env.sh
bash build.sh --pkg --soc=ascend910b --vendor_name=custom --ops=heaviside --experimental -j16
./build_out/cann-ops-nn-custom_linux-aarch64.run
bash build.sh --run_example heaviside eager cust --example_name=heaviside --vendor_name=custom --experimental
```
