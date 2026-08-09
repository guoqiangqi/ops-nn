# GroupNorm

## 产品支持情况

| 产品 | 是否支持 |
| :--- | :---: |
| <term>Ascend 950PR/Ascend 950DT</term> | √ |

## 功能说明

GroupNorm 将输入 `x` 的通道轴划分为 `num_groups` 组，对每个样本、每个组独立计算总体均值和总体方差：

$$
y = \frac{x - mean}{\sqrt{variance + eps}} \times gamma + beta
$$

输出 `mean` 和 `variance` 的形状均为 `(N, num_groups)`。`data_format` 和 `is_training` 仅用于兼容既有 GEIR 接口，不参与 kernel 计算。

## 参数说明

| 参数名 | 类型 | 数据类型 | 说明 |
| :--- | :--- | :--- | :--- |
| x | 输入 | FLOAT16、FLOAT | 形状至少为 2 维，按 `(N, C, *)` 解释。 |
| gamma | 输入 | FLOAT16、FLOAT | 一维张量，长度为 `C`，数据类型与 `x` 相同。 |
| beta | 输入 | FLOAT16、FLOAT | 一维张量，长度为 `C`，数据类型与 `x` 相同。 |
| num_groups | 必选属性 | INT | 正整数，且 `C` 必须能被其整除。 |
| data_format | 可选属性 | STRING | 默认值 `NCHW`，仅用于接口兼容。 |
| eps | 可选属性 | FLOAT | 数值稳定项，默认值 `0.0001`。 |
| is_training | 可选属性 | BOOL | 默认值 `true`，仅用于接口兼容。 |
| y | 输出 | FLOAT16、FLOAT | 形状与数据类型均与 `x` 相同。 |
| mean | 输出 | FLOAT16、FLOAT | 每组均值，形状为 `(N, num_groups)`。 |
| variance | 输出 | FLOAT16、FLOAT | 每组总体方差，形状为 `(N, num_groups)`。 |

所有输入和输出的数据类型必须一致。空间归约维为空时，非空的 `mean` 和 `variance` 输出为 `NaN`；当 `N=0` 时三个输出均为空。

## 调用说明

| 调用方式 | 样例代码 | 说明 |
| :--- | :--- | :--- |
| 图模式 | [test_geir_group_norm.cpp](examples/test_geir_group_norm.cpp) | 通过 [GroupNorm IR](op_graph/group_norm_proto.h) 构图调用。 |
| aclnn接口 | [test_aclnn_GroupNorm.cpp](examples/test_aclnn_GroupNorm.cpp) | 既有 aclnn 通路保持不变，接口语义见 [aclnnGroupNorm.md](docs/aclnnGroupNorm.md)。 |
