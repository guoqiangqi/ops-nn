# MlpGatherElements（experimental）

## 产品支持情况

| 产品 | 是否支持 |
| :--- | :---: |
| <term>Atlas A3系列产品</term> | √ |
| <term>Atlas A2系列产品</term> | √ |
| <term>Ascend 950PR&950DT系列产品</term> | × |
| <term>Atlas 200I/500 A2推理产品</term> | × |
| <term>Atlas推理系列产品</term> | × |
| <term>Atlas训练系列产品</term> | × |

## 功能说明

- 算子功能：MlpGatherElements 在输入张量 `x` 的最后一维上，按照索引张量 `index` 进行元素聚集（gather）。输出 `y` 的形状与 `index` 一致，数据类型与 `x` 一致。对负索引按最后一维长度取模归一，即 `index < 0` 时按 `index + N` 处理。
- 计算公式：给定张量 $x$（最后一维长度为 $N$）、索引张量 $index$ 与维度 $d$（当前仅支持最后一维 $d = n-1$），

  $$
  y_{i_0,\cdots,i_{n-2},j} = x_{i_0,\cdots,i_{n-2},\, index_{i_0,\cdots,i_{n-2},j} \bmod N}
  $$

  其中 $index$ 中为负值时，按 $index \bmod N$（Python 语义，结果非负）选取 $x$ 最后一维的元素。

- 示例：假设

  $$
  x = \begin{bmatrix} 1 & 2 & 3 \\ 4 & 5 & 6 \end{bmatrix},\quad
  index = \begin{bmatrix} 2 & 0 & -1 \\ -2 & 1 & 0 \end{bmatrix}
  $$

  最后一维长度 $N = 3$，则

  $$
  y = \begin{bmatrix} 3 & 1 & 3 \\ 5 & 5 & 4 \end{bmatrix}
  $$

## 参数说明

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
| :--- | :---: | :--- | :--- | :---: |
| x | 输入 | 被聚集的源张量。 | BFLOAT16、FLOAT16、FLOAT、INT32 | ND |
| index | 输入 | 索引张量，形状任意，与 x 维度数一致，取值在 [-N, N)。 | INT32 | ND |
| y | 输出 | 聚集结果，形状与 index 一致。 | 与 x 一致 | ND |
| dim | 属性 | 聚集维度，仅支持最后一维（默认值为 0，运行时会校验为最后一维）。 | INT | - |

## 约束说明

- `x` 与 `index` 的维度数必须相同。
- 仅支持在最后一维进行 gather，即 `dim` 必须指向最后一维，否则 tiling 阶段报错。
- `index` 的数据类型必须为 INT32，元素取值范围为 `[-x.dim(-1), x.dim(-1))`。
- `y` 的形状与 `index` 一致，dtype 与 `x` 一致。
- 支持 BFLOAT16 / FLOAT16（2 字节）与 FLOAT / INT32（4 字节）输入。
- 当前支持 Atlas A2（ascend910b）和 Atlas A3（ascend910_93）系列产品。

## 调用说明

- aclnn 调用示例：[examples/test_aclnn_mlp_gather_elements.cpp](./examples/test_aclnn_mlp_gather_elements.cpp)

| 调用方式 | 调用样例 | 说明 |
| :--- | :--- | :--- |
| Kernel UT | [test_mlp_gather_elements.cpp](./tests/ut/op_kernel/test_mlp_gather_elements.cpp) | 通过 x86 CPU 仿真（ICPU）验证 kernel 逻辑正确性，覆盖单核/多核、行尾拆分与负索引场景。 |
| Infershape UT | [test_mlp_gather_elements_infershape.cpp](./tests/ut/op_host/test_mlp_gather_elements_infershape.cpp) | 验证输出 shape/dtype 推导。 |

## 编译与部署

```bash
# 在 ops-nn 仓根目录
# 仅编译算子 kernel
bash build.sh --opkernel --experimental --soc=ascend910b --ops=mlp_gather_elements

# 编译并运行单元测试
bash build.sh -u --opkernel --experimental --soc=ascend910b --ops=mlp_gather_elements   # kernel 功能 UT
bash build.sh -u --ophost --experimental --soc=ascend910b --ops=mlp_gather_elements      # infershape UT
```

## 贡献说明

| 贡献者 | 贡献方 | 贡献算子 | 贡献时间 | 贡献内容 |
| :--- | :--- | :--- | :--- | :--- |
| Meituan | 美团 | MlpGatherElements | 2026/10/15 | 新增最后一维 gather（含负索引取模归一）算子。 |
