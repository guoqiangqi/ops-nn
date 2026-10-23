# BatchNorm3D

## 产品支持情况

本目录构建的算子包支持以下产品。

| 产品 | 是否支持 |
| --- | --- |
| <term>Ascend 950PR&950DT系列产品</term> | √ |
| <term>Atlas A3系列产品</term> | × |
| <term>Atlas A2系列产品</term> | × |
| <term>Atlas 200I/500 A2推理产品</term> | × |
| <term>Atlas推理系列产品</term> | × |
| <term>Atlas训练系列产品</term> | × |

## 功能说明

BatchNorm3D对5D输入张量按通道做批归一化，支持训练和推理模式。

设每个通道包含$M=N\times D\times H\times W$个元素。训练模式计算通道均值$\mu$和有偏方差$v$：

$$
\mu=\frac{1}{M}\sum_{i=1}^{M}x_i,\qquad
v=\frac{1}{M}\sum_{i=1}^{M}(x_i-\mu)^2
$$

训练和推理模式均按以下公式计算输出；推理模式的$\mu$和$v$分别取自输入`mean`和`variance`。

$$
y=(x-\mu)\frac{1}{\sqrt{v+\text{epsilon}}}\times\text{scale}+\text{offset}
$$

训练模式的`batch_variance`输出无偏方差$vM/(M-1)$，`reserve_space_2`输出倒标准差$1/\sqrt{v+\text{epsilon}}$。当$M=1$时，`batch_variance`为NaN。

## 参数说明

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
| --- | --- | --- | --- | --- |
| x | 输入 | 5D输入张量，通道数为C。 | FLOAT16、FLOAT32 | NCDHW、NDHWC |
| scale | 输入 | 通道缩放系数，一维，长度为C。 | FLOAT32 | ND |
| offset | 输入 | 通道偏置，一维，长度为C。 | FLOAT32 | ND |
| mean | 可选输入 | 推理均值，一维，长度为C。推理时必填；训练时可省略，传入时不参与计算。 | FLOAT32 | ND |
| variance | 可选输入 | 推理方差，一维，长度为C。推理时必填；训练时可省略，传入时不参与计算。 | FLOAT32 | ND |
| y | 输出 | 归一化结果，shape、数据类型和数据格式与x一致。 | FLOAT16、FLOAT32 | NCDHW、NDHWC |
| batch_mean | 输出 | 一维，长度为C。训练时为批均值，推理时为输入mean。 | FLOAT32 | ND |
| batch_variance | 输出 | 一维，长度为C。训练时为无偏批方差，推理时为输入variance。 | FLOAT32 | ND |
| reserve_space_1 | 输出 | 一维，长度为C。训练时保存批均值供反向计算使用，推理时为输入mean。 | FLOAT32 | ND |
| reserve_space_2 | 输出 | 一维，长度为C。训练时保存倒标准差供反向计算使用，推理时为输入variance。 | FLOAT32 | ND |
| epsilon | 可选属性 | 平方根运算前加到方差上的值，默认值为0.0001。建议使用有限正数。 | FLOAT32 | - |
| data_format | 可选属性 | x的数据格式，支持NCDHW、NDHWC，必须与x的格式一致，默认值为NCDHW。 | STRING | - |
| is_training | 可选属性 | true表示训练，false表示推理，默认值为true。 | BOOL | - |

## 约束说明

- 运行时x的秩必须为5，每一维必须大于0，不支持空张量；NCDHW的通道轴为1，NDHWC的通道轴为4。
- 所有通道张量均为一维，长度等于C；训练模式下提供的mean、variance也必须满足该规格。
- 五个输出均为必选输出。`reserve_space_2`在训练和推理模式下含义不同。
- 输入按声明格式连续存储，不提供自定义stride接口。
- 动态图中的`-1`表示待确定维度，`[-2]`表示待确定秩；执行时必须给出满足上述约束的具体shape。
- epsilon未设置数值域拒绝检查；非正值或非有限值可能导致除零、无穷或NaN。推理时建议variance非负。
- shape和属性的合法性由图校验及tiling阶段检查；形状、类型推断回调本身不作为输入合法性判定接口。

## 调用说明

| 调用方式 | 调用样例 | 说明 |
| --- | --- | --- |
| GE图模式 | [test_geir_batch_norm3d](examples/test_geir_batch_norm3d.cpp) | 通过[算子IR](op_graph/batch_norm3d_proto.h)构图调用。 |

先安装CANN Toolkit和本目录编译生成的算子包，并加载相应的环境变量。在仓库根目录执行：

```bash
bash build.sh --run_example batch_norm3_d graph --soc=ascend950 -j8
```

环境配置和安装步骤见[编译指南](../../docs/zh/install/build.md)与[样例调用指南](../../docs/zh/invocation/quick_op_invocation.md)。样例无需命令行参数，使用一组FLOAT32、NCDHW训练输入，x的shape为`[2,3,4,5,6]`，所有输入元素均为2。预期y和均值输出均为2，`batch_variance`为0，`reserve_space_2`约为100。
