# GroupNorm

## 产品支持情况

| 产品 | 是否支持 |
| :--- | :---: |
| <term>Ascend 950PR/Ascend 950DT</term> | √ |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term> | × |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> | × |
| <term>Atlas 200I/500 A2 推理产品</term> | × |
| <term>Atlas 推理系列产品</term> | × |
| <term>Atlas 训练系列产品</term> | × |

## 功能说明

- 算子功能：将输入Tensor的channel维划分为若干组，在每个样本的每个组内计算均值和
  总体方差，再执行归一化和逐channel仿射变换。GroupNorm不依赖batch维统计量，适合
  batch size较小的训练和推理场景。
- 输入布局：输入按`(N, C, *)`解释，`*`表示0个或多个空间维。空间维在计算时展平。
- 计算公式：设group数为`G`，每组元素数为`M=(C/G)*product(*)`。对第`n`个样本、
  第`g`个组，有：

  $$
  mean_{n,g}=\frac{1}{M}\sum_{i=1}^{M}x_i
  $$

  $$
  var_{n,g}=\frac{1}{M}\sum_{i=1}^{M}(x_i-mean_{n,g})^2
  $$

  $$
  rstd_{n,g}=\frac{1}{\sqrt{var_{n,g}+eps}}
  $$

  $$
  y_{n,c,*}=(x_{n,c,*}-mean_{n,g})\times rstd_{n,g}\times gamma_c+beta_c
  $$

## 参数说明

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
| :--- | :--- | :--- | :--- | :--- |
| x | 输入 | 待归一化的输入，对应公式中的`x`。shape为`(N, C, *)`，维度为2-8。 | FLOAT32、FLOAT16、BFLOAT16 | ND |
| gamma | 可选输入 | 逐channel缩放参数，对应公式中的`gamma`。可省略，省略时按长度为C的全1Tensor处理；非空时为一维Tensor，元素数量为C。 | FLOAT32、FLOAT16、BFLOAT16 | ND |
| beta | 可选输入 | 逐channel偏移参数，对应公式中的`beta`。可省略，省略时按长度为C的全0Tensor处理；非空时为一维Tensor，元素数量为C。 | FLOAT32、FLOAT16、BFLOAT16 | ND |
| num_groups | 必选属性 | channel维的分组数量，对应公式中的`G`。取值大于0，且C必须可以被num_groups整除。 | INT | - |
| data_format | 可选属性 | 数据格式标识，默认值为`NHWC`。当前为保留属性，不改变按`(N, C, *)`解释输入的计算逻辑。 | STRING | - |
| eps | 可选属性 | 加到方差上的数值稳定项，对应公式中的`eps`，默认值为`1e-5`。 | FLOAT | - |
| is_training | 可选属性 | 训练模式标识，默认值为`true`。当前为保留属性，计算始终使用本次输入的统计量。 | BOOL | - |
| y | 输出 | 归一化和仿射变换结果，对应公式中的`y`，shape和数据类型与x相同。 | FLOAT32、FLOAT16、BFLOAT16 | ND |
| mean | 输出 | 每个样本、每个组的均值，shape为`(N, num_groups)`，数据类型与x相同。 | FLOAT32、FLOAT16、BFLOAT16 | ND |
| variance | 输出 | 每个样本、每个组的标准差倒数，shape为`(N, num_groups)`，数据类型与x相同。 | FLOAT32、FLOAT16、BFLOAT16 | ND |

- <term>Ascend 950PR/Ascend 950DT</term>底层算子支持以下五种类型组合：

  | x | gamma/beta | y/mean/variance |
  | --- | --- | --- |
  | FLOAT32 | FLOAT32 | FLOAT32 |
  | FLOAT16 | FLOAT16 | FLOAT16 |
  | BFLOAT16 | BFLOAT16 | BFLOAT16 |
  | FLOAT16 | FLOAT32 | FLOAT16 |
  | BFLOAT16 | FLOAT32 | BFLOAT16 |

  后两种为图模式和L0调用使用的混合仿射（mixed affine）组合。低精度输入和仿射参数在Vector寄存器中转换为
  FLOAT32完成统计与归一化，三个输出仍跟随x的数据类型。该类型集合与GroupNormSilu底层算子的输入
  组合保持一致，但保留GroupNorm自身的输出类型契约。
- aclnn接口要求self、非空gamma、非空beta和三个输出的数据类型相同，不开放混合仿射组合。

## 约束说明

- x按`(N, C, *)`解释，C必须可以被num_groups整除。
- gamma和beta不为空时必须为一维，元素数量为C，且二者数据类型相同。
- gamma和beta的数据类型必须与x相同；Ascend 950图模式下，当x为FLOAT16或BFLOAT16时也可以为FLOAT32。
- gamma为空时按长度为C的全1Tensor处理，beta为空时按长度为C的全0Tensor处理。
- aclnn接口支持空Tensor。self为空时，y为空，mean输出0，rstd输出NaN。
- aclnn接口支持非连续Tensor，会在内部完成连续化和输出回写。
- aclnn接口支持ND、NCL、NCHW、NCDHW格式，不支持私有格式、NHWC、HWCN和NDHWC格式。
- GroupNorm始终使用当前输入的统计量，不维护训练阶段的running mean或running variance。
- aclnnGroupNorm默认确定性实现。

## 调用说明

| 调用方式 | 样例代码 | 说明 |
| --- | --- | --- |
| aclnn接口 | [test_aclnn_GroupNorm](examples/test_aclnn_GroupNorm.cpp) | 通过[aclnnGroupNorm](docs/aclnnGroupNorm.md)接口调用GroupNorm算子。 |
| 图模式 | - | 通过[算子IR](op_graph/group_norm_proto.h)构图调用GroupNorm算子。 |
