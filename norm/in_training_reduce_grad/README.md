# INTrainingReduceGrad

## 产品支持情况

| 产品 | 是否支持 |
|:-----|:-------:|
| <term>Ascend 950PR/Ascend 950DT</term> | √ |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term> | √ |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> | √ |
| <term>Atlas 200I/500 A2 推理产品</term> | √ |
| <term>Atlas 推理系列产品</term> | √ |
| <term>Atlas 训练系列产品</term> | √ |

## 功能说明

- 算子功能：实现Instance Normalization训练反向梯度计算。在深度学习训练中，前向阶段计算normalization的方差和均值，反向阶段根据损失对输入的梯度（dy）计算对原始输入的梯度（pd_x）。本算子接收前向缓存的方差、均值、残差缩放和偏置参数，计算规范化逆变换的完整梯度。
- 计算公式：

  $$
  \text{data\_sqrt} = \sqrt{\text{variance} + \epsilon}
  $$

  $$
  \text{multiplier} = -\frac{\text{res\_gamma}}{N \cdot \text{data\_sqrt}}
  $$

  $$
  \text{addend} = \frac{\text{mean}}{\text{data\_sqrt}} \cdot \frac{\text{res\_gamma}}{N} - \frac{\text{res\_beta}}{N}
  $$

  $$
  \text{coef} = \text{dy} + \text{multiplier} \cdot x + \text{addend}
  $$

  $$
  \text{mul\_scale} = \frac{\text{gamma}}{\text{data\_sqrt}}
  $$

  $$
  \text{pd\_x} = \text{coef} \cdot \text{mul\_scale}
  $$

  其中 $N$ 为空间维度元素数（$H \times W$），$\epsilon$ 为防除零小常数（1e-6），$\text{variance}$ 和 $\text{mean}$ 为前向阶段缓存的统计量，$\text{res\_gamma}$ 和 $\text{res\_beta}$ 为残差缩放和偏置，$\text{gamma}$ 为可学习缩放参数。

## 参数说明

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
|:-------|:--------------|:-----|:--------|:--------|
| dy | 输入 | 损失对规范化后输出的梯度。 | FLOAT16、FLOAT | NCHW、NHWC |
| x | 输入 | 前向阶段的原始输入。shape与dy一致。 | FLOAT16、FLOAT | NCHW、NHWC |
| variance | 输入 | 前向阶段缓存的方差，通道维度张量。 | FLOAT | NCHW、NHWC |
| mean | 输入 | 前向阶段缓存的均值，通道维度张量。 | FLOAT | NCHW、NHWC |
| res_gamma | 输入 | 残差缩放参数，通道维度张量。 | FLOAT | NCHW、NHWC |
| res_beta | 输入 | 残差偏置参数，通道维度张量。 | FLOAT | NCHW、NHWC |
| gamma | 输入 | 可学习缩放参数，通道维度张量。 | FLOAT | NCHW、NHWC |
| pd_x | 输出 | 对原始输入 x 的梯度。shape和dtype与dy一致。 | FLOAT16、FLOAT | NCHW、NHWC |

## 约束说明

- dy和x的shape和数据类型必须完全一致。
- variance、mean、res_gamma、res_beta、gamma的shape必须一致，且为通道维度张量：NCHW格式下shape为[N, C, 1, 1]，NHWC格式下shape为[N, 1, 1, C]。仅支持通道张量（空间维为1）沿空间维广播到dy，不支持其他broadcast组合。
- 输入rank必须为4，仅支持 4 维 NCHW/NHWC 输入。
- 本算子为Instance Norm训练反向链路的第二段（ReduceGrad），前置算子必须为INTrainingUpdateGrad：其输出res_gamma/res_beta作为本算子的输入。
- 不满足上述约束（如dy与x的shape不一致、通道张量shape不一致或空间维不为1、rank不为4、dtype不在支持列表、format非NCHW/NHWC）时，算子报错返回（shape_mismatch，见spec error_codes）。
- 支持动态shape（-1未知维，含动态rank图-2场景）：Tiling阶段运行时读取实际shape进行校验与切分，InferShape输出shape随输入自适应；rank固定为4，非4D输入报错返回。
- FP16输入时，内部计算提升到FP32进行，输出再转回FP16（CAST_RINT），以保证梯度计算精度。
- 支持空Tensor（任一维度为0，含N/C/H/W=0）：Tiling阶段识别空输入后设置空tensor专用TilingKey，BlockDim=1，kernel不执行计算，直接返回空输出。
- 算子默认确定性实现，相同输入产生相同输出。

## 调用说明

| 调用方式 | 调用样例 | 说明 |
|:--------|:--------|:-----|
| 图模式调用 | [test_geir_in_training_reduce_grad](examples/test_geir_in_training_reduce_grad.cpp) | 通过[算子IR](op_graph/in_training_reduce_grad_proto.h)构图方式调用INTrainingReduceGrad算子。 |
