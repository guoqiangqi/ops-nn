# BatchNormGrad

## 产品支持情况

| 产品 | 是否支持 |
| :--- | :---: |
| <term>Ascend 950PR&950DT系列产品</term> | √ |

上表依据本机安装的 CANN 包：`ascend950` 的 `ops_nn` 目录下有 BatchNormGrad 的 kernel 配置。`ascend350`、`ascend960dt` 在本机包中不可观测，其支持情况不以仓内 config 目录有无推断。

## 功能说明

- 算子功能：计算 BatchNorm 的反向传播梯度，输出输入 x 的梯度以及对 scale、offset 的梯度。
- 输入 y_backprop、x 支持 FLOAT、FLOAT16、BF16，其余输入输出为 FLOAT。

## 参数说明

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
| :--- | :--- | :--- | :--- | :--- |
| y_backprop | 输入 | 输出梯度的反向传播值。 | FLOAT、FLOAT16、BF16 | NCDHW、NCHW、NHWC、NDHWC |
| x | 输入 | 前向计算的输入。 | FLOAT、FLOAT16、BF16 | NCDHW、NCHW、NHWC、NDHWC |
| scale | 输入 | 前向计算的缩放参数。 | FLOAT | ND |
| reserve_space_1 | 输入 | 前向保留的均值。 | FLOAT | ND |
| reserve_space_2 | 输入 | 前向保留的方差。 | FLOAT | ND |
| reserve_space_3 | 可选输入 | 前向保留的中间结果。 | FLOAT | ND |
| x_backprop | 输出 | 输入 x 的梯度。 | FLOAT、FLOAT16、BF16 | NCDHW、NCHW、NHWC、NDHWC |
| scale_backprop | 输出 | scale 的梯度。 | FLOAT | ND |
| offset_backprop | 输出 | offset 的梯度。 | FLOAT | ND |
| reserve_space_4 | 输出 | 反向保留的中间结果。 | FLOAT | ND |
| reserve_space_5 | 输出 | 反向保留的中间结果。 | FLOAT | ND |
| epsilon | 属性 | 数值稳定性参数，默认 1e-4。 | FLOAT | - |
| data_format | 属性 | 数据排布，支持 NCDHW、NCHW、NHWC、NDHWC，默认 NHWC。 | STRING | - |
| is_training | 属性 | 是否为训练模式，默认 true。 | BOOL | - |
| output_mask | 属性 | 输出掩码，默认 {true, false, false}。 | LIST_BOOL | - |

## 约束说明

- 输入 y_backprop、x 支持 NCDHW、NCHW、NHWC、NDHWC 四种格式，其余输入与输出为 ND。
- reserve_space_3 为可选输入。
- 属性 data_format 取值为 NCHW、NHWC、NCDHW、NDHWC，默认 NHWC；传入其他格式时报错。

## 调用说明

| 调用方式 | 样例代码 | 说明 |
| :--- | :--- | :--- |
| GE图模式 | - | 通过[算子IR](./op_graph/batch_norm_grad_proto.h)构图方式调用BatchNormGrad算子 |
| TensorFlow | - | 通过 FusedBatchNormGradV3 接口调用BatchNormGrad算子 |

本算子暂无 examples 样例目录；接口与约束见 op_graph/batch_norm_grad_proto.h。
