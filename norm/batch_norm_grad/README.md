# BatchNormGrad

## 产品支持情况

| 产品 | 是否支持 |
| :--- | :---: |
| <term>Ascend 950PR&950DT系列产品</term> | √ |

本算子的 AICore 配置为 `ascend950`、`ascend350`、`ascend960dt`。其中 `ascend350`、`ascend960dt` 在《产品与AI处理器映射关系》中没有对应产品名，因此未在上表列出，支持情况待确认。

## 功能说明

- 算子功能：计算 BatchNorm 的反向传播梯度，输出输入 `x` 的梯度以及对 `scale`、`offset` 的梯度。
- 输入 `y_backprop`、`x` 支持 `DT_FLOAT`、`DT_FLOAT16`、`DT_BF16`，其余输入输出为 `DT_FLOAT`。

## 参数说明

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 |
| :--- | :--- | :--- | :--- |
| y_backprop | 输入 | 输出梯度的反向传播值 | FLOAT、FLOAT16、BF16 |
| x | 输入 | 前向计算的输入 | FLOAT、FLOAT16、BF16 |
| scale | 输入 | 前向计算的缩放参数 | FLOAT |
| reserve_space_1 | 输入 | 前向保留的均值 | FLOAT |
| reserve_space_2 | 输入 | 前向保留的方差 | FLOAT |
| reserve_space_3 | 可选输入 | 前向保留的中间结果 | FLOAT |
| x_backprop | 输出 | 输入 x 的梯度 | FLOAT、FLOAT16、BF16 |
| scale_backprop | 输出 | scale 的梯度 | FLOAT |
| offset_backprop | 输出 | offset 的梯度 | FLOAT |
| reserve_space_4 | 输出 | 反向保留的中间结果 | FLOAT |
| reserve_space_5 | 输出 | 反向保留的中间结果 | FLOAT |
| epsilon | 属性 | 数值稳定性参数，默认 1e-4 | FLOAT |
| data_format | 属性 | 数据排布，默认 NHWC | STRING |
| is_training | 属性 | 是否为训练模式，默认 true | BOOL |
| output_mask | 属性 | 输出掩码，默认 {true, false, false} | LIST_BOOL |

## 调用说明

| 调用方式 | 样例代码 | 说明 |
| :--- | :--- | :--- |
| GE图模式 | - | 通过[算子IR](./op_graph/batch_norm_grad_proto.h)构图方式调用BatchNormGrad算子 |

本算子暂无 examples 样例目录；接口与约束见 `op_graph/batch_norm_grad_proto.h`。
