# MaxPoolExt2

## 产品支持情况

| 产品 | 是否支持 |
|:--|:--:|
| <term>Ascend 950PR/Ascend 950DT</term> | √ |

## 功能说明

MaxPoolExt2 对四维输入张量的空间维度执行二维最大池化，兼容 TensorFlow MaxPoolV2 语义。算子支持 NHWC、NCHW 两种数据格式，以及 SAME、VALID 两种填充模式。

- SAME：`H_out = ceil(H_in / stride_h)`，`W_out = ceil(W_in / stride_w)`。
- VALID：`H_out = ceil((H_in - kernel_h + 1) / stride_h)`，`W_out = ceil((W_in - kernel_w + 1) / stride_w)`；窗口无法形成时输出对应维度为 0。

## 参数说明

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
|:--|:--:|:--|:--|:--:|
| x | 输入 | 四维输入张量。 | FLOAT16、FLOAT、INT8、INT16、INT32、INT64、UINT8、UINT16 | ND |
| ksize | 属性 | 长度为 4 的池化窗口大小。 | ListInt | - |
| strides | 属性 | 长度为 4 的窗口移动步长，空间维步长必须大于 0。 | ListInt | - |
| padding | 属性 | 填充模式，取值为 `SAME` 或 `VALID`。 | String | - |
| data_format | 属性 | 数据格式，取值为 `NHWC` 或 `NCHW`，默认 `NHWC`。 | String | - |
| y | 输出 | 最大池化结果，数据类型与输入一致。 | FLOAT16、FLOAT、INT8、INT16、INT32、INT64、UINT8、UINT16 | ND |

## 约束说明

- 输入必须为四维张量。
- `ksize` 和 `strides` 的长度必须为 4；批次维和通道维不参与池化。
- `padding` 仅支持 `SAME`、`VALID`。
- `data_format` 仅支持 `NHWC`、`NCHW`。
- 本算子复用 MaxPoolV3 的 Ascend 950 kernel 与 tiling 实现。

## 调用说明

当前交付提供图算子原型、host 注册、shape/type 推导和 AI Core kernel；未提供 ACLNN 接口。
