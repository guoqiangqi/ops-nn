# BatchNorm3D

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 950PR&950DT系列产品</term>   |     √    |

> 本 arch35 实现注册 `ascend950` 与 `ascend350`（见 `op_host/batch_norm3_d_def.cpp` 与 `CMakeLists.txt` 的 `SUPPORT_COMPUTE_UNIT`）。
> A2（canndev）的 `NDC1HWC0` 物理排布不在本次支持范围内。

## 功能说明

BatchNorm3D对5D输入张量做批归一化，支持训练和推理模式。

计算公式：

```text
y = (x - mean) / sqrt(variance + epsilon) * scale + offset
```

训练模式下，`mean`和`variance`由输入批次按通道对`N/D/H/W`维归约得到；推理模式下使用输入`mean`和`variance`。

## 支持范围

- 输入：5D张量，逻辑格式 `NCDHW`、`NDHWC`；数据类型 `float16`、`float32`。
- 统计参数：`scale`、`offset`、`mean`、`variance` 为一维 `float32`，长度等于通道数。
- 输出：`y` 形状与 `x` 一致；`batch_mean`、`batch_variance`、`reserve_space_1`、`reserve_space_2` 为一维 `float32`，长度等于通道数，均为必选输出。
- `NDC1HWC0` 物理排布未实现；`aclnn` 接口未交付（`CMakeLists.txt` 中 `ACLNNTYPE=aclnn_exclude`）。

## 参数说明

|参数名|输入/输出|数据类型|数据格式|描述|
|---|---|---|---|---|
|x|输入|FLOAT16、FLOAT32|NCDHW、NDHWC|5D输入，通道维与`scale`一致。|
|scale|输入|FLOAT32|ND|缩放系数，长度等于通道数。|
|offset|输入|FLOAT32|ND|偏置，长度等于通道数。|
|mean|输入|FLOAT32|ND|推理模式使用，训练模式可为空。|
|variance|输入|FLOAT32|ND|推理模式使用，训练模式可为空。|
|y|输出|FLOAT16、FLOAT32|NCDHW、NDHWC|输出，形状与`x`一致。|
|batch_mean|输出|FLOAT32|ND|均值输出，长度等于通道数。|
|batch_variance|输出|FLOAT32|ND|方差输出，长度等于通道数。|
|reserve_space_1|输出|FLOAT32|ND|辅助输出，长度等于通道数。|
|reserve_space_2|输出|FLOAT32|ND|辅助输出，长度等于通道数。|
|epsilon|属性|FLOAT32|-|防止除零的小数，默认值为0.0001。未限定正负；当`variance + epsilon <= 0`时结果由硬件对异常输入的处理决定（实测可能得到0、NaN或±inf），此时数值比对不具判定意义。|
|data_format|属性|STRING|-|取值为`NCDHW`或`NDHWC`，默认值为`NCDHW`；其他取值会被拒绝。张量的实际物理排布以`x`的描述符为准。|
|is_training|属性|BOOL|-|是否为训练模式，默认值为true。|

## 约束说明

- 当前实现支持`NCDHW`、`NDHWC`逻辑格式；`NDC1HWC0`物理排布不在支持范围内。
- `scale`、`offset`、`mean`、`variance`均为一维张量，长度需等于通道数。
- `reserve_space_1`、`reserve_space_2`为必选输出，不能省略。
- 空张量不支持：`x` 任一维为 0 时算子拒绝（tiling 返回 `INVALID_TILING`，图模式在形状校验阶段报错）。
- 支持动态 shape：属性维使用 -1 表示未知维度，由 Host 的 InferShape 透传；执行阶段按具体 shape 校验，任一维必须大于 0。
- 训练模式下归约元素个数为 1（`N*D*H*W == 1`）时，无偏方差无定义，`batch_variance` 输出为 NaN。

## 调用说明

| 调用方式 | 样例代码 | 说明 |
| --- | --- | --- |
| GE图模式 | [test_geir_batch_norm3d](examples/test_geir_batch_norm3d.cpp) | 通过[算子IR](op_graph/batch_norm3d_proto.h)构图方式调用BatchNorm3D算子。 |
