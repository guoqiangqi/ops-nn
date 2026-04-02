# TensorScatterUpdate

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 950PR/Ascend 950DT</term>                       |    √     |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>     |    √     |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>     |    √     |
| <term>Atlas 200I/500 A2 推理产品</term>                      |    ×     |
| <term>Atlas 推理系列产品</term>                              |    √     |
| <term>Atlas 训练系列产品</term>                              |    √     |

## 功能说明

算子功能：根据 `indices` 指定的位置，用 `updates` 中的数据更新输入张量 `x`，并返回更新后的张量 `y`。

## 参数说明

| 参数名 | 输入/输出 | 描述 | 数据类型 | 数据格式 |
| :--- | :--- | :--- | :--- | :--- |
| `x` | 输入 | 待更新的输入张量。 | `COMPLEX128`、`COMPLEX64`、`DOUBLE`、`FLOAT`、`FLOAT16`、`INT16`、`INT32`、`INT64`、`INT8`、`QINT16`、`QINT32`、`QINT8`、`QUINT16`、`QUINT8`、`UINT16`、`UINT32`、`UINT64`、`UINT8`、`BOOL` | `ND` |
| `indices` | 输入 | 更新位置索引。最后一维表示索引深度。 | `INT32`、`INT64` | `ND` |
| `updates` | 输入 | 用于写回到 `x` 的更新数据。 | 与 `x` 相同 | `ND` |
| `y` | 输出 | 更新后的输出张量。 | 与 `x` 相同 | `ND` |

## 约束说明

- `indices` 的维度至少为 2。
- `indices.shape[-1]` 不能大于 `x` 的 rank。
- `updates` 的外层形状需与 `indices` 去掉最后一维后的形状一致，内层形状需与 `x` 对应切片形状一致。

## 调用说明

| 调用方式 | 样例代码 | 说明 |
| :--- | :--- | :--- |
| 图模式调用 | [test_geir_tensor_scatter_update](./examples/test_geir_tensor_scatter_update.cpp) | 通过 [算子 IR](./op_graph/tensor_scatter_update_proto.h) 构图方式调用 `TensorScatterUpdate`。 |
