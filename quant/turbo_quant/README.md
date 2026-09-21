# TurboQuant

源码路径：[quant/turbo_quant](https://gitcode.com/cann/ops-nn/tree/master/quant/turbo_quant)

## 产品支持情况

| 产品 | 是否支持 |
| --- | --- |
| Atlas A3 训练系列产品/Atlas A3 推理系列产品 | 支持 |
| Atlas A2 训练系列产品/Atlas A2 推理系列产品 | 支持 |
| Ascend 950PR/Ascend 950DT | 不支持 |
| Atlas 训练系列产品 | 不支持 |
| Atlas 推理系列产品 | 不支持 |
| Atlas 200I/500 A2 推理产品 | 不支持 |

## 功能说明

TurboQuant 将 MLA 的 KV latent 按 token 归一化后量化为 4bit codebook 索引，并单独输出每个 token 的 L2 norm `scale`。输入 `latent` 应已完成 signed Hadamard 旋转，但不能预先归一化。

对第 `i` 个 token，算子先计算：

$$
scale_i = norm_i = \sqrt{\sum_d latent_{i,d}^2 + 10^{-16}}
$$

然后使用 `norm_i` 归一化，并根据相邻 codebook 中心点的中点选择最近的 4bit 索引。相邻两个维度的索引打包到一个字节中，低 nibble 保存偶数维索引，高 nibble 保存奇数维索引。

`y` 的逻辑元素是 4bit 索引，但 ACLNN/CANN Tensor 没有可直接输出的 `UINT4` 数据类型，因此物理存储类型为 `UINT8`；`y` 的最后一维为 `headDim / 2`。`scale` 使用 `FLOAT16` 存储。

## 参数说明

| 参数名 | 输入/输出 | 描述 | 数据类型 | 数据格式 | 维度(shape) |
| --- | --- | --- | --- | --- | --- |
| latent | 输入 | 已完成 signed Hadamard 旋转、未归一化的 KV latent | FLOAT32 | ND | `[numTokens, 512]` |
| centroids | 输入 | 按升序排列的 16 个 Lloyd-Max codebook 中心点 | FLOAT32 | ND | `[16]` |
| y | 输出 | 两个 4bit 索引打包后的量化结果，低 nibble 在前 | UINT8 | ND | `[numTokens, 256]` |
| scale | 输出 | 每个 token 的 L2 norm | FLOAT16 | ND | `[numTokens]` |

## 约束说明

- `latent` 仅支持 FLOAT32；不支持 FLOAT16 和 BFLOAT16。
- `centroids` 固定为 FLOAT32、1D `[16]` Tensor，不要求与 `latent` 使用相同 dtype。
- 当前仅支持 `headDim = 512`，`numTokens` 不得超过 Tiling 数据使用的 UINT32 范围。
- `centroids` 必须按升序排列，算子内部不会重新排序。
- 正常模型输入的 L2 norm 通常远小于 FLOAT16 最大有限值 `65504`；但算子不对 `latent` 数值范围做校验或裁剪。极端输入可能使 `scale` 转换为 `+INF`，读取侧无法仅凭该 scale 还原原始幅值。
- 算子默认提供确定性计算。

## 调用说明

### ACLNN API

- 接口文档：[aclnnTurboQuant](docs/aclnnTurboQuant.md)
- 调用示例：[test_aclnn_turbo_quant.cpp](examples/test_aclnn_turbo_quant.cpp)

### GE 图模式

- 算子定义：[turbo_quant_proto.h](op_graph/turbo_quant_proto.h)

### PyTorch API

- 接口文档：[turbo_quant](../../torch_extension/cann_ops_nn/docs/zh/turbo_quant.md)
- 图模式转换实现：[graph_convert_turbo_quant.py](torch_extension/graph_convert_turbo_quant.py)
