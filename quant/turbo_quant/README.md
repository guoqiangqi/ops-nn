# TurboQuant

源码路径：[quant/turbo_quant](https://gitcode.com/cann/ops-nn/tree/master/quant/turbo_quant)

## 产品支持情况

| 产品 | 是否支持 |
| :--- | :---: |
| <term>Ascend 950PR/Ascend 950DT</term> | × |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term> | √ |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> | √ |
| <term>Atlas 200I/500 A2 推理产品</term> | × |
| <term>Atlas 推理系列产品</term> | × |
| <term>Atlas 训练系列产品</term> | × |

## 功能说明

TurboQuant 将 MLA 的 KV latent 按 token 归一化后量化为 4bit codebook 索引，并单独输出每个 token 的 L2 norm `scale`。输入 `latent` 应已完成 signed Hadamard 旋转，但不能预先归一化。

对第 `i` 个 token，算子先计算：

$$
scale_i = norm_i = \sqrt{\sum_d latent_{i,d}^2 + 10^{-16}}
$$

归一化后的元素为：

$$
u_{i,d} = latent_{i,d} / scale_i
$$

根据相邻 codebook 中心点的中点选择索引：

$$
nibble_{i,d} = \sum_{b=0}^{14} [u_{i,d} \ge (centroids_b + centroids_{b+1}) / 2]
$$

相邻两个维度的索引打包到一个字节中，低 nibble 保存偶数维索引，高 nibble 保存奇数维索引：

$$
y_{i,k} = nibble_{i,2k} \mathbin{|} (nibble_{i,2k+1} \ll 4)
$$

## 参数说明

| 参数名 | 输入/输出 | 描述 | 数据类型 | 数据格式 | 维度(shape) |
| --- | --- | --- | --- | --- | --- |
| latent | 输入 | 已完成 signed Hadamard 旋转、未归一化的 KV latent | FLOAT32 | ND | `[numTokens, 512]` |
| centroids | 输入 | 按升序排列的 16 个 Lloyd-Max codebook 中心点 | FLOAT32 | ND | `[16]` |
| y | 输出 | 两个 4bit 索引打包后的量化结果，低 nibble 在前 | UINT8 | ND | `[numTokens, 256]` |
| scale | 输出 | 每个 token 的 L2 norm | FLOAT16 | ND | `[numTokens]` |

## 约束说明

- 算子默认提供确定性计算。

## 调用说明

| 调用方式 | 样例代码 | 说明 |
| --- | --- | --- |
| aclnn API | [test_aclnn_turbo_quant](./examples/test_aclnn_turbo_quant.cpp) | 通过[aclnnTurboQuant](./docs/aclnnTurboQuant.md)接口方式调用TurboQuant算子。 |
| GE图模式 | - | 通过[算子IR](./op_graph/turbo_quant_proto.h)构图方式调用TurboQuant算子。 |
| PyTorch API | - | 通过[turbo_quant](./docs/torchapi_turbo_quant.md)接口调用TurboQuant算子。 |
