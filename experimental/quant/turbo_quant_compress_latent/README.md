# TurboQuantCompressLatent

## 功能说明

把 MLA 的 KV latent 按 token 压缩为 TurboQuant 4bit 量化索引，并单独返回每 token 的 L2 scale。输入 `latent` 要求已完成 signed Hadamard 旋转且未归一化。

对每个 token：

$$
\text{norm}_i = \sqrt{\sum_{d} \text{latent}_{i,d}^2 + 10^{-16}}
$$

$$
u_{i,d} = \frac{\text{latent}_{i,d}}{\text{norm}_i}
$$

$$
\text{nibble}_{i,d} = \sum_{b=0}^{14} \left[u_{i,d} \ge \frac{\text{centroids}_b + \text{centroids}_{b+1}}{2}\right]
$$

$$
y_{i,k} = \text{nibble}_{i,2k} \mid (\text{nibble}_{i,2k+1} \ll 4)
$$

`scale_i = norm_i`，类型为 float16。

## 参数说明

| 参数 | 输入/输出 | 描述 | 数据类型 |
| --- | --- | --- | --- |
| latent | 输入 | shape 为 `[numTokens, headDim]`，仅支持 2D；`headDim` 当前仅支持 512。仅支持 FLOAT32，不支持 FLOAT16/BFLOAT16。 | FLOAT32 |
| centroids | 输入 | 16 个升序排列的 Lloyd-Max 码本中心。 | FLOAT32 |
| y | 输出 | shape 为 `[numTokens, headDim / 2]`，按低 nibble 在前的顺序保存 4bit 索引。 | UINT8 |
| scale | 输出 | shape 为 `[numTokens]`，保存每 token 的 L2 norm。 | FLOAT16 |

## 约束说明

- `centroids` 元素总数必须为 16，且必须升序排列；算子内部不排序。
- `latent` 仅支持 FLOAT32；不支持 FLOAT16 或 BFLOAT16。`centroids` 固定使用 FLOAT32，不要求与 `latent` 对齐。
- `headDim` 当前仅支持 512。
- `scale` 使用 float16 存储。若 L2 norm 超过 65504，scale 为 `+INF`，读取侧无法还原原幅值。
- 包含 NaN 或 INF 的行为与归一化流程一致：NaN token 的量化索引为 0，scale 为 NaN；INF token 的 scale 为 `+INF`。

## 调用说明

| 调用方式 | 样例 |
| --- | --- |
| aclnn 接口 | [test_aclnn_turbo_quant_compress_latent](examples/test_aclnn_turbo_quant_compress_latent.cpp) |
| PyTorch 接口 | [turbo_quant_compress_latent](torch_extension/turbo_quant_compress_latent.py) |
| 图模式 | [graph_convert_turbo_quant_compress_latent](torch_extension/graph_convert_turbo_quant_compress_latent.py) |
