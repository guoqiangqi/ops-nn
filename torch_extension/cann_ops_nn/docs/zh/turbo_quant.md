# turbo_quant

## 功能说明

将 MLA 推理的 KV latent 按 token 量化为 TurboQuant 4bit 索引，并分别返回打包后的 `y` 和每个 token 的 `scale`。

输入 `latent` 必须是已完成 signed Hadamard 旋转且未归一化的二维 FLOAT32 Tensor，当前仅支持末维为 512。FLOAT16 和 BFLOAT16 latent 不支持。`centroids` 必须是包含 16 个升序 FLOAT32 元素的 Tensor。

输出为：

- `y`：UINT8，shape 为 `[numTokens, 256]`，每个字节保存两个 4bit 索引，低 nibble 对应偶数维。逻辑索引是 4bit，但 ACLNN/CANN Tensor 没有可直接输出的 `UINT4` 数据类型，因此物理存储类型为 UINT8。
- `scale`：FLOAT16，shape 为 `[numTokens]`，保存每个 token 的 L2 norm。

## 调用方式

```python
from cann_ops_nn.quant.turbo_quant import turbo_quant

y, scale = turbo_quant(latent, centroids)
```

也可以通过 `torch.ops.cann_ops_nn.turbo_quant` 调用同一接口。图模式转换入口为 `convert_turbo_quant`。

## 约束说明

- `latent` 仅支持 FLOAT32，不支持 FLOAT16 或 BFLOAT16。
- `centroids` 固定使用 FLOAT32，不要求与 `latent` 的 dtype 对齐。
- `centroids` 元素总数必须为 16，并且必须按升序排列；算子内部不排序。
- 当前仅支持 `headDim = 512`。
