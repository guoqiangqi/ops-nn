# turbo_quant

## 产品支持情况

<!-- npu="950" id1 -->
- <term>Ascend 950PR/Ascend 950DT</term>：不支持
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>：支持
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>：支持
<!-- end id3 -->
<!-- npu="310b" id4 -->
- <term>Atlas 200I/500 A2 推理产品</term>：不支持
<!-- end id4 -->
<!-- npu="310p" id5 -->
- <term>Atlas 推理系列产品</term>：不支持
<!-- end id5 -->
<!-- npu="910" id6 -->
- <term>Atlas 训练系列产品</term>：不支持
<!-- end id6 -->

## 功能说明

`turbo_quant` 将 MLA 的 KV latent 按 token 归一化后量化为 4bit codebook 索引，并返回每个 token 的 L2 norm。输入 `latent` 应已完成 signed Hadamard 旋转，但不能预先归一化。

输出 `y` 的逻辑元素为 4bit 索引，低 nibble 在前；由于 Tensor 没有 `torch.uint4`，实际 dtype 为 `torch.uint8`，shape 为 `[numTokens, 256]`。输出 `scale` 的 dtype 为 `torch.float16`，shape 为 `[numTokens]`。

## 函数原型

```python
import torch
import cann_ops_nn

cann_ops_nn.turbo_quant(
    latent: torch.Tensor,
    centroids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]
```

也可以直接使用已注册的 PyTorch 算子：

```python
torch.ops.cann_ops_nn.turbo_quant(latent, centroids)
```

## 参数说明

| 参数名 | 参数类型 | 可选/必选 | 描述 | 数据类型 | shape |
| --- | --- | --- | --- | --- | --- |
| `latent` | `torch.Tensor` | 必选 | 已完成 signed Hadamard 旋转、未归一化的输入 latent | `torch.float32` | `[numTokens, 512]` |
| `centroids` | `torch.Tensor` | 必选 | 按升序排列的 Lloyd-Max codebook 中心点 | `torch.float32` | `[16]` |

## 返回值说明

| 返回值 | 类型 | 描述 | 数据类型 | shape |
| --- | --- | --- | --- | --- |
| `y` | `torch.Tensor` | 两个逻辑 4bit 索引打包到一个字节，低 nibble 在前 | `torch.uint8` | `[numTokens, 256]` |
| `scale` | `torch.Tensor` | 每个 token 的 L2 norm | `torch.float16` | `[numTokens]` |

## 约束说明

- `latent` 仅支持 `torch.float32`；不支持 `torch.float16` 和 `torch.bfloat16`。
- `centroids` 固定为 `torch.float32`、1D `[16]`，不要求与 `latent` dtype 对齐；调用方必须保证其按升序排列。
- 当前仅支持 `headDim=512`，`numTokens` 不得超过 UINT32 Tiling 字段的最大值。
- 输入和输出必须位于 NPU；不支持非连续 Tensor。
- 算子默认提供确定性计算。
- 正常模型输入的 L2 norm 通常远小于 `65504`。算子不对输入范围做裁剪，极端输入可能使 `scale` 转换为 `+INF`。

## 确定性说明

给定相同的 `latent`、`centroids` 和设备环境，算子不使用随机数，默认输出确定。FP32 归一化和 codebook 比较在相同执行条件下产生相同的 `y` 和 `scale`。

## 调用示例

### 单算子模式

```python
import torch
import torch_npu
import cann_ops_nn

latent = torch.randn((2, 512), dtype=torch.float32, device="npu")
centroids = torch.linspace(-1.0, 1.0, 16, dtype=torch.float32, device="npu")
y, scale = cann_ops_nn.turbo_quant(latent, centroids)
```

### TorchAir 图模式

```python
import torch
import torch_npu
import torchair
import cann_ops_nn


class Model(torch.nn.Module):
    def forward(self, latent, centroids):
        return cann_ops_nn.turbo_quant(latent, centroids)


latent = torch.randn((2, 512), dtype=torch.float32, device="npu")
centroids = torch.linspace(-1.0, 1.0, 16, dtype=torch.float32, device="npu")
config = torchair.CompilerConfig()
backend = torchair.get_npu_backend(compiler_config=config)
model = torch.compile(Model(), backend=backend, dynamic=True)
y, scale = model(latent, centroids)
```
