# turboquant_compress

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

将MLA推理的KV latent逐token归一化，使用16个码本中心量化为4bit索引，打包后附加FLOAT16 scale。模式0输出320字节原始范数布局，模式1输出258字节码本范数修正布局。计算公式和字节布局见[TurboquantCompress](../../../../quant/turboquant_compress/README.md#功能说明)。

## 函数原型

```python
cann_ops_nn.turboquant_compress(latent, centroids, output_mode=0) -> torch.Tensor
```

也可通过`torch.ops.cann_ops_nn.turboquant_compress`调用同一接口。

## 参数说明

| 参数名 | 参数类型 | 可选/必选 | 描述 | 数据类型 | 维度(shape) |
| --- | --- | --- | --- | --- | --- |
| latent | Tensor | 必选 | 旋转后且未归一化的KV latent，`numTokens`可为0，支持非连续Tensor。 | float32 | [numTokens, 512] |
| centroids | Tensor | 必选 | 共16个元素的码本，按展平顺序升序排列，不支持空Tensor，支持非连续Tensor。 | float32 | 元素总数为16，推荐[16] |
| output_mode | int | 可选 | 输出模式，取值为0或1，默认值为0。 | - | - |

## 返回值说明

| 参数名 | 参数类型 | 可选/必选 | 描述 | 数据类型 | 维度(shape) |
| --- | --- | --- | --- | --- | --- |
| slot | Tensor | 必选 | 连续的压缩结果。模式0的`slotSize`为320，模式1为258；`numTokens=0`时返回空Tensor。 | uint8 | [numTokens, slotSize] |

## 约束说明

- 该接口用于推理场景，不提供反向梯度实现。`latent`和`centroids`应位于同一NPU。
- 支持单算子调用；提供TorchAir GE Converter，使用图模式时需安装兼容的TorchAir。当前图模式实机验证状态见[测试指南](../../../../quant/turboquant_compress/tests/test_guide.md)。
- 调用前安装匹配设备的CANN、自定义算子包、TorchNPU及`cann_ops_nn`扩展，并配置算子包环境。安装步骤参见[扩展说明](../../../README.md)。
- signed Hadamard旋转由调用方完成，码本顺序、解码布局、非有限输入及浮点舍入约束见[算子约束](../../../../quant/turboquant_compress/README.md#约束说明)。

## 确定性计算

- 确定性说明：默认支持确定性计算。同一平台、设备、软件版本和相同输入下结果一致；跨后端按位一致性需另行验证。

## 调用示例

### 单算子模式

```python
import torch
import torch_npu
import cann_ops_nn

torch.npu.set_device(0)
# 演示数据直接表示量化基中的latent，真实业务应先完成signed Hadamard旋转。
latent = torch.full((2, 512), 0.01, dtype=torch.float32, device="npu:0")
centroids = torch.linspace(-0.12, 0.12, 16, dtype=torch.float32, device="npu:0")
slot = cann_ops_nn.turboquant_compress(latent, centroids, output_mode=0)
compact_slot = cann_ops_nn.turboquant_compress(latent, centroids, output_mode=1)
torch.npu.synchronize()
print(slot.shape, compact_slot.shape)  # torch.Size([2, 320]) torch.Size([2, 258])
```

### TorchAir图模式

```python
import torch
import torch_npu
import torchair
import cann_ops_nn

class Model(torch.nn.Module):
    def forward(self, latent, centroids):
        return cann_ops_nn.turboquant_compress(latent, centroids, output_mode=1)

torch.npu.set_device(0)
latent = torch.full((2, 512), 0.01, dtype=torch.float32, device="npu:0")
centroids = torch.linspace(-0.12, 0.12, 16, dtype=torch.float32, device="npu:0")
model = torch.compile(Model(), backend=torchair.get_npu_backend(), dynamic=True)
slot = model(latent, centroids)
torch.npu.synchronize()
print(slot.shape)  # torch.Size([2, 258])
```
