# confidence_head_fused

## 产品支持情况

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT系列产品</term>：支持
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3系列产品</term>：不支持
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2系列产品</term>：不支持
<!-- end id3 -->
<!-- npu="310b" id4 -->
- <term>Atlas 200I/500 A2推理产品</term>：不支持
<!-- end id4 -->
<!-- npu="310p" id5 -->
- <term>Atlas推理系列产品</term>：不支持
<!-- end id5 -->
<!-- npu="910" id6 -->
- <term>Atlas训练系列产品</term>：不支持
<!-- end id6 -->

## 功能说明

- 接口功能：将hidden与可选的markov_emb沿最后一维逻辑拼接，与weight做矩阵向量乘，加上可选的bias，经temperature缩放、可选截断和Sigmoid计算后，输出每行的置信度。矩阵乘累加、后处理及输出的数据类型为FLOAT32。
- 计算公式：

  $$
  z_{b,n}=\sum_{k=0}^{K_1-1}hidden_{b,n,k}\,weight_k
  +\sum_{k=0}^{K_2-1}markov\_emb_{b,n,k}\,weight_{K_1+k}+bias_n
  $$

  $$
  u_{b,n}=-z_{b,n}/T_{\mathrm{eff}},\qquad
  v_{b,n}=\min(\max(u_{b,n},L),H),\qquad
  out_{b,n}=\frac{1}{1+\exp(v_{b,n})}
  $$

  二维输入省略下标b。markov_emb为None时K2=0，第二项为0；bias为None时偏置为0，传入时按N维在batch之间广播。temperature为None或其值为正零、负零时$T_{\mathrm{eff}}=1$，其他情况下$T_{\mathrm{eff}}$为temperature的值。

  L和H分别为clamp_low和clamp_high转换成FLOAT32后的值。未传入下限或L等于-2147483648.0时，跳过下限截断；未传入上限或H等于2147483648.0时，跳过上限截断。两侧均生效时先计算max，再计算min，不要求下限小于上限；显式传入0时正常截断。

  该接口封装aclnnConfidenceHeadFused。

## 函数原型

```python
cann_ops_nn.confidence_head_fused(
    hidden,
    weight,
    *,
    markov_emb=None,
    temperature=None,
    bias=None,
    clamp_low=None,
    clamp_high=None,
) -> Tensor
```

## 参数说明

| 参数名 | 参数类型 | 可选/必选 | 描述 | 数据类型 | 维度(shape) |
| --- | --- | --- | --- | --- | --- |
| hidden | Tensor | 必选 | 待投影的特征，最后一维为K1。 | torch.float16、torch.bfloat16 | (N, K1) 或 (B, N, K1) |
| weight | Tensor | 必选 | 所有行与batch共用的一维投影权重，长度为K1+K2。 | 与hidden一致 | (K1+K2,) |
| markov_emb | Tensor | 可选 | 沿最后一维与hidden逻辑拼接；前导维度与hidden一致。默认值为None，此时K2=0。 | 与hidden一致 | (N, K2) 或 (B, N, K2) |
| temperature | Tensor | 可选 | 温度系数。默认值为None；未传入或当前值为正负零时按1计算，其他值按当前值计算。 | torch.float32 | (1,) |
| bias | Tensor | 可选 | 逐行偏置，在batch间广播。默认值为None。 | torch.float32 | (N,) |
| clamp_low | float | 可选 | 指数输入下限，内部转为FP32。默认值为None；未传入或转换后等于-2147483648.0时不做下限截断。 | - | - |
| clamp_high | float | 可选 | 指数输入上限，内部转为FP32。默认值为None；未传入或转换后等于2147483648.0时不做上限截断。 | - | - |

## 返回值说明

| 输出名 | 输出类型 | 描述 | 数据类型 | 维度(shape) |
| --- | --- | --- | --- | --- |
| out | Tensor | 每行的置信度，shape为hidden去除最后一维。 | torch.float32 | (N,) 或 (B, N) |

## 约束说明

- 该接口支持Torch单算子模式调用，所有Tensor须在同一NPU设备。
- 支持合法基础格式和非连续Tensor，不支持FRACTAL_NZ。
- hidden、weight、markov_emb的数据类型须同为FLOAT16或同为BFLOAT16；temperature、bias和out为FLOAT32。weight的长度为K1+K2，markov_emb的前导维度与hidden一致，bias的shape为[N]，out的shape与hidden去掉最后一维后的shape一致。
- 各维度、B*N和K1+K2须位于[0,UINT32_MAX]。二维输入按B=1理解。
- B*N>0且K1+K2>0时，须满足$2\times(\operatorname{align}(K1,16)+\operatorname{align}(K2,16))+262144+C_{bias}<L1$。其中$\operatorname{align}(x,16)$表示将x向上对齐到16的倍数，L1为设备的L1容量，单位为字节；传入bias时$C_{bias}=2048$字节，否则为0。
- K1+K2=0时仍执行bias、temperature、可选截断和Sigmoid计算；B=0或N=0时输出为空。

## 确定性计算

默认支持确定性计算。

## 调用示例

- 单算子模式调用（eager）

  ```python
  import torch
  import torch_npu
  import cann_ops_nn

  hidden = torch.randn((2, 129, 33), dtype=torch.float16).npu()
  weight = torch.randn((40,), dtype=torch.float16).npu()
  markov_emb = torch.randn((2, 129, 7), dtype=torch.float16).npu()
  temperature = torch.tensor([2.0], dtype=torch.float32).npu()
  bias = torch.randn((129,), dtype=torch.float32).npu()

  out = cann_ops_nn.confidence_head_fused(
      hidden,
      weight,
      markov_emb=markov_emb,
      temperature=temperature,
      bias=bias,
      clamp_low=-60.0,
      clamp_high=60.0,
  )
  print(out.shape, out.dtype)
  ```
