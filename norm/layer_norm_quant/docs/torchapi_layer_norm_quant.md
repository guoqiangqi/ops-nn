# layer_norm_quant

## 产品支持情况

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT系列产品</term>：支持
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3系列产品</term>：支持
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2系列产品</term>：支持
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

- 接口功能：

    融合LayerNorm与INT8静态量化，封装aclnnLayerNormQuant。将输入x先做层归一化（可选gamma缩放与beta偏置），再按静态量化参数scale与zero_points量化为INT8。

- 计算公式：

  $$
  y = \operatorname{LayerNorm}(x)=\frac{x-E(x)}{\sqrt{Var(x)+epsilon}}\cdot gamma + beta
  $$

  $$
  E(x)=\frac{1}{n}\sum_{i=1}^{n}x_i,\qquad Var(x)=\frac{1}{n}\sum_{i=1}^{n}(x_i-E(x))^2
  $$

  $$
  res = clamp(y / scale + zero\_points,\ -128,\ 127)\rightarrow INT8
  $$

  当前仅支持静态量化（quant_mode=0），scale_out输出无实际意义（本接口返回全0）。

## 函数原型

```python
cann_ops_nn.layer_norm_quant(x, gamma, beta, scale, zero_points, *, epsilon=1e-5, quant_mode=0)
    -> (Tensor res, Tensor scale_out)
```

## 参数说明

<table style="undefined;table-layout: fixed; width:1625px"><colgroup>
<col style="width: 147px">
<col style="width: 132px">
<col style="width: 132px">
<col style="width: 480px">
<col style="width: 330px">
<col style="width: 280px">
</colgroup>
<thead>
<tr>
    <th>参数名</th>
    <th>参数类型</th>
    <th>可选/必选</th>
    <th>描述</th>
    <th>数据类型</th>
    <th>维度（shape）</th>
</tr>
</thead>
<tbody>
    <tr>
        <td>x</td>
        <td>Tensor</td>
        <td>必选</td>
        <td>层归一化的源数据张量，公式中的x。维度范围1-8。</td>
        <td>float16、bfloat16、float32</td>
        <td>(..., H)</td>
    </tr>
    <tr>
        <td>gamma</td>
        <td>Tensor</td>
        <td>必选</td>
        <td>层归一化的权重张量，公式中的gamma。最后一维需与x最后一维一致；支持1维或第一维为1的2维，dtype需与x一致。</td>
        <td>float16、bfloat16、float32</td>
        <td>(H,) 或 (1, H)</td>
    </tr>
    <tr>
        <td>beta</td>
        <td>Tensor</td>
        <td>必选</td>
        <td>层归一化的偏置项，公式中的beta。shape与gamma一致，dtype需与x一致。</td>
        <td>float16、bfloat16、float32</td>
        <td>(H,) 或 (1, H)</td>
    </tr>
    <tr>
        <td>scale</td>
        <td>Tensor</td>
        <td>必选</td>
        <td>静态量化的缩放因子，公式中的scale。shape为[1]，dtype需与x一致。</td>
        <td>float16、bfloat16、float32</td>
        <td>(1,)</td>
    </tr>
    <tr>
        <td>zero_points</td>
        <td>Tensor</td>
        <td>必选</td>
        <td>静态量化的偏移，公式中的zero_points。shape与scale一致；scale为0时按1处理。</td>
        <td>int8</td>
        <td>(1,)</td>
    </tr>
    <tr>
        <td>epsilon</td>
        <td>float</td>
        <td>可选</td>
        <td>用于防止除0错误，公式中的epsilon。默认值：1e-5。</td>
        <td>float32</td>
        <td>-</td>
    </tr>
    <tr>
        <td>quant_mode</td>
        <td>int</td>
        <td>可选</td>
        <td>量化模式，0表示静态量化，1表示动态量化。当前仅支持0，默认值：0。</td>
        <td>int</td>
        <td>-</td>
    </tr>
</tbody>
</table>

## 返回值说明

<table style="undefined;table-layout: fixed; width:1625px"><colgroup>
<col style="width: 147px">
<col style="width: 132px">
<col style="width: 132px">
<col style="width: 480px">
<col style="width: 330px">
<col style="width: 280px">
</colgroup>
<thead>
<tr>
    <th>参数名</th>
    <th>参数类型</th>
    <th>可选/必选</th>
    <th>描述</th>
    <th>数据类型</th>
    <th>维度（shape）</th>
</tr>
</thead>
<tbody>
    <tr>
        <td>res</td>
        <td>Tensor</td>
        <td>必选</td>
        <td>量化输出，公式中的res，shape与x一致。</td>
        <td>int8</td>
        <td>(..., H)</td>
    </tr>
    <tr>
        <td>scale_out</td>
        <td>Tensor</td>
        <td>必选</td>
        <td>动态量化scale因子。仅在quant_mode=1时有效；静态量化下本接口返回全0，无实际意义。</td>
        <td>float32</td>
        <td>(...,)</td>
    </tr>
</tbody>
</table>

## 约束说明

- 该接口支持训练、推理场景下使用。
- 该接口支持单算子模式和TorchAir图模式调用。
- 仅支持静态量化（quant_mode=0），此时zero_points为必选。
- 输入x的维度范围1-8；float32输入仅Ascend 950PR&950DT系列产品支持。

## 确定性计算

默认支持确定性计算。

## 调用示例

- 单算子模式调用（eager）

    ```python
    import torch
    import torch_npu
    import cann_ops_nn

    rows, hidden = 16, 64
    x = torch.randn(rows, hidden, dtype=torch.float16).npu()
    gamma = torch.ones(hidden, dtype=torch.float16).npu()
    beta = torch.zeros(hidden, dtype=torch.float16).npu()
    scale = torch.tensor([0.03125], dtype=torch.float16).npu()
    zero_points = torch.zeros(1, dtype=torch.int8).npu()

    res, scale_out = cann_ops_nn.layer_norm_quant(
        x, gamma, beta, scale, zero_points, epsilon=1e-5)

    print("res: ", res)
    print("scale_out: ", scale_out)
    ```

- 图模式（torchair）调用

    ```python
    import torch, torch_npu, cann_ops_nn

    @torch.compile(backend="npu")
    def func(x, gamma, beta, scale, zero_points):
        return cann_ops_nn.layer_norm_quant(x, gamma, beta, scale, zero_points)

    x = torch.randn(4, 64, dtype=torch.float16).npu()
    gamma = torch.ones(64, dtype=torch.float16).npu()
    beta = torch.zeros(64, dtype=torch.float16).npu()
    scale = torch.tensor([0.03125], dtype=torch.float16).npu()
    zero_points = torch.zeros(1, dtype=torch.int8).npu()
    res, scale_out = func(x, gamma, beta, scale, zero_points)
    print("res: ", res)
    print("scale_out: ", scale_out)
    ```
