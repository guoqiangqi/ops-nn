# ada_layer_norm_quant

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

    融合自适应LayerNorm与动态量化（INT8/FP8），封装aclnnAdaLayerNormQuant。将输入x先做层归一化（可选weight与bias），再经自适应参数scale/shift调整（可选smooth_scales平滑），最后按行动态量化。

- 计算公式：

  $$
  ln = \frac{x-E(x)}{\sqrt{Var(x)+epsilon}}\cdot weight + bias
  $$

  $$
  y = ln\cdot(1+scale)+shift
  $$

  - 若输入smooth_scales，则再做平滑：

  $$
  y = y\cdot smooth\_scales
  $$

  - 按行动态量化：

  $$
  quant\_scale = row\_max(abs(y))/max\_val
  $$

  $$
  out = round(y/quant\_scale)\rightarrow dst\_type
  $$

  其中row_max代表每行求最大值。max_val在INT8时为127，FLOAT8_E4M3FN时为448，FLOAT8_E5M2时为57344。

## 函数原型

```python
cann_ops_nn.ada_layer_norm_quant(x, scale, shift, weight=None, bias=None, smooth_scales=None, *, epsilon=1e-5, dst_type=2)
    -> (Tensor out, Tensor quant_scale)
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
        <td>层归一化的源数据张量，公式中的x。维度范围2-8。</td>
        <td>float16、bfloat16</td>
        <td>(..., S, H)</td>
    </tr>
    <tr>
        <td>scale</td>
        <td>Tensor</td>
        <td>必选</td>
        <td>自适应参数，公式中的scale。前导维度需与x一致（不含S维），dtype需与x一致。</td>
        <td>float16、bfloat16</td>
        <td>(..., 1, H) 或 (..., H)</td>
    </tr>
    <tr>
        <td>shift</td>
        <td>Tensor</td>
        <td>必选</td>
        <td>自适应参数，公式中的shift。shape约束同scale，dtype需与x一致。</td>
        <td>float16、bfloat16</td>
        <td>(..., 1, H) 或 (..., H)</td>
    </tr>
    <tr>
        <td>weight</td>
        <td>Tensor</td>
        <td>可选</td>
        <td>层归一化的权重张量，公式中的weight。shape为[H]，dtype需与x一致。</td>
        <td>float16、bfloat16</td>
        <td>(H,)</td>
    </tr>
    <tr>
        <td>bias</td>
        <td>Tensor</td>
        <td>可选</td>
        <td>层归一化的偏置项，公式中的bias。shape为[H]，dtype需与x一致。</td>
        <td>float16、bfloat16</td>
        <td>(H,)</td>
    </tr>
    <tr>
        <td>smooth_scales</td>
        <td>Tensor</td>
        <td>可选</td>
        <td>平滑系数，公式中的smooth_scales。shape为[H]，dtype需与x一致。</td>
        <td>float16、bfloat16</td>
        <td>(H,)</td>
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
        <td>dst_type</td>
        <td>int</td>
        <td>可选</td>
        <td>输出out的数据类型枚举值：2（INT8，默认）、35（FLOAT8_E5M2）、36（FLOAT8_E4M3FN）。FP8输出仅Ascend 950PR&950DT系列产品支持。</td>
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
        <td>out</td>
        <td>Tensor</td>
        <td>必选</td>
        <td>量化输出，公式中的out，shape与x一致。</td>
        <td>int8、float8_e5m2、float8_e4m3fn</td>
        <td>(..., S, H)</td>
    </tr>
    <tr>
        <td>quant_scale</td>
        <td>Tensor</td>
        <td>必选</td>
        <td>量化scale因子，公式中的quant_scale，shape为x去掉最后一维。</td>
        <td>float32</td>
        <td>(..., S)</td>
    </tr>
</tbody>
</table>

## 约束说明

- 该接口支持训练、推理场景下使用。
- 该接口支持单算子模式和TorchAir图模式调用。
- 仅支持动态量化（quantMode固定为"dynamic"）。
- scale/shift的前导维度须与x一致且不含S维，仅支持(..., 1, H)或(..., H)两种形态。

## 确定性计算

默认支持确定性计算。

## 调用示例

- 单算子模式调用（eager）

    ```python
    import torch
    import torch_npu
    import cann_ops_nn

    batch, rows, hidden = 2, 16, 64
    x = torch.randn(batch, rows, hidden, dtype=torch.bfloat16).npu()
    scale = torch.randn(batch, 1, hidden, dtype=torch.bfloat16).npu()
    shift = torch.randn(batch, hidden, dtype=torch.bfloat16).npu()
    # 不带可选输入的
    # out, quant_scale = cann_ops_nn.ada_layer_norm_quant(x, scale, shift)

    weight = torch.ones(hidden, dtype=torch.bfloat16).npu()
    bias = torch.zeros(hidden, dtype=torch.bfloat16).npu()
    smooth = torch.ones(hidden, dtype=torch.bfloat16).npu()
    # 带可选输入的
    out, quant_scale = cann_ops_nn.ada_layer_norm_quant(
        x, scale, shift, weight=weight, bias=bias, smooth_scales=smooth, epsilon=1e-5)

    print("out: ", out)
    print("quant_scale: ", quant_scale)
    ```

- 图模式（torchair）调用

    ```python
    import torch, torch_npu, cann_ops_nn

    @torch.compile(backend="npu")
    def func(x, scale, shift):
        return cann_ops_nn.ada_layer_norm_quant(x, scale, shift)

    x = torch.randn(4, 64, 1024, dtype=torch.float16).npu()
    scale = torch.randn(4, 1, 1024, dtype=torch.float16).npu()
    shift = torch.randn(4, 1024, dtype=torch.float16).npu()
    out, quant_scale = func(x, scale, shift)
    print("out: ", out)
    print("quant_scale: ", quant_scale)
    ```
