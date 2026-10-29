# quant_max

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

- 接口功能：

    对输入 `x` 按 `group_list` 分组（不传时为 Per-Tensor），对每组求绝对值最大值 `amax`，并按组完成量化输出 `y`。传入 `scale` 时为静态量化；不传时为动态量化，此时额外输出反量化系数 `y_scale`。

- 计算说明：

    `group_list` 采用 cumsum 形式描述各组在 dim-0 上的累计结束位置，共 `G` 组。静态量化由调用方给定每组量化系数 `scale[g]`（常规量化系数 `s` 的倒数）；动态量化由本组 `amax` 现算量化系数 `q = dst_type_max / amax`。

- 计算公式：

  对每个 group（`g = 0, 1, …, G-1`）：

  $$
  x_g = x\left[\,group\_list[g-1] : group\_list[g],\ \ldots\,\right] \qquad(\ g = 0\ \text{时下界为}\ 0\ )
  $$

  $$
  a_g = \max\left(|x_g|\right)
  $$

  **静态量化**（传入 `scale`）：

  $$
  q_g = scale[g], \qquad y_g = \mathrm{Cast}\left(x_g \times q_g,\ dst\_type,\ round\_mode\right)
  $$

  **动态量化**（不传 `scale`）：

  $$
  q_g = \begin{cases}
  \dfrac{dst\_type\_max}{a_g}, & a_g > 0 \\[4pt]
  0, & a_g = 0
  \end{cases}, \qquad
  y_g = \mathrm{Cast}\left(x_g \times q_g,\ dst\_type,\ round\_mode\right)
  $$

  **输出**：

  $$
  amax[g] = a_g, \qquad
  y = \mathrm{Concat}\left(y_0,\ y_1,\ \ldots,\ y_{G-1}\right), \qquad
  y\_scale[g] = \dfrac{a_g}{dst\_type\_max}\ \ (\text{仅动态量化输出})
  $$

  其中 `y_scale` 满足 $x \approx y \times y\_scale$；$a_g = 0$ 时 $y\_scale[g] = 0$。

## 函数原型

```python
cann_ops_nn.quant_max(
    x, scale=None, group_list=None, *,
    round_mode="round", dst_type=34, dst_type_max=15.0)
    -> (Tensor y, Tensor amax, Tensor? y_scale)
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
    <th>维度(shape)</th>
</tr>
</thead>
<tbody>
    <tr>
        <td>x</td>
        <td>Tensor</td>
        <td>必选</td>
        <td>待量化的输入Tensor，对应公式中的<code>x</code>。沿dim-0按<code>group_list</code>分组，其余各维拉平为组内宽度。</td>
        <td>torch.float32、torch.float16、torch.bfloat16</td>
        <td>2~8维</td>
    </tr>
    <tr>
        <td>scale</td>
        <td>Tensor</td>
        <td>可选</td>
        <td>静态量化系数，为常规量化系数<code>s</code>的倒数。传入表示静态量化；不传表示动态量化，量化系数按本组<code>amax</code>现算。不支持空Tensor。</td>
        <td>torch.float32</td>
        <td>(G,)</td>
    </tr>
    <tr>
        <td>group_list</td>
        <td>Tensor</td>
        <td>可选</td>
        <td>分组累计结束位置（cumsum形式）。G表示分组数；每个元素值需非负且非递减，最后一个元素需等于<code>x</code>的dim-0大小。相邻元素相等表示该组为空组，其<code>amax</code>为0。不传时整个<code>x</code>视为单组（G=1）。不支持空Tensor。</td>
        <td>torch.int64</td>
        <td>(G,)</td>
    </tr>
    <tr>
        <td>round_mode</td>
        <td>str</td>
        <td>可选</td>
        <td>量化结果转换到目标输出类型时使用的舍入模式。<code>dst_type=34</code>时支持"round"、"hybrid"；<code>dst_type=35/36</code>时仅支持"rint"。默认值为"round"。</td>
        <td>str</td>
        <td>-</td>
    </tr>
    <tr>
        <td>dst_type</td>
        <td>int</td>
        <td>可选</td>
        <td><code>y</code>的目标输出数据类型。34表示HIFLOAT8，35表示torch.float8_e5m2，36表示torch.float8_e4m3fn。默认值为34。</td>
        <td>int</td>
        <td>-</td>
    </tr>
    <tr>
        <td>dst_type_max</td>
        <td>float</td>
        <td>可选</td>
        <td>目标类型的最大有限值，仅动态量化生效。默认值为15.0。取值上限随<code>dst_type</code>变化：HIFLOAT8为32768.0，torch.float8_e5m2为57344.0，torch.float8_e4m3fn为448.0；超出该范围会报错。</td>
        <td>float</td>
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
    <th>输出名</th>
    <th>输出类型</th>
    <th>可选/必选</th>
    <th>描述</th>
    <th>数据类型</th>
    <th>维度(shape)</th>
</tr>
</thead>
<tbody>
    <tr>
        <td>y</td>
        <td>Tensor</td>
        <td>必选</td>
        <td><code>x</code>量化后的对应结果，shape与<code>x</code>一致。</td>
        <td>torch.uint8（HIFLOAT8位模式）、torch.float8_e5m2、torch.float8_e4m3fn</td>
        <td>与<code>x</code>一致</td>
    </tr>
    <tr>
        <td>amax</td>
        <td>Tensor</td>
        <td>必选</td>
        <td>每组量化前<code>|x|</code>的最大值，恒输出。数据类型与<code>x</code>一致；<code>group_list</code>为空分组时对应元素为0。</td>
        <td>torch.float32、torch.float16、torch.bfloat16</td>
        <td>(G,)</td>
    </tr>
    <tr>
        <td>y_scale</td>
        <td>Tensor</td>
        <td>可选</td>
        <td>动态量化下<code>y</code>的反量化系数（<code>amax / dst_type_max</code>），满足<code>x ≈ y * y_scale</code>。静态量化（传入<code>scale</code>）时返回<code>None</code>。</td>
        <td>torch.float32</td>
        <td>(G,)</td>
    </tr>
</tbody>
</table>

## 约束说明

- 该接口仅支持单算子模式调用，不支持TorchAir图模式调用。
- 数据类型约束：
  - `x`仅支持torch.float32、torch.float16、torch.bfloat16。
  - `scale`仅支持torch.float32，`group_list`仅支持torch.int64。
  - `y`的数据类型由`dst_type`指定：34为HIFLOAT8、35为torch.float8_e5m2、36为torch.float8_e4m3fn。
    PyTorch 没有原生HIFLOAT8类型，`dst_type=34`时`y`以`torch.uint8`承载其位模式，需由调用方按HIFLOAT8解释。
  - `amax`的数据类型必须与`x`一致，`y_scale`固定为torch.float32。
- Shape约束：
  - `x`必须为2~8维。空Tensor（元素数为0）合法，此时`amax`与`y_scale`全部为0。
  - `group_list`必须为1维，长度G取值范围为1~384，且与`scale`的长度（传入时）一致。
  - `y`的shape需与`x`一致；`amax`与`y_scale`均为(G,)。
- 取值约束：
  - `group_list`需非负、非递减且最后一个元素等于`x`的dim-0大小（允许相邻元素相等以表示空组），算子不做运行期校验，违反时行为未定义。
  - `dst_type_max`需落在目标类型可表示范围内，否则接口报错而非静默饱和。
- 静态量化（传入`scale`）不输出`y_scale`；动态量化必须输出`y_scale`。

## 确定性计算

默认支持确定性计算。

## 调用说明

- 单算子模式调用（eager）：

    ```python
    import torch
    import torch_npu
    import cann_ops_nn

    M = 256
    N = 1024
    G = 4

    # 构造NPU输入
    x = torch.randn(M, N, dtype=torch.bfloat16).npu()
    group_list = torch.tensor([64, 128, 192, 256], dtype=torch.int64).npu()

    # 动态量化：不传 scale，额外返回 y_scale
    y, amax, y_scale = torch.ops.cann_ops_nn.quant_max(
        x,
        None,
        group_list,
        round_mode="rint",
        dst_type=36,          # torch.float8_e4m3fn
        dst_type_max=448.0,
    )
    print("y shape:       ", y.shape)         # (256, 1024)
    print("amax shape:    ", amax.shape)      # (4,)
    print("y_scale shape: ", y_scale.shape)   # (4,)

    # 静态量化：传入每组 scale，y_scale 返回 None
    scale = torch.full((G,), 1.0 / 448.0, dtype=torch.float32).npu()
    y_s, amax_s, y_scale_s = torch.ops.cann_ops_nn.quant_max(
        x,
        scale,
        group_list,
        round_mode="rint",
        dst_type=36,
        dst_type_max=448.0,
    )
    print("y_scale (static): ", y_scale_s)    # None
    ```
