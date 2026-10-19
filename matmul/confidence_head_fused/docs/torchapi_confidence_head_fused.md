# confidence_head_fused

[查看源码](https://gitcode.com/cann/ops-nn/tree/master/matmul/confidence_head_fused)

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
<!-- npu="350" id7 -->
- Ascend 350：支持
<!-- end id7 -->

## 功能说明

- 接口功能：将hidden与可选的markov_emb沿最后一维逻辑拼接，与一维weight做矩阵向量乘，再加可选的逐行bias，经temperature缩放、可选截断和Sigmoid后，输出每行的FP32置信度。底层封装aclnnConfidenceHeadFused。
- 计算公式：

  $$
  features = \begin{cases}
  hidden, & markov\_emb\text{为None} \\
  \operatorname{cat}(hidden, markov\_emb, dim=-1), & \text{其他情况}
  \end{cases}
  $$

  $$
  z = features @ weight + bias,\qquad u=-z/T_{\mathrm{eff}}
  $$

  bias为None时取0；bias的shape为(N,)，三维输入时在batch之间广播。temperature为None或当前值为+0/-0时，有效温度$T_{\mathrm{eff}}=1$；其余情况使用当前值，允许负值，不修改输入Tensor。

  定义$C=\operatorname{FP32}(\mathrm{INT32\_MAX})=2147483648.0$。clamp_low、clamp_high分别转为FP32的L、H；为None时，L取-C、H取C。计算顺序为：

  ```text
  if L != -C: u = max(u, L)
  if H != C:  u = min(u, H)
  out = 1 / (1 + exp(u))
  ```

  未传入某侧clamp时不做该侧截断；显式传入并转为相同约定值时也跳过该侧，显式0为有效阈值。截断作用于指数输入u，计算使用FP32累加及激活。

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
        <td>hidden</td>
        <td>Tensor</td>
        <td>必选</td>
        <td>待投影的特征，最后一维为K1。二维输入包含N行，三维输入包含B个batch、每个batch包含N行。</td>
        <td>torch.float16、torch.bfloat16</td>
        <td>(N, K1)或(B, N, K1)</td>
    </tr>
    <tr>
        <td>weight</td>
        <td>Tensor</td>
        <td>必选</td>
        <td>所有行和batch共用的一维投影权重。与hidden同类型，长度等于K1+K2；markov_emb为None时K2=0。</td>
        <td>与hidden一致</td>
        <td>(K1+K2,)</td>
    </tr>
    <tr>
        <td>markov_emb</td>
        <td>Tensor</td>
        <td>可选</td>
        <td>可选的Markov特征，沿最后一维与hidden逻辑拼接。rank、前导维度和数据类型须与hidden一致。默认值为None。</td>
        <td>与hidden一致</td>
        <td>(N, K2)或(B, N, K2)</td>
    </tr>
    <tr>
        <td>temperature</td>
        <td>Tensor</td>
        <td>可选</td>
        <td>温度系数，必须为一维单元素Tensor。默认值为None；为None或当前值为+0/-0时按1计算，其他值使用当前值。</td>
        <td>torch.float32</td>
        <td>(1,)</td>
    </tr>
    <tr>
        <td>bias</td>
        <td>Tensor</td>
        <td>可选</td>
        <td>投影后的逐行偏置，第n行加bias[n]；三维输入时各batch共享同一个向量。默认值为None，表示不加偏置。</td>
        <td>torch.float32</td>
        <td>(N,)</td>
    </tr>
    <tr>
        <td>clamp_low</td>
        <td>Scalar</td>
        <td>可选</td>
        <td>指数输入-z/T_eff的下限，在接口内部转为FP32。默认值为None，表示不做下限截断；转换结果为-2147483648.0时也不做下限截断。</td>
        <td>float</td>
        <td>-</td>
    </tr>
    <tr>
        <td>clamp_high</td>
        <td>Scalar</td>
        <td>可选</td>
        <td>指数输入-z/T_eff的上限，在接口内部转为FP32。默认值为None，表示不做上限截断；转换结果为2147483648.0时也不做上限截断。</td>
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
        <td>out</td>
        <td>Tensor</td>
        <td>必选</td>
        <td>每行的置信度，shape为hidden去掉最后一维。返回新Tensor，不修改输入。</td>
        <td>torch.float32</td>
        <td>(N,)或(B, N)</td>
    </tr>
</tbody>
</table>

## 约束说明

- 该接口支持推理场景下的单算子模式调用。
- hidden、weight及所有非None的可选Tensor必须位于同一NPU设备，支持合法非连续Tensor，无需调用方额外执行contiguous。
- hidden、weight和markov_emb必须同为torch.float16或同为torch.bfloat16，不支持混合类型或FP32特征输入。temperature、bias及输出为torch.float32。
- hidden仅支持2维或3维；markov_emb的rank及前导维度必须与hidden一致，不支持batch或N轴广播。weight仅支持1维，长度须等于K1+K2。
- bias仅支持(N,)，不同batch共用bias[n]。N大于1时不接受(1,)广播，不支持(1, N)或(B, N)的二维bias；B大于1时也不接受(B*N,)替代逐行bias。
- temperature仅支持FP32的(1,) Tensor，不支持Python Scalar或零维Tensor。缺省或值为+0/-0时按1计算，其他值包括负值均使用当前值。
- clamp_low、clamp_high使用Python数值Scalar，不接受Tensor。两者独立可选，均启用时先执行下限max再执行上限min，不要求clamp_low小于或等于clamp_high。
- 仅支持基础格式。hidden、markov_emb的三维输入支持ND或NCL，二维输入及其他Tensor使用ND；维度含义始终为(B, N, K)，不会按格式名称重新解释轴。
- 各维度、B*N及K1+K2须在[0, UINT32_MAX]范围内。非空输出且K1+K2大于0时，还须满足当前平台全载GEMV模板的片上容量限制。
- B或N为0时返回空Tensor；K1+K2为0时点积为0，仍继续执行bias、temperature、clamp和Sigmoid后处理。

## 确定性计算

默认支持确定性计算。

## 调用示例

- 二维输入单算子模式调用（eager）

  ```python
  import torch
  import torch_npu
  import cann_ops_nn

  hidden = torch.randn((17, 64), device="npu", dtype=torch.float16)
  weight = torch.randn((64,), device="npu", dtype=hidden.dtype)

  out = cann_ops_nn.confidence_head_fused(hidden, weight)
  print(out.shape, out.dtype)  # torch.Size([17]) torch.float32
  ```

- 三维输入及可选参数调用

  ```python
  import torch
  import torch_npu
  import cann_ops_nn

  hidden = torch.ones((2, 3, 2), device="npu", dtype=torch.bfloat16)
  markov_emb = torch.ones((2, 3, 1), device="npu", dtype=hidden.dtype)
  weight = torch.full((3,), 0.5, device="npu", dtype=hidden.dtype)
  temperature = torch.tensor([2.0], device="npu", dtype=torch.float32)
  bias = torch.tensor([-1.0, 0.0, 1.0], device="npu", dtype=torch.float32)

  out = cann_ops_nn.confidence_head_fused(
      hidden,
      weight,
      markov_emb=markov_emb,
      temperature=temperature,
      bias=bias,
      clamp_low=-60.0,
      clamp_high=60.0,
  )
  print(out.shape, out.dtype)  # torch.Size([2, 3]) torch.float32
  ```
