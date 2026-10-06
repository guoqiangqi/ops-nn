# grouped_situ_mx_quant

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

- 接口功能：将稀疏 SiTU 激活函数与动态 MX（Microscaling）量化融合为一个算子。对输入 x
  每行的前半（gate）与后半（up）做 SiTU 激活（expert_tokens 决定有效行数），再对激活
  结果按 32 元素组做 MX 量化，输出量化结果 y 和逐组 scale mxscale。底层封装
  aclnnGroupedSituMxQuant。

- 计算公式：

  1. SiTU 激活（gate 取 x 每行前半，up 取后半）：

    $$
    g' = \beta \times \tanh(gate / \beta) \times sigmoid(gate)
    $$

    $$
    u' = \alpha \times \tanh(up / \alpha)
    $$

    $$
    act = g' \times u'
    $$

  2. MX 量化（OCP 算法，group_size=32，沿最后一维）：

    $$
    mxscale_g = 2^{floor(log2(max(|act_g|))) - 8} \quad (E8M0)
    $$

    $$
    y = cast\_to\_fp8\_e4m3fn\_sat(act \times recip(mxscale))
    $$

  其中 EPR = x.shape[-1] / 2；仅前 validRows = min(sum(expert_tokens), x 总行数) 行参与
  计算并被写出（稀疏语义）。

## 函数原型

```python
torch.ops.cann_ops_nn.grouped_situ_mx_quant(
    x,
    expert_tokens,
    *,
    beta=1.0,
    alpha=1.0,
    high_precision=False,
) -> (Tensor, Tensor)
```

同时提供等价的 python 公开入口 `cann_ops_nn.grouped_situ_mx_quant`，参数与返回值一致。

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
        <td>输入数据，最后一维为 gate/up 拼接（2*EPR）。不支持空 Tensor，数据格式支持 ND，非连续输入由算子自动连续化处理。</td>
        <td>float16、bfloat16</td>
        <td>1-8维，最后一维为 2*EPR（EPR 须为 256 的倍数且不超过 3072）</td>
    </tr>
    <tr>
        <td>expert_tokens</td>
        <td>Tensor</td>
        <td>必选</td>
        <td>各 expert 的 token 数，其总和决定参与计算的有效行数（钳位到 x 总行数）。不支持空 Tensor，数据格式支持 ND。</td>
        <td>int64</td>
        <td>1维，shape 为 [E]</td>
    </tr>
    <tr>
        <td>beta</td>
        <td>float</td>
        <td>可选</td>
        <td>SiTU 激活 gate 分支的 beta 参数，对应公式中的 β，必须大于 0。默认 1.0。</td>
        <td>-</td>
        <td>-</td>
    </tr>
    <tr>
        <td>alpha</td>
        <td>float</td>
        <td>可选</td>
        <td>SiTU 激活 up 分支的 alpha 参数，对应公式中的 α，必须大于 0。默认 1.0。</td>
        <td>-</td>
        <td>-</td>
    </tr>
    <tr>
        <td>high_precision</td>
        <td>bool</td>
        <td>可选</td>
        <td>激活精度模式。false（默认）：激活结果按输入 dtype round-to-input 回写；true：保留 fp32 精度直至最终量化。</td>
        <td>-</td>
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
        <td>量化输出，对应公式中的 y。数据格式支持 ND，仅前 validRows 行为有效结果。</td>
        <td>float8_e4m3fn</td>
        <td>x.shape[:-1] + [EPR]</td>
    </tr>
    <tr>
        <td>mxscale</td>
        <td>Tensor</td>
        <td>必选</td>
        <td>MX 量化的逐组 scale（E8M0 格式），对应公式中的 mxscale。数据格式支持 ND，仅前 validRows 行为有效结果。末两维为相邻两组 scale 的交错打包布局，见下方"mxscale 交错布局说明"。</td>
        <td>float8_e8m0fnu</td>
        <td>x.shape[:-1] + [ceil(ceil(EPR/32)/2), 2]</td>
    </tr>
</tbody>
</table>

其中 EPR = x.shape[-1] / 2，validRows = min(sum(expert_tokens), x 总行数)。

**mxscale 交错布局说明**：

- 每行沿最后一维按 group_size=32 分组，组数 groups = ceil(EPR/32)；相邻两组的 E8M0
  scale 字节两两打包进末维长度为 2 的一对字节，即 mxscale 视图 [..., ceil(groups/2), 2]
  展平后第 g 个字节（g ∈ [0, ceil(groups/2)*2)）为第 g 组的 scale。
- EPR 为 256 的倍数时 groups 为偶数，ceil(groups/2)*2 == groups，末维展平后不存在
  无效 pad 字节。

## 约束说明

- x 与 expert_tokens 必须为 NPU Tensor。
- x 的维数必须大于等于 1，最后一维必须为偶数。
- EPR = x.shape[-1] / 2 必须为 256 的倍数且不超过 3072（即 x 最后一维须为 512 的倍数
  且不超过 6144）。
- x 的数据类型必须为 torch.float16 或 torch.bfloat16；expert_tokens 的数据类型必须为
  torch.int64。
- beta 与 alpha 参数必须大于 0。
- 不支持空 Tensor（确定性 shape/attr 校验失败时接口抛出异常，对应 aclnn 层错误码 161002）。
- 输出 y/mxscale 仅前 validRows 行为有效结果，其余行内容未定义，使用前不应读取。
- 该接口支持训练、推理场景下使用。
- 该接口支持单算子模式和 TorchAir 图模式调用。

## 确定性计算

默认支持确定性计算。

## 调用示例

- 单算子模式调用（eager）

    ```python
    import torch
    import torch_npu
    import cann_ops_nn

    # FP16 -> FP8_E4M3FN
    x = torch.randn(16, 6144, dtype=torch.float16).npu()
    expert_tokens = torch.tensor([16], dtype=torch.int64).npu()
    y, mxscale = torch.ops.cann_ops_nn.grouped_situ_mx_quant(x, expert_tokens)
    print("y:============", y.shape, y.cpu())
    print("mxscale:============", mxscale.shape, mxscale.cpu().view(torch.uint8))

    # BF16 + 非平凡 beta/alpha + 高精度模式
    x_bf16 = torch.randn(32, 6144, dtype=torch.bfloat16).npu()
    expert_tokens_bf16 = torch.tensor([12, 20], dtype=torch.int64).npu()
    y_bf16, mxscale_bf16 = cann_ops_nn.grouped_situ_mx_quant(
        x_bf16, expert_tokens_bf16, beta=1.3, alpha=0.8, high_precision=True,
    )
    print("y_bf16:============", y_bf16.shape, y_bf16.cpu())
    ```

- 图模式（torchair）调用

    ```python
    import torch
    import torch_npu
    import torchair
    import cann_ops_nn


    class NetModel(torch.nn.Module):
        def __init__(self):
            super().__init__()

        def forward(self, x, expert_tokens):
            return cann_ops_nn.grouped_situ_mx_quant(x, expert_tokens)


    def grouped_situ_mx_quant_test():
        x = torch.randn(16, 6144, dtype=torch.bfloat16).npu()
        expert_tokens = torch.tensor([16], dtype=torch.int64).npu()
        model = NetModel()
        config = torchair.CompilerConfig()
        npu_backend = torchair.get_npu_backend(compiler_config=config)
        model = torch.compile(model, backend=npu_backend, dynamic=True, fullgraph=True)
        y, mxscale = model(x, expert_tokens)
        print("y:============", y.shape, y.cpu())
        print("mxscale:============", mxscale.shape, mxscale.cpu().view(torch.uint8))


    if __name__ == "__main__":
        grouped_situ_mx_quant_test()
    ```
