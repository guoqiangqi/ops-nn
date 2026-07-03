# SigmoidCrossEntropyWithLogitsGrad

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 950PR/Ascend 950DT</term>   |     √    |

## 功能说明

- 算子功能：Sigmoid + 二元交叉熵（BCELoss）融合损失的反向梯度计算。将输入 `predict` 经 `sigmoid` 计算，与标签 `target` 一起进行 BCELoss 的反向传播，得到关于 `predict` 的梯度。
- 计算公式：

  $$
  gradient = [(1 + (predict\_weight - 1) \cdot target) \cdot sigmoid(predict) - predict\_weight \cdot target] \cdot dout \cdot weight \cdot scale
  $$

  其中 `predict_weight` 由可选输入 `pos_weight` 决定，`scale` 由 `reduction` 决定（`mean` 时为 `1/N`，`sum`/`none` 时为 `1`）。

## 参数说明

<table class="tg" style="undefined;table-layout: fixed; width: 940px"><colgroup>
<col style="width: 138px">
<col style="width: 121px">
<col style="width: 280px">
<col style="width: 280px">
<col style="width: 121px">
</colgroup>
<thead>
  <tr>
    <th class="tg-0lax">参数名</th>
    <th class="tg-0lax">输入/输出/属性</th>
    <th class="tg-0lax">描述</th>
    <th class="tg-0lax">数据类型</th>
    <th class="tg-0lax">数据格式</th>
  </tr></thead>
<tbody>
  <tr>
    <td class="tg-0lax">predict</td>
    <td class="tg-0lax">输入</td>
    <td class="tg-0lax">网络正向前一层的计算结果（sigmoid 前的 logits），决定输出的 shape 和 dtype。</td>
    <td class="tg-0lax">FLOAT16、FLOAT、BFLOAT16</td>
    <td class="tg-0lax">ND</td>
  </tr>
  <tr>
    <td class="tg-0lax">target</td>
    <td class="tg-0lax">输入</td>
    <td class="tg-0lax">样本的标签值，shape 与 predict 保持一致。</td>
    <td class="tg-0lax">与 predict 保持一致</td>
    <td class="tg-0lax">ND</td>
  </tr>
  <tr>
    <td class="tg-0lax">dout</td>
    <td class="tg-0lax">输入</td>
    <td class="tg-0lax">网络反向传播前一步的梯度值，shape 可 broadcast 到 predict 的 shape。</td>
    <td class="tg-0lax">与 predict 保持一致</td>
    <td class="tg-0lax">ND</td>
  </tr>
  <tr>
    <td class="tg-0lax">weight</td>
    <td class="tg-0lax">可选输入</td>
    <td class="tg-0lax">二分类交叉熵权重，shape 可 broadcast 到 predict 的 shape。</td>
    <td class="tg-0lax">与 predict 保持一致</td>
    <td class="tg-0lax">ND</td>
  </tr>
  <tr>
    <td class="tg-0lax">pos_weight</td>
    <td class="tg-0lax">可选输入</td>
    <td class="tg-0lax">正类的权重，shape 可 broadcast 到 predict 的 shape。</td>
    <td class="tg-0lax">与 predict 保持一致</td>
    <td class="tg-0lax">ND</td>
  </tr>
  <tr>
    <td class="tg-0lax">reduction</td>
    <td class="tg-0lax">属性</td>
    <td class="tg-0lax">表示对二元交叉熵反向求梯度计算结果做的 reduce 操作，取值为 "none"、"mean"、"sum"，默认 "mean"。</td>
    <td class="tg-0lax">STRING</td>
    <td class="tg-0lax">-</td>
  </tr>
  <tr>
    <td class="tg-0lax">gradient</td>
    <td class="tg-0lax">输出</td>
    <td class="tg-0lax">存储梯度计算结果，shape 与 dtype 与 predict 保持一致。</td>
    <td class="tg-0lax">与 predict 保持一致</td>
    <td class="tg-0lax">ND</td>
  </tr>
</tbody></table>

## 约束说明

- 确定性计算：aclnnSigmoidCrossEntropyWithLogitsGrad 默认确定性实现。

## 调用说明

| 调用方式   | 样例代码           | 说明                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| aclnn 接口  | [test_aclnn_sigmoid_cross_entropy_with_logits_grad.cpp](examples/test_aclnn_sigmoid_cross_entropy_with_logits_grad.cpp) | 通过 [aclnnSigmoidCrossEntropyWithLogitsGrad](docs/aclnnSigmoidCrossEntropyWithLogitsGrad.md) 接口方式调用 SigmoidCrossEntropyWithLogitsGrad 算子。 |
| 图模式 (GE IR)  | [test_geir_sigmoid_cross_entropy_with_logits_grad.cpp](examples/test_geir_sigmoid_cross_entropy_with_logits_grad.cpp) | 通过 GE 图模式方式调用 SigmoidCrossEntropyWithLogitsGrad 算子。 |
