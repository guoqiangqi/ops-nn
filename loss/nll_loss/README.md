# NllLoss

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>昇腾910_95 AI处理器</term>                             |    √     |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>     |    √     |
| <term>Atlas A2 训练系列产品/Atlas 800I A2 推理产品/A200I A2 Box 异构组件</term> |    √     |
| <term>Atlas 200I/500 A2 推理产品</term>                      |    ×     |
| <term>Atlas 推理系列产品 </term>                             |    √     |
| <term>Atlas 训练系列产品</term>                              |    √     |
| <term>Atlas 200/300/500 推理产品</term>                      |    ×     |

## 功能说明

- 接口功能：计算负对数似然损失值。

- 计算公式：

  当`reduction`为`none`时，

  $$
  \ell(x, y) = L = \{l_1,\dots,l_N\}^\top, \quad
  l_n = - w_{y_n} x_{n,y_n}, \quad
  w_{c} = \text{weight}[c] \cdot \mathbb{1}\{c \not=   \text{ignoreIndex}\},
  $$

  其中$x$是self, $y$是target, $w$是weight，$N$是batch的大小. 如果`reduction`不是`'none'`, 那么：

  $$
  \ell(x, y) = \begin{cases}
      \sum_{n=1}^N \frac{1}{\sum_{n=1}^N w_{y_n}} l_n, &
      \text{if reduction} = \text{`mean';}\\
      \sum_{n=1}^N l_n,  &
      \text{if reduction} = \text{`sum'.}
  \end{cases}
  $$

  $$
  totalWeight = \sum_{n=1}^N w_{y_n}
  $$

- **参数说明：**
   <table style="undefined;table-layout: fixed; width: 1349px"><colgroup>
    <col style="width: 158px">
    <col style="width: 120px">
    <col style="width: 253px">
    <col style="width: 283px">
    <col style="width: 218px">
    <col style="width: 110px">
    <col style="width: 102px">
    <col style="width: 145px">
    </colgroup>
    <thead>
      <tr>
      <th>参数名</th>
      <th>输入/输出</th>
      <th>描述</th>
      <th>使用说明</th>
      <th>数据类型</th>
      <th>数据格式</th>
      <th>维度(shape)</th>
      <th>非连续Tensor</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>self</td>
      <td>输入</td>
      <td>表示输入张量。</td>
      <td>-</td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
      <td>(N,C)或者(C)<br>其中N表示batch size，C表示类别数。</td>
      <td>√</td>
    </tr>
    <tr>
      <td>target</td>
      <td>输入</td>
      <td>表示真实标签。</td>
      <td><ul><li>当self的shape为(N,C)时，target的shape为(N)</li><li>当self的shape为(C)时，target的shape为()，其中每个元素的取值范围是[0, C - 1]。</li></td>
      <td>INT64、UINT8、INT32</td>
      <td>ND</td>
      <td>-</td>
      <td>√</td>
    </tr>
    <tr>
      <td>weight</td>
      <td>输入</td>
      <td>表示每个类别的缩放权重。</td>
      <td>-</td>
      <td>数据类型和self保持一致。</td>
      <td>ND</td>
      <td>(C)</td>
      <td>√</td>
    </tr>
    <tr>
      <td>reduction</td>
      <td>输入</td>
      <td>表示要应用到输出的缩减。</td>
      <td><ul>支持 0('none') | 1('mean') | 2('sum')。<li>'none'表示不应用缩减</li><li>'mean'表示输出的总和将除以输出中的元素数</li><li>'sum'表示输出将被求和</li></ul></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>ignoreIndex</td>
      <td>输入</td>
      <td>表示一个被忽略且不影响输入梯度的目标值。
      </td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>out</td>
      <td>输出</td>
      <td>公式中的out。</td>
      <td>当reduction为0（'none'）且self的shape为2维时，out shape为(N,), 否则为(1,)。</td>
      <td>数据类型和self保持一致。</td>
      <td>ND</td>
      <td>-</td>
      <td>-</td>
    </tr> 
    <tr>
      <td>totalWeightOut</td>
      <td>输出</td>
      <td>公式中的totalWeightOut。</td>
      <td>在reduction为非0('none')下输出值有效，shape为(1,)。</td>
      <td>数据类型和self保持一致。</td>
      <td>ND</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>输出</td>
      <td>返回需要在Device侧申请的workspace大小。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>输出</td>
      <td>返回op执行器，包含了算子计算流程。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    </tbody>
     </table>

## 约束说明

无

## 调用说明

| 调用方式 | 调用样例                                                                   | 说明                                                           |
|--------------|------------------------------------------------------------------------|--------------------------------------------------------------|
| aclnn调用 | [test_aclnn_nll_loss](./examples/test_aclnn_nll_loss.cpp) | 通过[aclnnNLLLoss](./docs/aclnnNLLLoss.md)接口方式调用NLLLoss算子。 |
