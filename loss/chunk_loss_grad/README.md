# ChunkLossGrad

## 产品支持情况

| 产品 | 是否支持 |
| :--- | :---: |
| <term>Ascend 950PR&950DT系列产品</term> | √ |
| <term>Atlas A3系列产品</term> | √ |
| <term>Atlas A2系列产品</term> | √ |
| <term>Atlas 200I/500 A2推理产品</term> | × |
| <term>Atlas推理系列产品</term> | × |
| <term>Atlas训练系列产品</term> | × |

## 功能说明

- 算子功能：计算ChunkLoss的权重梯度。根据隐藏状态、投影权重和正向保存的softmax统计量，重算词表得分，输出经归一化及上游梯度缩放后的`grad_weight`。本算子不接收或输出`grad_hidden`。
- 计算公式：

  $$
  \ell_{ij}=\sum_{k=0}^{H-1}h_{ik}W_{jk}
  $$

  $$
  p_{ij}=\frac{\exp(\ell_{ij}-m_i)}{s_i},\qquad
  g_{ij}=\frac{p_{ij}-\mathbf{1}[j=y_i]}{\alpha}
  $$

  $$
  D_{jk}=q\sum_{i=0}^{N-1}g_{ij}h_{ik}
  $$

  其中，$N$为当前调用的token数量，$H$为隐藏维度，$V$为词表大小；$h$、$W$、$y$分别对应`hidden`、`weight`和`labels`；$\alpha$对应`alpha`；$m$、$s$分别对应`saved_max`和`saved_sum`；$q$对应`grad_output`；$D$对应输出`grad_weight`。$\mathbf{1}[j=y_i]$在$j=y_i$时为1，否则为0。

  `saved_max`和`saved_sum`分别为对应正向计算中每个token的词表得分最大值及减去该最大值后的指数和：

  $$
  m_i=\max_{0\le j<V}\ell_{ij},\qquad
  s_i=\sum_{j=0}^{V-1}\exp(\ell_{ij}-m_i)
  $$

## 参数说明

<table style="table-layout: fixed; width: 1200px">
<colgroup>
  <col style="width: 150px">
  <col style="width: 150px">
  <col style="width: 600px">
  <col style="width: 200px">
  <col style="width: 100px">
</colgroup>
<thead>
  <tr>
    <th>参数名</th>
    <th>输入/输出/属性</th>
    <th>描述</th>
    <th>数据类型</th>
    <th>数据格式</th>
  </tr>
</thead>
<tbody>
  <tr>
    <td>hidden</td>
    <td>输入</td>
    <td>隐藏状态，对应公式中的h，shape为[N,H]。</td>
    <td>FLOAT16、BFLOAT16</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>weight</td>
    <td>输入</td>
    <td>投影权重，对应公式中的W，shape为[V,H]。</td>
    <td>FLOAT16、BFLOAT16</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>labels</td>
    <td>输入</td>
    <td>每个token的正确类别索引，对应公式中的y，shape为[N]。</td>
    <td>INT64</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>alpha</td>
    <td>输入</td>
    <td>全局归一化常数，对应公式中的α，shape为[1]。</td>
    <td>FLOAT32</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>saved_max</td>
    <td>输入</td>
    <td>正向保存的逐token词表得分最大值，对应公式中的m，shape为[N]。</td>
    <td>FLOAT32</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>saved_sum</td>
    <td>输入</td>
    <td>正向保存的逐token稳定化指数和，对应公式中的s，shape为[N]。</td>
    <td>FLOAT32</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>grad_output</td>
    <td>输入</td>
    <td>损失的上游梯度，对应公式中的q，shape为[1]；可为正、负或零，单独求当前损失的梯度时传入1。</td>
    <td>FLOAT32</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>grad_weight</td>
    <td>输出</td>
    <td>权重梯度，对应公式中的D，shape为[V,H]，数据类型与weight一致。</td>
    <td>FLOAT16、BFLOAT16</td>
    <td>ND</td>
  </tr>
</tbody>
</table>

## 约束说明

- 所有Tensor均为必选参数，须位于同一Device，采用连续ND格式，不支持空Tensor。`hidden`、`weight`和`grad_weight`的数据类型须相同。
- N、H、V均为正整数且不超过2147483647；N×H和V×H均不超过⌊(2^63−1)/4⌋。实际可执行规模还受Device内存和矩阵乘资源限制。
- `labels`的每个元素须满足0≤labels[i]<V；本接口不提供`ignore_index`或标签平滑参数。
- `alpha`须为有限正数，并与对应正向使用的归一化常数一致。`alpha`和`grad_output`均须为shape为[1]的FLOAT32 Tensor，不支持0维Tensor或按token广播。
- `saved_max`和`saved_sum`须来自当前`hidden`和`weight`对应的同一次正向计算；`saved_sum`须为有限正值，不是logsumexp。调用方须保证缓存与输入内容一致。
- 输入及重算词表得分应为有限值。矩阵乘部分和、概率计算和梯度累加使用FLOAT32，梯度矩阵乘及输出涉及低精度转换，可能产生舍入、下溢或溢出。
- 输出已包含一次除以`alpha`和一次乘以`grad_output`。跨chunk调用时共用同一全局`alpha`，各chunk使用对应的缓存，并由调用方累加各次输出。
- 输出存储不得与输入重叠。异步执行完成前，输入、缓存、输出及workspace须保持有效；跨Stream使用时须建立执行依赖。Tensor值域和缓存内容由调用方保证，Host不通过同步读取Device数据校验。

## 调用说明

| 调用方式 | 样例代码 | 说明 |
| :--- | :--- | :--- |
| aclnn接口 | [test_aclnn_chunk_loss_backward](examples/test_aclnn_chunk_loss_backward.cpp) | 通过[aclnnChunkLossBackward](docs/aclnnChunkLossBackward.md)两段式接口调用，先调用`aclnnChunkLossBackwardGetWorkspaceSize`获取workspace大小及执行器，再调用`aclnnChunkLossBackward`执行计算。 |
| PyTorch接口 | [test_chunk_loss_grad_precision](tests/st/test_chunk_loss_grad_precision.py) | 编译并加载[PyTorch扩展](pytorch/CMakeLists.txt)后，通过[接口实现](pytorch/chunk_loss_grad.cpp)注册的`torch.ops.npu.chunk_loss_grad`调用，依次传入hidden、weight、labels、alpha、saved_max、saved_sum、grad_output，返回grad_weight。 |
