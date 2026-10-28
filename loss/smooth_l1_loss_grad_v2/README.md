# SmoothL1LossBackward

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 950PR&950DT系列产品</term>   |     √    |
|  <term>Atlas A3系列产品</term>  |     √    |
|  <term>Atlas A2系列产品</term>     |     √    |
|  <term>Atlas 200I/500 A2推理产品</term>    |     ×    |
|  <term>Atlas推理系列产品</term>     |     √    |
|  <term>Atlas训练系列产品</term>    |     √    |

## 功能说明

- 算子功能：计算[aclnnSmoothL1Loss](../smooth_l1_loss_v2/docs/aclnnSmoothL1Loss.md) api的反向传播。
- 计算公式：

  SmoothL1Loss的反向传播可以通过求导计算。对于SmoothL1Loss的第一种情况，即|x-y|<beta，其导数为：
  $$
  \frac{\partial SmoothL1Loss(x,y)}{\partial x} = \frac{x-y}{beta}
  $$

  对于SmoothL1Loss的第二种情况，即|x-y|≥beta，其导数为：
  $$
  \frac{\partial SmoothL1Loss(x,y)}{\partial x} = sign(x - y)
  $$

  其中x为self，y为target；beta为L1与L2损失的分界阈值（对应算子属性sigma），该值必须是非负的。sign(x)表示x的符号函数，即：
  $$
  sign(x) =\begin{cases}
  1,& if　x>0 \\
  0,& if　x=0 \\
  -1,& if　x<0
  \end{cases}
  $$

## 参数说明

<table style="table-layout: auto; width: 100%">
  <thead>
    <tr>
      <th style="white-space: nowrap">参数名</th>
      <th style="white-space: nowrap">输入/输出/属性</th>
      <th style="white-space: nowrap">描述</th>
      <th style="white-space: nowrap">数据类型</th>
      <th style="white-space: nowrap">数据格式</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>gradOut</td>
      <td>输入</td>
      <td>梯度反向输入，公式中的`SmoothL1Loss`，Device侧的aclTensor。shape需要与self、target满足<a href="../../docs/zh/context/broadcast_relationship.md">broadcast关系</a>，数据类型与self、target的数据类型需满足数据类型推导规则（参见<a href="../../docs/zh/context/deduction_relationship.md">互推导关系</a>），支持<a href="../../docs/zh/context/non_contiguous_tensor.md">非连续的Tensor</a>。</td>
      <td>BFLOAT16、FLOAT16、FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>self</td>
      <td>输入</td>
      <td>公式中的`x`，Device侧的aclTensor。shape需要与gradOut、target满足<a href="../../docs/zh/context/broadcast_relationship.md">broadcast关系</a>，数据类型与gradOut、target的数据类型需满足数据类型推导规则（参见<a href="../../docs/zh/context/deduction_relationship.md">互推导关系</a>），支持<a href="../../docs/zh/context/non_contiguous_tensor.md">非连续的Tensor</a>。</td>
      <td>BFLOAT16、FLOAT16、FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>target</td>
      <td>输入</td>
      <td>公式中的`y`，Device侧的aclTensor。shape需要与gradOut、self满足<a href="../../docs/zh/context/broadcast_relationship.md">broadcast关系</a>，数据类型与gradOut、self的数据类型需满足数据类型推导规则（参见<a href="../../docs/zh/context/deduction_relationship.md">互推导关系</a>），支持<a href="../../docs/zh/context/non_contiguous_tensor.md">非连续的Tensor</a>。</td>
      <td>BFLOAT16、FLOAT16、FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>reduction</td>
      <td>输入</td>
      <td>计算属性，指定要应用到输出的缩减，Host侧的整型。取值支持0('none')|1('mean')|2('sum')。'none'表示不应用减少，'mean'表示输出的总和将除以输出中的元素数，'sum'表示输出将被求和。</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>beta</td>
      <td>输入</td>
      <td>计算属性，指定在L1和L2损失之间更改的数值，即公式中的分界阈值beta（对应算子属性sigma）。该值必须是非负的。</td>
      <td>FLOAT32</td>
      <td>-</td>
    </tr>
    <tr>
      <td>gradInput</td>
      <td>输出</td>
      <td>计算输出。shape为gradOut、self、target的<a href="../../docs/zh/context/broadcast_relationship.md">broadcast结果</a>（本算子反向输出不随reduction收缩），支持<a href="../../docs/zh/context/non_contiguous_tensor.md">非连续的Tensor</a>。</td>
      <td>BFLOAT16、FLOAT16、FLOAT32</td>
      <td>ND</td>
    </tr>
  </tbody></table>

- <term>Atlas A2系列产品</term>、<term>Atlas A3系列产品</term>、<term>Ascend 950PR&950DT系列产品</term>：数据类型支持BFLOAT16、FLOAT16、FLOAT32。

## 约束说明

- 空 Tensor：
    - aclnn API 通路：任一输入（gradOut、self、target）为空 Tensor 时，aclnnSmoothL1LossBackwardGetWorkspaceSize 直接返回成功，workspaceSize 为 0，不执行计算。
    - reduction 取值为'mean'且 predict（self）为空 Tensor 时，算子内部按非法输入报错。
    - GEIR/kernel 直调通路：零长度输入在 tiling 阶段被拒绝（报错信息形如"The 0 input's dim index(0) must be a positive number"），与 aclnn API 通路行为存在分层差异。
- 动态 Shape 与动态 Rank：
    - 算子定义开启动态编译、动态 Rank 与动态 Shape 能力，Host 推导阶段接受未知维（-1/-2）标记。
    - tiling 阶段要求各维度为正数，具体化后维度小于等于 0 的输入会被拒绝。
- 维度上界：各输入/输出 Tensor 的维度（rank）上限为 8；rank-0 标量输入会被按 {1} 归一处理。
- 数据格式：仅支持 ND。
- 精度与特殊值：
    - FLOAT16、BFLOAT16 输入在算子内部提升至 FLOAT32 计算后回写为输出数据类型。
    - 输入包含 NaN/Inf 时，输出按浮点语义传播。
    - beta（sigma）为 0 时，当前实现在 |x-y|<beta 分段输出 NaN，属已知缺陷（另行整改），此处仅如实记录，不构成使用承诺。

## 调用说明

| 调用方式   | 样例代码           | 说明                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| aclnn API  | [test_aclnn_smooth_l1_loss_backward.cpp](examples/arch35/test_aclnn_smooth_l1_loss_backward.cpp) | 通过[aclnnSmoothL1LossBackward](docs/aclnnSmoothL1LossBackward.md)接口方式调用SmoothL1LossBackward算子。 |
