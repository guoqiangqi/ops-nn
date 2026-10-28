# MseLossGrad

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

- 算子功能：均方误差函数[aclnnMseLoss](../mse_loss/docs/aclnnMseLoss.md)的反向传播，计算损失对预测值predict的梯度，输入predict、label、dout的shape支持broadcast。

- 版本演进：本算子（mse_loss_grad）以GE图模式交付，算子IR定义见[op_graph/mse_loss_grad_proto.h](./op_graph/mse_loss_grad_proto.h)，自身不导出aclnn接口；公开aclnn接口[aclnnMseLossBackward](../mse_loss_grad_v2/docs/aclnnMseLossBackward.md)由同仓[mse_loss_grad_v2](../mse_loss_grad_v2/README.md)提供。

- 计算公式：

  当`reduction`为`mean`时：

  $$
  MselossBackward(grad, x, y) = grad * (x - y) * 2 / x.numel()
  $$

  其中`x.numel()`表示`x`中的元素个数。如果`reduction`不是`mean`,那么：

  $$
  MselossBackward(grad, x, y) = grad * (x - y) * 2
  $$

## 参数说明

<table style="table-layout: fixed; width: 1576px"><colgroup>
  <col style="width: 170px">
  <col style="width: 170px">
  <col style="width: 200px">
  <col style="width: 200px">
  <col style="width: 170px">
  </colgroup>
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出/属性</th>
      <th>描述</th>
      <th>数据类型</th>
      <th>数据格式</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>predict</td>
      <td>输入</td>
      <td>公式中的输入x。</td>
      <td>BFLOAT16、FLOAT16、FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>label</td>
      <td>输入</td>
      <td>公式中的输入y。</td>
      <td>BFLOAT16、FLOAT16、FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>dout</td>
      <td>输入</td>
      <td>公式中的输入grad，梯度值。</td>
      <td>BFLOAT16、FLOAT16、FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>公式中的输出MselossBackward，shape为predict、label、dout三者broadcast之后的结果。</td>
      <td>BFLOAT16、FLOAT16、FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>reduction</td>
      <td>可选属性</td>
      <td>公式中的reduction，指定损失函数的计算方式：'none'表示不应用减少，'mean'表示输出的总和将除以x中的元素数，'sum'表示输出将被求和。默认值为'mean'。</td>
      <td>STRING</td>
      <td>-</td>
    </tr>
  </tbody></table>

## 约束说明

- 输入predict、label、dout与输出y的数据类型必须一致。
- 输入predict、label、dout的shape必须满足broadcast关系，输出y的shape为三者broadcast之后的结果。
- 属性reduction仅支持'none'、'mean'、'sum'，传入其他取值时算子执行报错。
- 空tensor：GE图模式下，任一输入包含0长度维（空tensor）时，算子在tiling阶段报错拒绝执行，其中reduction为'mean'时输入predict不能为空tensor；该行为与[aclnnMseLossBackward](../mse_loss_grad_v2/docs/aclnnMseLossBackward.md)接口“任一输入为空tensor时输出为空tensor”的语义不同。
- 通过aclnnMseLossBackward接口调用时：输入与输出的数据格式支持ND，支持非连续Tensor；out为stride-0（多个逻辑元素共享同一存储的别名视图）时的行为未定义。
- 动态Shape/动态Rank：本算子支持动态Shape与动态Rank编译。动态shape场景下，shape中的未知维度用-1表示；动态rank场景下，rank未知时用-2表示。shape与rank具体化后需满足上述数据类型一致与broadcast约束。
- 违反上述约束的输入在图编译或tiling阶段被拒绝执行；当前版本未定义算子专属错误码，报错为通用错误码。

## 调用说明

| 调用方式 | 样例代码 | 说明 |
|--------------|------------------------------------------------------------------------|----------------------------------------------------------------|
| aclnn API | [test_aclnn_mse_loss_backward](./examples/test_aclnn_mse_loss_backward.cpp) | 通过[aclnnMseLossBackward](../mse_loss_grad_v2/docs/aclnnMseLossBackward.md)接口方式调用mse_loss_grad算子，该aclnn接口由[mse_loss_grad_v2](../mse_loss_grad_v2/README.md)提供。 |
| GE图模式 | - | 通过[算子IR](./op_graph/mse_loss_grad_proto.h)（REG_OP(MseLossGrad)）构图方式调用mse_loss_grad算子。 |
