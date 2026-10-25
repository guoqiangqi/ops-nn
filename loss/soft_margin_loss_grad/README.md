# SoftMarginLossGrad

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 950PR/Ascend 950DT</term>   |     √    |
|  <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>   |     √    |
|  <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>     |     √    |
|  <term>Atlas 200I/500 A2 推理产品</term>    |     ×    |
|  <term>Atlas 推理系列产品</term>     |     ×    |
|  <term>Atlas 训练系列产品</term>    |     √    |

## 功能说明

- 算子功能：求SoftMarginLoss反向传播的梯度值。
- 计算公式：

  SoftMarginLoss的前向计算公式如下：

  $$
  loss_i = ln(1 + exp(-predict_i \cdot label_i))
  $$

  对 $predict$ 求偏导得到反向梯度：

  $$
  gradient = cof \cdot \frac{-label \cdot exp(-predict \cdot label)}{1 + exp(-predict \cdot label)} \cdot dout
  $$

  其中reduction为mean时 $cof = 1/N$，否则 $cof = 1.0$。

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
      <td>predict</td>
      <td>输入</td>
      <td>网络正向前一层的预测值。shape与label、dout相互broadcast。</td>
      <td>FLOAT16、FLOAT32、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>label</td>
      <td>输入</td>
      <td>样本的标签值。shape与predict、dout相互broadcast。</td>
      <td>FLOAT16、FLOAT32、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>dout</td>
      <td>输入</td>
      <td>网络反向传播前一步的梯度值。shape与predict、label相互broadcast。</td>
      <td>FLOAT16、FLOAT32、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>gradient</td>
      <td>输出</td>
      <td>存储梯度计算结果，数据类型与输入一致，shape为predict、label、dout三者broadcast后的shape。</td>
      <td>FLOAT16、FLOAT32、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>reduction</td>
      <td>属性</td>
      <td>表示对反向求梯度计算结果做的reduce操作，取值为"none"/"mean"/"sum"，默认"mean"。</td>
      <td>STRING</td>
      <td>-</td>
    </tr>
  </tbody></table>

## 约束说明

kernel/GEIR不再额外限制有效rank≤8；保留4/8维执行路径，超过8维使用覆盖当前CANN gert::Shape容量25的路径。ACLNN共享接口仍保留A2原始rank≤8约束，两个通路的支持范围分开判定。

- 数据类型约束：通过GE图模式调用时，predict、label、dout与gradient的数据类型必须相同（同为FLOAT16、FLOAT32或BFLOAT16之一）；通过aclnn API调用时，输入数据类型需满足互转换关系，计算时自动提升为FP32，输出gradient的数据类型与out一致。
- 支持shape broadcast：predict、label、dout三者的shape相互broadcast（低维在前补1，各维非1值需一致，否则不支持），输出shape为三者broadcast的结果。
- 支持动态shape与动态rank（DynamicShapeSupportFlag=true、DynamicRankSupportFlag=true），输入shape无需在编译期固定。
- 空tensor短路：当任一输入为空tensor（numel=0）时，不执行计算，输出为空tensor并返回成功。
- reduction为"mean"时，cof的分母N取predict、label、dout三者broadcast后输出张量的元素数；当predict形状小于broadcast输出形状时（如predict [1,3]、label [2,3]、dout [2,3]），本算子的梯度缩放与旧版本实现（按predict元素数缩放）存在数值差异。

## 调用说明

| 调用方式   | 样例代码           | 说明                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| aclnn API  | [test_aclnn_soft_margin_loss_grad.cpp](examples/arch35/test_aclnn_soft_margin_loss_grad.cpp) | 通过[aclnnSoftMarginLossBackward](docs/aclnnSoftMarginLossBackward.md)接口方式调用SoftMarginLossGrad算子。 |
| GE图模式  | [test_geir_soft_margin_loss_grad.cpp](examples/arch35/test_geir_soft_margin_loss_grad.cpp) | 编译与运行见[GEIR示例说明](examples/arch35/README_GEIR.md)。通过GE图模式调用算子，算子IR原型定义见[soft_margin_loss_grad_proto.h](op_graph/soft_margin_loss_grad_proto.h)。 |


## 计算说明

FP32分支先将导数项q乘以归一化系数cof，再乘grad，即(q*cof)*grad。浮点运算顺序会影响舍入结果。

### 2026-10-25 当前交付实现
kernel/GEIR不再额外限制有效rank≤8；保留4/8维执行路径，超过8维使用覆盖当前CANN gert::Shape容量25的路径。ACLNN共享接口仍保留A2原始rank≤8约束，两个通路的支持范围分开判定。
kernel/GEIR以收到的predict元素数计算mean归一化，host双精度倒数舍入至FP32；按exp((-label)*predict)、(label*exp)*(-norm)、除以(1+exp)、乘dout的顺序执行。FP16/BF16保留FP32中间计算。ACLNN共享接口及其广播语义不变。
用例预期及执行状态见随用例同步的delivery-expectations.csv；历史FAIL保留，专项验收不改写为TTK原始PASS。最终包全量绑定仍待完成。
