# FusedMulApplyMomentum

## 产品支持情况

| 产品 | 是否支持 |
| :----------------------------------------- | :------:|
| <term>Ascend 950PR/Ascend 950DT</term> | √ |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term> | × |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> | × |
| <term>Atlas 200I/500 A2 推理产品</term> | × |
| <term>Atlas 推理系列产品</term> | × |
| <term>Atlas 训练系列产品</term> | × |

## 功能说明

- 算子功能：实现 SGD with Momentum 优化器的参数更新，融合梯度乘法（`grad = x1 * x2`），用于深度学习训练中反向传播后的参数更新阶段，适用于混合精度训练场景下的梯度缩放（Loss Scaling）。
- 计算公式：

  **标准模式**（use_nesterov = false）：

  $$
  \text{accum}_{t} = \text{accum}_{t-1} \cdot m + x_1 \cdot x_2
  $$

  $$
  \text{var}_{t} = \text{var}_{t-1} - \text{accum}_{t} \cdot \eta
  $$

  **Nesterov 模式**（use_nesterov = true）：

  $$
  \text{accum}_{t} = \text{accum}_{t-1} \cdot m + x_1 \cdot x_2
  $$

  $$
  \text{var}_{t} = \text{var}_{t-1} - x_1 \cdot x_2 \cdot \eta - \text{accum}_{t} \cdot m \cdot \eta
  $$

  其中 $var$ 为模型参数，$accum$ 为动量累积器，$x_1$ 为梯度张量，$x_2$ 为梯度缩放因子，$m$ 为动量系数，$\eta$ 为学习率。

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
    <td>var</td>
    <td>输入</td>
    <td>待更新的模型参数，对应公式中 var<sub>t-1</sub>。</td>
    <td>FLOAT、FLOAT16</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>accum</td>
    <td>输入</td>
    <td>动量累积器，对应公式中 accum<sub>t-1</sub>。shape 与 var 一致。</td>
    <td>FLOAT、FLOAT16</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>lr</td>
    <td>输入</td>
    <td>学习率，对应公式中 η，标量。</td>
    <td>FLOAT、FLOAT16</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>x1</td>
    <td>输入</td>
    <td>梯度张量，对应公式中 x<sub>1</sub>。shape 与 var 一致。</td>
    <td>FLOAT、FLOAT16</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>momentum</td>
    <td>输入</td>
    <td>动量系数，对应公式中 m，标量，典型值 0.9。</td>
    <td>FLOAT、FLOAT16</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>x2</td>
    <td>输入</td>
    <td>梯度缩放因子，对应公式中 x<sub>2</sub>，标量。</td>
    <td>FLOAT、FLOAT16</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>use_nesterov</td>
    <td>属性</td>
    <td><ul><li>Nesterov 模式开关。</li><li>默认值为 false。</li></ul></td>
    <td>BOOL</td>
    <td>-</td>
  </tr>
  <tr>
    <td>use_locking</td>
    <td>属性</td>
    <td><ul><li>锁控制（TensorFlow 兼容保留，不使用）。</li><li>默认值为 false。</li></ul></td>
    <td>BOOL</td>
    <td>-</td>
  </tr>
  <tr>
    <td>outVar</td>
    <td>输出</td>
    <td>更新后的模型参数，对应公式中 var<sub>t</sub>。shape 和 dtype 与 var 一致。</td>
    <td>FLOAT、FLOAT16</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>outAccum</td>
    <td>输出</td>
    <td>更新后的动量累积器，对应公式中 accum<sub>t</sub>。shape 和 dtype 与 var 一致。</td>
    <td>FLOAT、FLOAT16</td>
    <td>ND</td>
  </tr>
</tbody></table>

## 约束说明

- var、accum、x1 三个 Tensor 的 shape 和数据类型必须完全一致。
- lr、momentum、x2 为标量（shape [1]），数据类型必须与 Tensor 的数据类型一致。
- FP16 输入时，内部计算提升到 FP32 进行，输出再转回 FP16，以保证长期训练中动量累积器的精度。
- use_locking 属性为 TensorFlow 兼容保留，Ascend C 实现中不使用。
- 算子默认确定性实现，相同输入产生相同输出。
- 不支持空 Tensor（0 元素）。
- Tensor rank 范围 0~8。

## 调用说明

<table><thead>
  <tr>
    <th>调用方式</th>
    <th>调用样例</th>
    <th>说明</th>
  </tr></thead>
<tbody>
  <tr>
    <td>aclnn 调用</td>
    <td><a href="examples/test_aclnn_fused_mul_apply_momentum.cpp">test_aclnn_fused_mul_apply_momentum</a></td>
    <td rowspan="2">参见<a href="examples/run.sh">编译与运行脚本</a>完成算子编译和验证。</td>
  </tr>
  <tr>
    <td>GE IR 构图</td>
    <td><a href="examples/test_geir_fused_mul_apply_momentum.cpp">test_geir_fused_mul_apply_momentum</a></td>
  </tr>
</tbody></table>
