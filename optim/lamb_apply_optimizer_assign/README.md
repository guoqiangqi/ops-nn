# LambApplyOptimizerAssign

## 产品支持情况

| 产品                                              | 是否支持 |
|:------------------------------------------------| :------: |
| <term>Ascend 950PR/Ascend 950DT</term>          |    √     |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>    |    ×     |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>    |    ×     |
| <term>Atlas 200I/500 A2 推理产品</term>             |    ×     |
| <term>Atlas 推理系列产品</term>                       |    ×     |
| <term>Atlas 训练系列产品</term>                       |    ×     |

> 本算子按 arch35（Ascend 950PR / DAV_3510）RegBase VF 链设计，仅在 Ascend 950 验证；A2/A3、910B、310 系列不支持。

## 功能说明

- 算子功能：LAMB（Layer-wise Adaptive Moments optimizer for Batch training）优化器的单步融合算子。融合 12 输入 / 3 输出的优化器状态更新（一阶动量 next_m、二阶动量 next_v）、bias correction，以及带 weight_decay 的更新方向计算。输出的 `update` 由配对算子 `LambApplyWeightAssign` 消费，完成最终参数更新。

- 计算公式：

$$
next\_v = beta\_2 \cdot inputv + (1 - beta\_2) \cdot grad \cdot grad
$$

$$
next\_m = beta\_1 \cdot inputm + (1 - beta\_1) \cdot grad
$$

$$
\widehat{next\_m} = \frac{next\_m}{1 - beta\_1^{\,steps}}, \quad
\widehat{next\_v} = \frac{next\_v}{1 - beta\_2^{\,steps}}
$$

$$
update = \frac{\widehat{next\_m}}{\sqrt{\widehat{next\_v}} + epsilon} + do\_use\_weight \cdot weight\_decay\_rate \cdot input\_param
$$

$$
m\_out = next\_m, \quad v\_out = next\_v
$$

> 其中 $beta^{\,steps}$ 以 $\exp(steps \cdot \log(beta))$ 计算，要求 $beta \in (0, 1)$。
> 4 个主张量 `grad / inputv / inputm / input_param` 同 shape；8 个 scalar 张量 shape=(1,)，广播到主张量 shape 后逐元素计算。

## 参数说明

<table style="undefined;table-layout: fixed; width: 980px"><colgroup>
  <col style="width: 100px">
  <col style="width: 150px">
  <col style="width: 280px">
  <col style="width: 330px">
  <col style="width: 120px">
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
    <tr><td>grad</td><td>输入</td><td>梯度，公式中的 grad，主张量。</td><td>FLOAT、FLOAT16</td><td>ND</td></tr>
    <tr><td>inputv</td><td>输入</td><td>上一步二阶动量，公式中的 inputv，主张量。</td><td>FLOAT、FLOAT16</td><td>ND</td></tr>
    <tr><td>inputm</td><td>输入</td><td>上一步一阶动量，公式中的 inputm，主张量。</td><td>FLOAT、FLOAT16</td><td>ND</td></tr>
    <tr><td>input3</td><td>输入</td><td>当前参数张量 input_param，主张量。</td><td>FLOAT、FLOAT16</td><td>ND</td></tr>
    <tr><td>mul0_x</td><td>输入</td><td>一阶动量衰减率 β₁ ∈ (0,1)，标量张量 (1,)。</td><td>FLOAT、FLOAT16</td><td>ND</td></tr>
    <tr><td>mul1_x</td><td>输入</td><td>1 - β₁（调用方预算），标量张量 (1,)。</td><td>FLOAT、FLOAT16</td><td>ND</td></tr>
    <tr><td>mul2_x</td><td>输入</td><td>二阶动量衰减率 β₂ ∈ (0,1)，标量张量 (1,)。</td><td>FLOAT、FLOAT16</td><td>ND</td></tr>
    <tr><td>mul3_x</td><td>输入</td><td>1 - β₂，标量张量 (1,)。</td><td>FLOAT、FLOAT16</td><td>ND</td></tr>
    <tr><td>add2_y</td><td>输入</td><td>防除零小量 ε > 0，标量张量 (1,)。</td><td>FLOAT、FLOAT16</td><td>ND</td></tr>
    <tr><td>steps</td><td>输入</td><td>当前步数（浮点表示），标量张量 (1,)。</td><td>FLOAT、FLOAT16</td><td>ND</td></tr>
    <tr><td>do_use_weight</td><td>输入</td><td>是否启用 weight_decay 的浮点 0/1 开关，标量张量 (1,)。</td><td>FLOAT、FLOAT16</td><td>ND</td></tr>
    <tr><td>weight_decay_rate</td><td>输入</td><td>权重衰减率，标量张量 (1,)。</td><td>FLOAT、FLOAT16</td><td>ND</td></tr>
    <tr><td>output0</td><td>输出</td><td>LAMB 更新方向 update。</td><td>FLOAT、FLOAT16</td><td>ND</td></tr>
    <tr><td>inputv</td><td>输出</td><td>更新后二阶动量（= next_v，与输入 inputv 同名 in-place）。</td><td>FLOAT、FLOAT16</td><td>ND</td></tr>
    <tr><td>inputm</td><td>输出</td><td>更新后一阶动量（= next_m，与输入 inputm 同名 in-place）。</td><td>FLOAT、FLOAT16</td><td>ND</td></tr>
  </tbody></table>

## 约束说明

- 12 个输入 + 3 个输出 dtype 必须**完全一致**（同为 FLOAT 或同为 FLOAT16）；不支持 BFLOAT16。
- 4 个主张量 `grad / inputv / inputm / input3` shape 必须完全一致，rank 范围 1 ≤ R ≤ 8。
- 8 个标量张量必须 shape = (1,)；3 个输出与主张量同 shape。
- 不支持 0-size tensor；元素总量上限 prod(shape) ≤ INT32_MAX。
- 精度阈值：FLOAT atol=rtol=1e-5；FLOAT16 atol=rtol=1e-3。

## 调用说明

| 调用方式 | 调用样例 | 说明 |
|----------|----------|------|
| aclnn调用 | [test_aclnn_lamb_apply_optimizer_assign](./examples/test_aclnn_lamb_apply_optimizer_assign.cpp) | 通过 [aclnnLambApplyOptimizerAssign](./docs/aclnnLambApplyOptimizerAssign.md) 接口方式调用本算子。 |
| 图模式调用 | [test_geir_lamb_apply_optimizer_assign](./examples/test_geir_lamb_apply_optimizer_assign.cpp) | 通过 [算子IR](./op_graph/lamb_apply_optimizer_assign_proto.h) 构图方式调用本算子。 |
