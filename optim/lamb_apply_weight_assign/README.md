# LambApplyWeightAssign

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

- 算子功能：LAMB（Layer-wise Adaptive Moments optimizer for Batch training）优化器的"权重赋值/最终参数更新"融合算子，与 `LambApplyOptimizerAssign` 配对使用，承担 LAMB 优化器循环的最后一步。基于 `w_norm` 与 `g_norm` 计算 trust ratio（含 `w_norm > 0` / `g_norm > 0` 双重保护），缩放 `update`，再从 `input_param` 中减去最终的 `ratio_update_with_lr`，得到新参数 `out_param`。

- 计算公式：

$$
g\_norm\_plus = \begin{cases} g\_norm + 1 & g\_norm = 0 \\ g\_norm & g\_norm \neq 0 \end{cases}
$$

$$
ratio = \begin{cases} \dfrac{w\_norm}{g\_norm\_plus} & w\_norm > 0 \ \text{且}\ g\_norm > 0 \\ 1 & \text{其他} \end{cases}
$$

$$
out\_param = input\_param - ratio \cdot update \cdot inputlr
$$

> 2 个主张量 `update / input_param` 同 shape；3 个 scalar 张量 `w_norm / g_norm / inputlr` shape=(1,)，广播到主张量 shape 后逐元素计算。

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
    <tr><td>input0</td><td>输入</td><td>权重 L2 范数，公式中的 w_norm，标量张量 (1,)。</td><td>FLOAT、FLOAT16</td><td>ND</td></tr>
    <tr><td>input1</td><td>输入</td><td>梯度 L2 范数，公式中的 g_norm，标量张量 (1,)。</td><td>FLOAT、FLOAT16</td><td>ND</td></tr>
    <tr><td>input2</td><td>输入</td><td>学习率，公式中的 inputlr，标量张量 (1,)。</td><td>FLOAT、FLOAT16</td><td>ND</td></tr>
    <tr><td>input3</td><td>输入</td><td>来自 LambApplyOptimizerAssign 的更新方向，公式中的 update，主张量。</td><td>FLOAT、FLOAT16</td><td>ND</td></tr>
    <tr><td>input_param</td><td>输入</td><td>当前参数张量，公式中的 input_param，主张量。</td><td>FLOAT、FLOAT16</td><td>ND</td></tr>
    <tr><td>input_param</td><td>输出</td><td>新参数，公式中的 out_param（与输入 input_param 同名，in-place）。</td><td>FLOAT、FLOAT16</td><td>ND</td></tr>
  </tbody></table>

## 约束说明

- 5 个输入 + 1 个输出 dtype 必须**完全一致**（同为 FLOAT 或同为 FLOAT16）；不支持 BFLOAT16。
- 主张量 `input3` 与 `input_param` shape 必须完全一致，rank 范围 1 ≤ R ≤ 8。
- 3 个标量张量 `input0 / input1 / input2` 必须 shape = (1,)；输出 `input_param` 与主张量同 shape。
- 不支持 0-size tensor；元素总量上限 prod(shape) ≤ INT32_MAX。
- 精度阈值：FLOAT atol=rtol=1e-5；FLOAT16 atol=rtol=1e-3。

## 调用说明

| 调用方式 | 调用样例 | 说明 |
|----------|----------|------|
| aclnn调用 | [test_aclnn_lamb_apply_weight_assign](./examples/test_aclnn_lamb_apply_weight_assign.cpp) | 通过 [aclnnLambApplyWeightAssign](./docs/aclnnLambApplyWeightAssign.md) 接口方式调用本算子。 |
| 图模式调用 | [test_geir_lamb_apply_weight_assign](./examples/test_geir_lamb_apply_weight_assign.cpp) | 通过 [算子IR](./op_graph/lamb_apply_weight_assign_proto.h) 构图方式调用本算子。 |
