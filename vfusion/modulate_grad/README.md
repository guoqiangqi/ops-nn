# ModulateGrad

## 产品支持情况

<!-- npu="950" id1 -->
- <term>Ascend 950PR/Ascend 950DT</term>：支持
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>：支持
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>：支持
<!-- end id3 -->
<!-- npu="310b" id4 -->
- <term>Atlas 200I/500 A2 推理产品</term>：不支持
<!-- end id4 -->
<!-- npu="310p" id5 -->
- <term>Atlas 推理系列产品</term>：不支持
<!-- end id5 -->
<!-- npu="910" id6 -->
- <term>Atlas 训练系列产品</term>：不支持
<!-- end id6 -->

## 功能说明

- 算子功能：Modulate的反向传播算子。对输入`grad_output`沿L维归约，计算三个梯度：`grad_input = grad_output ⊙ scale`（scale沿L维广播）、`grad_scale = Σ_L(input ⊙ grad_output)`、`grad_shift = Σ_L(grad_output)`。

- 计算公式（B/L/D为输入的三个维度）：

$$
grad\_input_{b,l,d} = grad\_output_{b,l,d} \times scale_{b,d}
$$

$$
grad\_scale_{b,d} = \sum_{l=0}^{L-1} input_{b,l,d} \times grad\_output_{b,l,d}
$$

$$
grad\_shift_{b,d} = \sum_{l=0}^{L-1} grad\_output_{b,l,d}
$$

## 参数说明

<table style="table-layout: fixed; width: 980px"><colgroup>
  <col style="width: 130px">
  <col style="width: 130px">
  <col style="width: 330px">
  <col style="width: 230px">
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
    <tr>
      <td>grad_output</td>
      <td>输入</td>
      <td>反向传播的输出梯度，3维 [B, L, D]，shape必须与input一致。</td>
      <td>FLOAT16/FLOAT/BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>input</td>
      <td>输入</td>
      <td>Modulate正向的输入，3维 [B, L, D]，shape必须与grad_output一致。</td>
      <td>FLOAT16/FLOAT/BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>scale</td>
      <td>可选输入</td>
      <td>缩放系数，2维 [B, D]，两维分别与input的B/D一致；未提供时grad_input退化为grad_output。</td>
      <td>FLOAT16/FLOAT/BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>shift</td>
      <td>可选输入</td>
      <td>偏移系数，2维 [B, D]，两维分别与input的B/D一致；仅用于派生grad_shift。</td>
      <td>FLOAT16/FLOAT/BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>grad_input</td>
      <td>输出</td>
      <td>input的梯度，3维 [B, L, D]，与grad_output同shape同dtype。</td>
      <td>FLOAT16/FLOAT/BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>grad_scale</td>
      <td>可选输出</td>
      <td>scale的梯度，2维 [B, D]；仅在scale提供时输出。</td>
      <td>FLOAT16/FLOAT/BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>grad_shift</td>
      <td>可选输出</td>
      <td>shift的梯度，2维 [B, D]；仅在shift提供时输出。</td>
      <td>FLOAT16/FLOAT/BFLOAT16</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## 约束说明

- 输入grad_output与input的shape必须一致，均为3维 [B, L, D]。
- scale和shift是可选的2维张量 [B, D]，第一维需要和input的第一维shape相同，第二维需要和input的第三维shape相同；未提供scale/shift时，对应的grad_scale/grad_shift不输出。
- 数据格式仅支持ND。
- 各tensor的dtype必须一致，支持FLOAT16/FLOAT/BFLOAT16（内部统一升精度到FP32计算后按原dtype输出）。
- 支持空Tensor（B/L/D任一为0）：直接返回对应shape的空输出；此时scale和shift必须为空或缺失。
- 支持动态shape（含-1维度）：tiling在运行期按实际shape计算多核与UB切分，无需重新编译；rank固定为3。
- 默认确定性实现，相同输入始终产生相同输出。

## 调用说明

| 调用方式 | 调用样例                                                                   | 说明                                                           |
|--------------|------------------------------------------------------------------------|--------------------------------------------------------------|
| aclnn调用 | [test_aclnn_modulatebackward](./examples/test_aclnn_modulatebackward.cpp) | 通过[aclnnModulateBackward](./docs/aclnnModulateBackward.md)接口方式调用ModulateGrad算子。 |
