# MaskedSoftmaxWithRelPosBias

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 950PR&950DT系列产品</term>                             |    √     |
| <term>Atlas A3系列产品</term>     |    √     |
| <term>Atlas A2系列产品</term> |    √     |
| <term>Atlas 200I/500 A2推理产品</term>                      |    ×     |
| <term>Atlas推理系列产品</term>                             |    √     |
| <term>Atlas训练系列产品</term>                              |    ×     |
| <term>Kirin X90处理器系列产品</term> | √ |
| <term>Kirin 9030处理器系列产品</term> | √ |

## 功能说明

- 算子功能：替换在swinTransformer中使用window attention计算softmax的部分。
- 计算公式：

  $$
  out=\operatorname{softmax}(scaleValue*x+attenMaskOptional+relativePosBias)
  $$

## 参数说明

<table style="undefined;table-layout: fixed; width: 1576px"><colgroup>
  <col style="width: 170px">
  <col style="width: 170px">
  <col style="width: 312px">
  <col style="width: 213px">
  <col style="width: 100px">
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
      <td>x</td>
      <td>输入</td>
      <td>对应公式中的x。支持shape为4维(B*W, N, S1, S2)和5维(B, W, N, S1, S2)。</td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>attenMaskOptional</td>
      <td>可选输入</td>
      <td>对应公式中的attenMaskOptional。当不需要时为空指针。支持shape为3维(W, S1, S2)、4维(W, 1, S1, S2)和5维(1, W, 1, S1, S2)。</td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>relativePosBias</td>
      <td>输入</td>
      <td>对应公式中的relativePosBias。支持shape为3维(N, S1, S2)、4维(1, N, S1, S2)和5维(1, 1, N, S1, S2)。</td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>scaleValue</td>
      <td>可选属性</td>
      <td>对应公式中的scaleValue。默认值1.0。ACLNN 形参为 double，内部按 float32 使用；请传入 float32 可表示的有限值，NaN/±Inf 报错，超出 float32 范围的有限值会被转换（可能为 inf），不在契约保证范围内。</td>
      <td>DOUBLE（内部按 FLOAT32 使用）</td>
      <td>-</td>
    </tr>
    <tr>
      <td>innerPrecisionMode</td>
      <td>可选属性</td>
      <td>精度模式参数。默认值0，保留 int64 字段，当前仅支持0。</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>out</td>
      <td>输出</td>
      <td>对应公式中的out。支持shape为4维(B*W, N, S1, S2)和5维(B, W, N, S1, S2)。</td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
  </tbody></table>

- <term>Atlas推理系列产品</term>：不支持BFLOAT16，且不支持输入S2非32Byte对齐的场景。
- <term>Kirin X90处理器系列产品</term>、<term>Kirin 9030处理器系列产品</term>：所有输入、输出的数据类型不支持BFLOAT16。

## 约束说明

> 参数表中的 `attenMaskOptional`、`relativePosBias`、`scaleValue`、`innerPrecisionMode` 为 ACLNN C 头参数名；对应 IR/OpDef 名为 `atten_mask`、`relative_pos_bias`、`scale_value`、`inner_precision_mode`。

- x 仅支持 FLOAT、FLOAT16、BFLOAT16；attenMaskOptional（非空时）、relativePosBias、out 的 dtype 必须与 x 一致。
- scaleValue 的 ACLNN 形参为 double，内部按 float32 使用；传入须为 float32 可表示的有限值，NaN/±Inf 报错，超出 float32 范围的有限值会被转换（可能为 inf），不在契约保证范围内；innerPrecisionMode 为 int64 保留字段，默认 0，仅支持 0。
- x 为 4 维 (B*W, N, S1, S2) 且提供 attenMaskOptional 时，按 mask 的 W 轴对 D=B*W 做整除分解（要求 D%W==0）；B>1 时该合并轴分解规则由本约束定义。
- 空 tensor 不支持，调用方不应依赖其行为：若输出张量为 0 元素，ACLNN 框架会在 tiling 前短路并直接返回成功，不执行 kernel，也不校验输出与 x 的形状/元素数是否一致；若 attenMaskOptional 或 relativePosBias 为 0 元素而输出非空，host tiling 的 0 维校验返回 ACLNN_ERR_INNER_TILING_ERROR(561002)。
- 设备侧 UB 必须能容纳文档“minComputeSize”给出的下界。
- 动态 Shape/动态 Rank：OpDef 开启 DynamicShapeSupportFlag/DynamicRankSupportFlag，但公开文档未承诺 -1/-2 描述符的具体语义；未知维输入由 tiling 按实际运行期 shape 处理，无法确定时拒绝。
- 错误码约定：ACLNN 执行器对 x/relativePosBias/out 不在支持域的数据类型、需布局转换的数据格式（如 FRACTAL_NZ）返回 ACLNN_ERR_PARAM_INVALID(161002)；x 与 attenMaskOptional/relativePosBias/out 的 dtype 不一致（含 attenMaskOptional 使用不支持类型）、shape/维度/尺寸或 tiling/UB 越界返回 ACLNN_ERR_INNER_TILING_ERROR(561002)；必选指针为空返回 ACLNN_ERR_PARAM_NULLPTR(161001)。Kernel/GEIR 入口沿用框架属性校验错误，无独立错误码契约。

## 调用说明

| 调用方式   | 样例代码           | 说明                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| aclnn接口  | [test_aclnn_masked_softmax_with_rel_pos_bias](examples/test_aclnn_masked_softmax_with_rel_pos_bias.cpp) | 通过[aclnnMaskedSoftmaxWithRelPosBias](docs/aclnnMaskedSoftmaxWithRelPosBias.md)接口方式调用MaskedSoftmaxWithRelPosBias算子。 |
| 图模式 | [test_geir_masked_softmax_with_rel_pos_bias](examples/test_geir_masked_softmax_with_rel_pos_bias.cpp)  | 通过[算子IR](op_graph/masked_softmax_with_rel_pos_bias_proto.h)构图方式调用MaskedSoftmaxWithRelPosBias算子。         |
