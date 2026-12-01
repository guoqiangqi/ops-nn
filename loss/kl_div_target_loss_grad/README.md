# KlDivTargetLossGrad

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 950PR&950DT系列产品</term>   |     √    |
|  <term>Atlas A3系列产品</term>  |     ×    |
|  <term>Atlas A2系列产品</term>     |     ×    |
|  <term>Atlas 200I/500 A2推理产品</term>    |     ×    |
|  <term>Atlas推理系列产品</term>     |     ×    |
|  <term>Atlas训练系列产品</term>    |     ×    |

## 功能说明

- 算子功能：进行[aclnnKlDiv](https://gitcode.com/cann/ops-math/blob/master/math/kl_div_v2/docs/aclnnKlDiv.md) api的结果的target反向计算。

- 计算公式：

$$
out =
\begin{cases}
gradOutput * (log(target) - self + 1), ~~~~~~~~~~~~~~~~~~~~~~~~~logTarget=False \\
gradOutput * exp(target) * (target - self +1), ~~~~~~~~~~logTarget=True
\end{cases}
$$

  再按`reduction`对梯度做缩放：

$$
out = \begin{cases}
out, & reduction = none \\
out, & reduction = sum \\
out / N_{total}, & reduction = mean \\
out / N_{batch}, & reduction = batchmean
\end{cases}
$$

  其中 $N_{total}$ 为`target`的元素总数， $N_{batch}$ 为`target`的第0维大小（batch数）。

## 参数说明

<table style="undefined;table-layout: fixed; width: 1420px"><colgroup>
  <col style="width: 215px">
  <col style="width: 163px">
  <col style="width: 287px">
  <col style="width: 439px">
  <col style="width: 135px">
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
        <td>gradOutput</td>
        <td>输入</td>
        <td>梯度反向输入，公式中的gradOutput。shape需要能够广播到target的shape，即<a href="../../docs/zh/context/broadcast_relationship.md">broadcast</a>(target, gradOutput)的结果形状与target的shape相同。维度不超过8维。</td>
        <td>FLOAT、FLOAT16、BFLOAT16</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>self</td>
        <td>输入</td>
        <td>输入张量，公式中的self。shape需要能够广播到target的shape，即<a href="../../docs/zh/context/broadcast_relationship.md">broadcast</a>(target, self)的结果形状与target的shape相同。维度不超过8维。</td>
        <td>FLOAT、FLOAT16、BFLOAT16</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>target</td>
        <td>输入</td>
        <td>输入张量，公式中的target。其shape决定输出out的shape；gradOutput与self的shape均需能广播到target的shape。维度不超过8维。</td>
        <td>FLOAT、FLOAT16、BFLOAT16</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>reduction</td>
        <td>属性</td>
        <td>指定要应用到输出的缩减方式，支持0(none) | 1(mean) | 2(sum) | 3(batchmean)。
            <ul>
            <li>0(none)：不应用缩减</li>
            <li>1(mean)：输出的总和将除以target的元素总数（out与target同shape）</li>
            <li>2(sum)：输出将被求和</li>
            <li>3(batchmean)：输出的总和将除以target第0维的大小（batch数）</li>
            </ul>
        </td>
        <td>STRING</td>
        <td>-</td>
      </tr>
      <tr>
        <td>logTarget</td>
        <td>属性</td>
        <td>是否对target进行log空间转换。</td>
        <td>BOOL</td>
        <td>-</td>
      </tr>
      <tr>
        <td>out</td>
        <td>输出</td>
        <td>输出的损失梯度，公式中的out。shape与target相同。</td>
        <td>FLOAT、FLOAT16、BFLOAT16</td>
        <td>ND</td>
      </tr>
    </tbody></table>

## 约束说明

- 数据格式仅支持ND。
- gradOutput、self、target与out的数据类型必须一致，取值仅支持FLOAT、FLOAT16、BFLOAT16。
- out的shape必须与target的shape相同。
- gradOutput与self的shape需能分别广播到target的shape，即broadcast(target, gradOutput)与broadcast(target, self)的结果shape均须与target的shape相同（self只能沿广播维放大到target的shape，不能使广播结果超出target的shape），否则通过aclnn API调用时返回ACLNN_ERR_PARAM_INVALID（161002）。
- gradOutput、self、target与out的维度个数（rank）均不超过8。
- reduction为mean或batchmean时，target不可为空Tensor（存在元素数为0的维度），否则tiling阶段报错；缩放系数以target的元素总数（mean）/target第0维大小（batchmean）为基准。
- 空Tensor（存在零长度维、元素总数为0）：self为空Tensor时，通过aclnn API调用第一段接口直接返回ACLNN_SUCCESS且workspaceSize为0，不下发设备计算，out内容保持调用前的内存内容。
- 通过aclnn API调用时所有输入shape必须已确定，不支持未知维。

## 调用说明

| 调用方式 | 调用样例                                                                   | 说明                                                           |
|--------------|------------------------------------------------------------------------|--------------------------------------------------------------|
| aclnn调用 | [test_aclnn_kl_div_target_backward](./examples/test_aclnn_kl_div_target_backward.cpp) | 通过[aclnnKlDivTargetBackward](./docs/aclnnKlDivTargetBackward.md)接口方式调用KlDivTargetLossGrad算子。 |
