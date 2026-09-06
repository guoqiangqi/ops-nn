# L2Normalize

## 产品支持情况

|产品|是否支持|
|:---|:---:|
|<term>Ascend 950PR/Ascend 950DT</term>|√|
|<term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>|√|
|<term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>|√|
|<term>Atlas 200I/500 A2 推理产品</term>|√|
|<term>Atlas 推理系列产品</term>|√|
|<term>Atlas 训练系列产品</term>|√|

## 功能说明

- 算子功能：沿属性`axis`指定的轴集对输入做L2归一化。先沿这些轴求平方和，用`eps`作为平方和的下限，再开方并将分母广播到输入形状后完成相除。

- 计算公式（沿属性`axis`指定的轴集归约，keepdims广播回全形状）：

  $$
  s = \sum_{axis} x^2
  $$

  $$
  n = \sqrt{\max(s, \ eps)}
  $$

  $$
  y = \frac{x}{n}
  $$

## 参数说明

<table style="table-layout: fixed; width: 1005px"><colgroup>
  <col style="width: 170px">
  <col style="width: 170px">
  <col style="width: 352px">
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
      <td>表示待归一化的非空张量，对应公式中的<code>x</code>。各维长度为正，维数取值范围为1~8，不支持0维标量。</td>
      <td>FLOAT16、FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>表示归一化结果，对应公式中的<code>y</code>。shape与数据类型与入参<code>x</code>一致。</td>
      <td>FLOAT16、FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>axis</td>
      <td>可选属性</td>
      <td>表示归约轴集合，对应公式中的<code>axis</code>。数组元素取值范围为[-<code>x</code>.dim(), <code>x</code>.dim()-1]，负值表示从末维起算，归一化后的轴不得重复；支持多个轴；为空数组时表示不做归约，此时每个元素自成一组。默认值为<code>{}</code>（空数组）。</td>
      <td>LIST_INT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>eps</td>
      <td>可选属性</td>
      <td>表示平方和的有限正数下限，对应公式中的<code>eps</code>，默认值为1e-4。</td>
      <td>FLOAT</td>
      <td>-</td>
    </tr>
  </tbody></table>

### 产品差异说明

各支持产品能力一致，无产品差异。

## 约束说明

- `eps`作用于平方和`s`而非其平方根，即分母为$\sqrt{\max(s, eps)}$。与反向算子L2NormalizeGrad的$\max(\sqrt{s}, eps)$口径不同。
- 公有输入输出格式均为ND。

## 调用说明

| 调用方式   | 样例代码           | 说明                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| 图模式 | [test_geir_l2_normalize](examples/test_geir_l2_normalize.cpp) | 通过[公共算子IR](../../common/inc/op_graph/op_nn_proto_extend.h)构图方式调用L2Normalize算子。 |
