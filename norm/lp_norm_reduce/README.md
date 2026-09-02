# LpNormReduce

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 950PR/Ascend 950DT</term>                       |    √     |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>     |    √     |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>     |    √     |
| <term>Atlas 200I/500 A2 推理产品</term>                      |    √     |
| <term>Atlas 推理系列产品</term>                              |    √     |
| <term>Atlas 训练系列产品</term>                              |    √     |

本次仅新增Ascend 950上的Ascend C实现；其他产品继续沿用各版本已有的内置实现，本次不改变其支持范围和行为。产品表中的非Ascend 950条目表示历史内置实现可用，不表示本次已在相应产品复测。

下文的拆分阶段职责和属性ABI用于说明旧链；参数取值边界、轴规范化、动态/空Tensor行为等具体支持范围，均以本次Ascend 950实现为准。其他产品应以其对应版本资料和内置实现为准。

## 功能说明

- 算子功能：计算Lp范数的归约段。对输入`x`逐元素取绝对值后，沿属性`axes`指定的轴做归约，
  归约算子由属性`p`决定。本算子**只做归约，不做最后的$\frac{1}{p}$次开方**，
  完整的Lp范数由LpNormReduce与LpNormUpdate两个算子串联得到。

- 计算公式：记$a_i = \vert x_i \vert$，$S$为规范化后的归约轴集合（`axes`为空表示全轴，
  负轴按`axis + rank`折算，重复轴去重）。

  - `p`为0时，统计非零元素个数：

    $$
    y = \sum_{i \in S}{[a_i \neq 0]}
    $$

  - `p`为1时：

    $$
    y = \sum_{i \in S}{a_i}
    $$

  - `p`为其余非负有限整数时：

    $$
    y = \sum_{i \in S}{a_i^p}
    $$

  - `p`为2147483647（表示$+\infty$）时：

    $$
    y = \max\limits_{i \in S}{a_i}
    $$

  - `p`为-2147483648（表示$-\infty$）时：

    $$
    y = \min\limits_{i \in S}{a_i}
    $$

## 参数说明

本节所列数据类型、rank、完整INT64 `p`范围、重复轴和空Tensor语义是Ascend 950新增实现的验收规格。

<table style="undefined;table-layout: fixed; width: 1576px"><colgroup>
  <col style="width: 170px">
  <col style="width: 170px">
  <col style="width: 480px">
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
      <td>公式中的x。rank范围为0到8，支持动态shape与动态rank。</td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>p</td>
      <td>可选属性</td>
      <td>公式中的p，表示范数的整数阶。默认值为2。2147483647表示正无穷，-2147483648表示负无穷；除此之外支持完整的非负INT64范围，有限负数非法。执行有限阶幂运算时保持整数原值，不先转换为FLOAT。</td>
      <td>INT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>axes</td>
      <td>可选属性</td>
      <td>公式中的归约轴集合S。默认值为{}。空列表表示对所有轴归约。取值范围为[-rank(x), rank(x))，支持负轴与重复轴。</td>
      <td>LISTINT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>keepdim</td>
      <td>可选属性</td>
      <td>决定输出张量是否保留归约轴。为true时归约轴保留为长度1；为false时删除归约轴，全轴归约时输出为0维标量。默认值为false。</td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
    <tr>
      <td>epsilon</td>
      <td>可选属性</td>
      <td>为与旧ABI保持一致而保留的属性，在本算子中不参与计算，由后续LpNormUpdate消费。默认值为1e-12。</td>
      <td>FLOAT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>公式中的输出y。数据类型与x一致，shape由axes与keepdim决定。</td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## 约束说明

- 本算子是面向旧GEIR固化图的兼容算子，新增场景请使用LpNormReduceV2算子。
- 本算子只输出Lp范数的归约结果，不做$\frac{1}{p}$次开方；完整范数需再串联LpNormUpdate算子。
- 以下输入边界描述Ascend 950新增实现；其他产品继续遵循其内置实现及对应版本资料。
- 输入rank范围为0到8。rank-0输入只允许空`axes`；已知rank下越界轴会报错。
- 图推导阶段允许unknown rank和动态维；执行期实际storage shape必须具体且各维非负。非标量ND输入的storage rank必须与逻辑rank一致；rank-0标量允许物理shape为`[]`或`[1]`。元素总数乘积不得超过INT64_MAX。
- 有限`p`的归约域为空时输出0；若零长度维仅位于非归约轴，输出为空Tensor。正负无穷哨兵遇到空归约域时因`max`/`min`无定义而报错。
- 除-2147483648哨兵外，有限负`p`会报错。2147483648及更大的非负值仍按有限整数阶处理。
- 当`axes`指定到`x`中长度为1的轴时，计算结果可能存在精度差异。
- 仅提供GEIR/Kernel兼容路径，不新增aclnn接口。

## 调用说明

| 调用方式 | 样例代码 | 说明 |
| -------- | -------- | ---- |
| 图模式 | [test_geir_lp_norm_reduce.cpp](examples/test_geir_lp_norm_reduce.cpp) | 通过[算子IR](op_graph/lp_norm_reduce_proto.h)构图方式调用LpNormReduce算子。 |
| 完整旧链 | [test_geir_lp_norm_legacy_chain.cpp](examples/test_geir_lp_norm_legacy_chain.cpp) | 将LpNormReduce的reduce-only输出直接连接到LpNormUpdate，并校验完整Lp范数。 |
