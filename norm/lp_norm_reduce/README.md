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

<term>Ascend 950PR/Ascend 950DT</term>使用本仓Ascend C实现；其余产品使用CANN内置TBE实现。各产品的数据类型和已核验能力差异见“产品差异说明”。

## 功能说明

- 算子功能：计算Lp范数的归约段。对输入`x`逐元素取绝对值后，沿属性`axes`指定的轴做归约，
  归约算子由属性`p`决定。本算子**只做归约，不做最后的$\frac{1}{p}$次开方**，
  完整的Lp范数由LpNormReduce与匹配的LpNormUpdate两个算子串联得到。当前旧链的
  LpNormUpdate只支持FLOAT16和FLOAT，因此BFLOAT16仅是本算子的单节点能力。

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
      <td>必选输入</td>
      <td>公式中的x，表示待归约张量。rank范围为0到8，支持动态shape与动态rank。</td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>必选输出</td>
      <td>公式中的输出y。数据类型与x一致，shape由axes与keepdim决定。</td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>p</td>
      <td>可选属性</td>
      <td>公式中的p，表示范数的整数阶。默认值为2。2147483647表示正无穷，-2147483648表示负无穷；除此之外p须为非负整数。</td>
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
  </tbody></table>

### 产品差异说明

- <term>Ascend 950PR/Ascend 950DT</term>：本仓实现支持FLOAT16、FLOAT、BFLOAT16，格式为ND，
  rank范围为0到8，支持动态shape与动态rank；除两个无穷哨兵外，支持完整的非负INT64 `p`范围，
  有限阶幂运算保持整数原值。BFLOAT16只适用于LpNormReduce单节点；当前旧链LpNormUpdate
  不支持BFLOAT16。
- <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>、
  <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>、
  <term>Atlas 200I/500 A2 推理产品</term>、<term>Atlas 推理系列产品</term>和
  <term>Atlas 训练系列产品</term>：使用CANN内置TBE实现，支持FLOAT16、FLOAT和ND格式，
  rank范围为0到8，支持动态shape与动态rank，不支持BFLOAT16。

## 约束说明

- 本算子是面向旧GEIR固化图的兼容算子，新增场景请使用LpNormReduceV2算子。
- 本算子只输出Lp范数的归约结果，不做$\frac{1}{p}$次开方；FLOAT16/FLOAT完整范数可再串联
  匹配的LpNormUpdate算子。当前旧链LpNormUpdate不支持BFLOAT16。
- 以下输入边界描述<term>Ascend 950PR/Ascend 950DT</term>实现。
- 输入rank范围为0到8。rank-0输入只允许空`axes`；已知rank下越界轴会报错。
- 图推导阶段允许unknown rank和取值为-1的动态维，其他负维非法。执行期`x`的逻辑shape与
  storage shape都必须具体；非标量的rank及每一维必须完全相同，rank-0标量允许storage shape
  为`[]`或`[1]`。执行期`y`的逻辑shape与storage shape必须与`axes`、`keepdim`推导结果逐维
  一致且具体；标量输出的逻辑/storage shape兼容`[]`和`[1]`两种物化形式。为保证归约分段规模
  可表示，`x`所有非零维度的乘积不得超过INT64_MAX（含空Tensor）。
- 有限`p`的归约域为空时输出0；若零长度维仅位于非归约轴，输出为空Tensor。正负无穷哨兵遇到空归约域时因`max`/`min`无定义而报错。
- 除-2147483648哨兵外，有限负`p`会报错。2147483648及更大的非负值仍按有限整数阶处理。
- 当`axes`指定到`x`中长度为1的轴时，计算结果可能存在精度差异。
- 仅提供GEIR/Kernel兼容路径，不新增aclnn接口。

## 调用说明

| 调用方式 | 样例代码 | 说明 |
| -------- | -------- | ---- |
| 图模式 | [test_geir_lp_norm_reduce.cpp](examples/test_geir_lp_norm_reduce.cpp) | 通过[公共算子IR原型](../../common/inc/op_graph/op_nn_proto_extend.h)构图方式调用LpNormReduce算子。 |
| 完整旧链 | [test_geir_lp_norm_legacy_chain.cpp](examples/test_geir_lp_norm_legacy_chain.cpp) | 以FLOAT将LpNormReduce的reduce-only输出直接连接到匹配的LpNormUpdate，并校验完整Lp范数。 |
