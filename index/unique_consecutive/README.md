# UniqueConsecutive

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 950PR&950DT系列产品</term>                          |    √  |
| <term>Atlas A3系列产品</term>    |    ×    |
| <term>Atlas A2系列产品</term>     |    ×     |
| <term>Atlas 200I/500 A2推理产品</term>                      |    ×     |
| <term>Atlas推理系列产品</term>                             |    ×     |
| <term>Atlas训练系列产品</term>                              |    ×   |

## 功能说明

- 算子功能：去除输入中连续重复的元素，从每一个连续的相同元素组中消除除第一个元素之外的所有元素（即保留每段连续重复元素的第一个元素，对齐 torch.unique_consecutive 语义）。当dim不为空时，去除对应维度上的每一个张量后的重复张量。当输入中存在连续 +0/−0 混合序列时（IEEE754 中 +0 与 −0 按值比较相等），算子保留每段第一个元素，保证输出 0 值符号位与框架一致。
- 需求来源：GitCode issue #104（去重保留策略由"保留每段连续重复元素的最后一个元素"调整为"保留第一个元素"，解决连续 +0/−0 序列去重的精度问题；本次仅修改 kernel 内部去重保留策略，不改变接口定义、参数、数据类型支持及约束限制）。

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
    <tr>
      <td>x</td>
      <td>输入</td>
      <td>待进行UniqueConsecutive去重计算的入参。</td>
      <td>BF16、FLOAT16、FLOAT、INT8、INT16、INT32、INT64、UINT8、UINT16、UINT32、UINT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>return_idx</td>
      <td>输入属性</td>
      <td>是否返回self中各元素在输出y中的位置。</td>
      <td>BOOL</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>return_counts</td>
      <td>输入属性</td>
      <td>是否返回输出y中各元素重复次数。</td>
      <td>BOOL</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>axis</td>
      <td>输入属性</td>
      <td>去重维度。</td>
      <td>INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>out_idx</td>
      <td>输入属性</td>
      <td>指定输出idx和count的类型，默认INT64。</td>
      <td>INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>元素消除连续重复后的输出。</td>
      <td>BF16、FLOAT16、FLOAT、INT8、INT16、INT32、INT64、UINT8、UINT16、UINT32、UINT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>idx</td>
      <td>输出</td>
      <td>返回self中各元素在输出y中的位置，return_idx为True时生效。</td>
      <td>INT32、INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>count</td>
      <td>输出</td>
      <td>返回输出y中各元素重复次数，return_counts为True时生效。</td>
      <td>INT32、INT64</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## 约束说明

无

## 调用说明

| 调用方式 | 调用样例                                                                   | 说明                                                           |
|--------------|------------------------------------------------------------------------|----------------------------------------------------------------|
| aclnn调用 | [test_aclnn_unique_consecutive](./examples/test_aclnn_unique_consecutive.cpp) | 通过[aclnnUniqueConsecutive](./docs/aclnnUniqueConsecutive.md)接口方式调用UniqueConsecutive算子。 |
| 图模式调用 | [test_geir_unique_consecutive](./examples/test_geir_unique_consecutive.cpp) | 通过[算子IR](./op_graph/unique_consecutive_proto.h)构图方式调用UniqueConsecutive算子。 |
