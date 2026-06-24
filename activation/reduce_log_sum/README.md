# ReduceLogSum

## 产品支持情况

| 产品 | 是否支持 |
| ---- | :----:|
|Ascend 950PR/Ascend 950DT|√|
|Atlas A3 训练系列产品/Atlas A3 推理系列产品|√|
|Atlas A2 训练系列产品/Atlas A2 推理系列产品|×|
|Atlas 200I/500 A2 推理产品|×|
|Atlas 推理系列产品|√|
|Atlas 训练系列产品|×|
|Kirin X90 处理器系列产品|√|
|Kirin 9030 处理器系列产品|√|

## 功能说明

- 算子功能：对输入张量沿指定轴进行 log(sum(exp(x))) 归约计算。

## 参数说明

<table style="undefined;table-layout: fixed; width: 1100px"><colgroup>
  <col style="width: 150px">
  <col style="width: 150px">
  <col style="width: 350px">
  <col style="width: 250px">
  <col style="width: 200px">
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
      <td>待进行 ReduceLogSum 计算的输入张量。</td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>axes</td>
      <td>输入</td>
      <td>指定归约的轴。空 axes 表示对所有维度归约。</td>
      <td>INT32、INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>keep_dims</td>
      <td>属性</td>
      <td>是否保持归约后的维度（size=1）。默认值为 false。</td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>ReduceLogSum 计算结果。与输入 x 同 dtype。</td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
  </tbody></table>

- Atlas 推理系列产品：不支持 BFLOAT16。
- Kirin X90/Kirin 9030 处理器系列产品: 不支持 BFLOAT16。

## 约束说明

- axes 值必须在 [-rank, rank-1] 范围内。
- 不允许重复 axes。
- Workspace = 0（normal 模板）。

## 调用说明

| 调用方式   | 样例代码           | 说明                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| 图模式调用  | [test_geir_reduce_log_sum.cpp](examples/arch35/test_geir_reduce_log_sum.cpp) | 通过算子 IR 构图方式调用 ReduceLogSum 算子。 |
