# AddExample

##  产品支持情况

| 产品 | 是否支持 |
| ---- | :----:|
|Ascend 950PR/Ascend 950DT|×|
|Atlas A3 训练系列产品/Atlas A3 推理系列产品|√|
|Atlas A2 训练系列产品/Atlas A2 推理系列产品|√|
|Atlas 200I/500 A2 推理产品|×|
|Atlas 推理系列产品|×|
|Atlas 训练系列产品|×|

## 功能说明

- 算子功能：完成加法计算。

- 计算公式：

$$
y = x1 + x2
$$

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
      <td>x1</td>
      <td>输入</td>
      <td>待进行add_example计算的入参，公式中的x1。</td>
      <td>FLOAT、INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>x2</td>
      <td>输入</td>
      <td>待进行add_example计算的入参，公式中的x2。</td>
      <td>FLOAT、INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>待进行add_example计算的出参，公式中的y。</td>
      <td>FLOAT、INT32</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## 约束说明

无

## 空 Tensor 行为说明

未核实/未声明支持。

- 结论：现有接口与文档证据均未声明 AddExample 支持空 Tensor（shape 含 0 维 / shape size 为 0）。本文档不对空 Tensor 作支持或拒绝结论，其实际行为未核实。
- 核查依据（只读静态检查，无设备测试）：
  - `op_host/add_example_def.cpp:23-47`：仅声明 dtype（FLOAT、INT32）、format（ND）与动态 Shape/动态 Rank，未声明空 Tensor 支持。
  - `op_host/add_example_infershape.cpp:36-41`：输入 shape 原样拷贝到输出，无 dim==0 特判或空 Tensor 分支。
  - `op_host/add_example_tiling.cpp:27,77-83,86`：要求 x1/x2/y 均为 4 维（`DIMS_LIMIT=4`），`totalIdx = GetShapeSize()` 无 dim==0 分支；`op_host/add_example_tiling.cpp:40-45` 仅将标量改写为 `{1}`。
  - `op_graph/add_example_proto.h:27-38`：仅描述 NCHW/NHWC 与 dtype，未声明空 Tensor。
  - `examples/test_aclnn_add_example.cpp:102-103`：注释“其他输入场景可能存在不支持情况”，样例 shape 为 `{32,4,4,4}`，不构成空 Tensor 支持证据。
- 未核实项：空 Tensor 是否被接受或拒绝、对应错误码与触发层，均未核实；不得据此推断上板行为。

## 调用说明

<table><thead>
  <tr>
    <th>调用方式</th>
    <th>调用样例</th>
    <th>说明</th>
  </tr></thead>
<tbody>
  <tr>
    <td>aclnn调用</td>
    <td><a href="./examples/test_aclnn_add_example.cpp">test_aclnn_add_example</a></td>
    <td rowspan="2">参见<a href="../../docs/zh/invocation/quick_op_invocation.md">算子调用</a>完成算子编译和验证。</td>
  </tr>
  <tr>
    <td>图模式调用</td>
    <td><a href="./examples/test_geir_add_example.cpp">test_geir_add_example</a></td>
  </tr>
</tbody>
</table>