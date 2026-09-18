# ScatterElementsV2（MaxUnpool3d）

本目录提供 MaxUnpool3d 的 AscendC 实现。MaxUnpool3d 的计算本质是按 indices 将输入元素散射到输出张量，
与 ScatterElementsV2 的语义一致，因此不新增算子，而是复用 ScatterElementsV2（算子类型 `ScatterElementsV2`），
并为其增加一条分桶散射（bucket scatter）分支承接"输出远大于输入、更新点稀疏"的场景。

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>     |    √     |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>     |    √     |
| <term>Ascend 950PR/Ascend 950DT</term>                       |    ×     |
| <term>Atlas 200I/500 A2 推理产品</term>                      |    ×     |
| <term>Atlas 推理系列产品</term>                              |    ×     |
| <term>Atlas 训练系列产品</term>                              |    ×     |

## 功能说明

- 算子功能：[aclnnMaxPool](../../../pooling/max_pool_v3/docs/aclnnMaxPool.md) 在 3d 的逆运算。
  由 outputSize 决定 outRef 的 D、H、W 轴大小，并根据 indices 索引在 outRef 中填入 self 的元素值，
  其余位置都设置为 0。

- 计算公式：

  - 输入为 4 维（N、D、H、W）时：

    $$
    outRef[N][indices[N][i]] = self[N][i]
    $$

  - 输入为 5 维（N、C、D、H、W）时：

    $$
    outRef[N][C][indices[N][C][i]] = self[N][C][i]
    $$

    其中 outRef、indices 和 self 是最后两轴合为一轴、经过 reshape 得到的，i∈[0, D\*H\*W)。

## 参数说明

<table style="undefined;table-layout: fixed; width: 1576px"><colgroup>
  <col style="width: 180px">
  <col style="width: 130px">
  <col style="width: 330px">
  <col style="width: 340px">
  <col style="width: 100px">
  </colgroup>
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出</th>
      <th>描述</th>
      <th>数据类型</th>
      <th>数据格式</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>self</td>
      <td>输入</td>
      <td>公式中的 self，表示待转换的目标张量。数据类型与 outRef 一致，shape 与 indices 一致，维度为 4 维或 5 维。</td>
      <td>FLOAT、FLOAT16、BFLOAT16、INT16、INT32、INT64、INT8、UINT8、DOUBLE</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>indices</td>
      <td>输入</td>
      <td>公式中的 indices，表示输入 self 的元素在输出结果中的索引位置。shape 与 self 一致。</td>
      <td>INT32、INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>outputSize</td>
      <td>输入</td>
      <td>决定 outRef 的 D、H、W 轴大小。size 大小为 3，三个元素乘积值需大于等于 self 在 D、H、W 维度上的 size 乘积值。</td>
      <td>aclIntArray*（int64_t）</td>
      <td>-</td>
    </tr>
    <tr>
      <td>stride</td>
      <td>输入</td>
      <td>池化窗口移动步长。</td>
      <td>aclIntArray*（int64_t）</td>
      <td>-</td>
    </tr>
    <tr>
      <td>padding</td>
      <td>输入</td>
      <td>输入的填充大小。</td>
      <td>aclIntArray*（int64_t）</td>
      <td>-</td>
    </tr>
    <tr>
      <td>outRef</td>
      <td>输出</td>
      <td>公式中的 outRef，输出张量。数据类型与 self 一致；N、C 维度 size 与 self 相同，D、H、W 维度 size 与 outputSize 的三个元素值相等。</td>
      <td>FLOAT、FLOAT16、BFLOAT16、INT16、INT32、INT64、INT8、UINT8、DOUBLE</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## 约束说明

- self 的维度必须为 4 维或 5 维。
- self 与 indices 的 shape 必须一致；self 与 outRef 的数据类型必须一致。
- outputSize 的 size 必须等于 3，且三个元素乘积值不小于 self 在 D、H、W 维度上的 size 乘积值。
- 底层 ScatterElementsV2 的数据类型范围按层次区分，三者**有意不同**：

  | 层次 | 数据类型范围 | 说明 |
  |---|---|---|
  | aclnn 单算子（`aclnnMaxUnpool3d`） | FLOAT、FLOAT16、BFLOAT16、INT8、UINT8、INT16、INT32、INT64、DOUBLE | 其中 INT16 / INT64 / DOUBLE 由 AI CPU 承接 |
  | 图模式原型（`op_graph`） | FLOAT、FLOAT16、BFLOAT16、INT8、UINT8、INT16、INT32、INT64 | 语义类型集，不含 BOOL（图模式不下发 BOOL） |
  | AI Core 二进制（`op_host` def） | FLOAT、FLOAT16、BFLOAT16、INT8、UINT8、INT32、BOOL | 实际编译出二进制的组合；BOOL 仅服务 `aclnnScatter` 的无转置分支，INT16 / INT64 走 AI CPU 故不编二进制 |

## 调用说明

| 调用方式 | 调用样例 | 说明 |
|---|---|---|
| aclnn 调用 | [test_aclnn_max_unpool3d](./examples/test_aclnn_max_unpool3d.cpp) | 通过 [aclnnMaxUnpool3d](./docs/aclnnMaxUnpool3d.md) 接口方式调用。 |

## 贡献说明

| 贡献者 | 贡献方 | 贡献算子 | 贡献时间 | 贡献内容 |
| ---- | ---- | ---- | ---- | ---- |
| dududu121 | 个人开发者 | MaxUnpool3d | 2026/09/20 | 复用 ScatterElementsV2 实现 MaxUnpool3d，新增分桶散射分支承接输出远大于输入、更新点稀疏的场景 |
