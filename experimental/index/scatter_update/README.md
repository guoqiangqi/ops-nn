# ScatterUpdate

## 产品支持情况

| 产品                                                               | 是否支持 |
| ------------------------------------------------------------------ | :------: |
| Atlas 200I A2系列产品 |    √    |
| Ascend 310B系列（ ascend310b ） |    √    |

## 功能说明

- 算子功能：将 tensor updates 中的值按指定的轴 axis 和索引 indices 逐个更新 tensor data 中的值，结果写入 out。该算子为自定义算子语义，无对应的 tensorflow 或 pytorch 接口。
- 计算公式：

$$
out[..., indices[i], ...] = updates[..., i, ...] \quad (axis \轴上)
$$

即：对 axis 维上的每一行，out 沿 axis 的第 indices[i] 行被替换为 updates 的第 i 行，其余行与 data 保持一致。indices 支持负索引。

## 参数说明

<table style="undefined;table-layout: fixed; width: 820px"><colgroup>
  <col style="width: 100px">
  <col style="width: 150px">
  <col style="width: 190px">
  <col style="width: 260px">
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
      <td>data</td>
      <td>输入</td>
      <td>被更新的张量，只支持四维</td>
      <td>FLOAT、FLOAT16、BFLOAT16、INT8</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>indices</td>
      <td>输入</td>
      <td>axis 维上的索引，目前仅支持一维，支持负索引</td>
      <td>INT32、INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>updates</td>
      <td>输入</td>
      <td>更新值，维度数量与 data 一致，axis 维大小等于 indices 的长度，其余维度大小与 data 一致</td>
      <td>同data</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>axis</td>
      <td>属性</td>
      <td>更新的轴，取值范围 [-data维度数, data维度数-1]，默认 0</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>out</td>
      <td>输出</td>
      <td>更新后的张量，与 data 同形</td>
      <td>同data</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## 调用说明

| 调用方式   | 样例代码           | 说明                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| aclnn接口调用 | [test_aclnn_inplace_scatter_update.cpp](../../index/scatter/examples/test_aclnn_inplace_scatter_update.cpp)  | 通过aclnnInplaceScatterUpdate接口调用ScatterUpdate算子。         |

## 约束说明

- data 只支持四维，updates 的维度数量与 data 一致，axis 维大小等于 indices 长度，其余维度大小与 data 一致。
- indices 目前仅支持一维。

## UT 说明

- op_host 的 tiling/infershape UT 与 op_kernel 的双模式 UT 均以 `ascend310b` 为目标（`AddOpTestCase(scatter_update "ascend310b" ...)`）。
- 若 UT 仿真器暂不支持 ascend310b（本仓库 kernel UT 框架历史上以 ascend910B1 为主要验证目标），需在平台 CI 中先以受支持的仿真 soc 验证逻辑正确性，再将 soc 占位字段与 UT soc 参数一并切换到 ascend310b；形状构造等用例内容不随 soc 变化。

## 贡献说明

| 贡献者      | 贡献方     | 贡献算子  | 贡献时间   | 贡献内容                |
| ----------- | ---------- | --------- | ---------- | ----------------------- |
| MuShui_CQ   | 个人开发者 | ScatterUpdate | 2026/11/19 | ScatterUpdate 算子适配开源仓 |
