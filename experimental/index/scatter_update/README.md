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
| aclnn接口调用 | [test_aclnn_inplace_scatter_update.cpp](../../../index/scatter/examples/test_aclnn_inplace_scatter_update.cpp)  | 通过aclnnInplaceScatterUpdate接口调用ScatterUpdate算子。         |

## 约束说明

- data 只支持四维，updates 的维度数量与 data 一致，axis 维大小等于 indices 长度，其余维度大小与 data 一致。
- indices 目前仅支持一维。
- 310B 不支持 INT32 data dtype（仅支持 FLOAT、FLOAT16、BFLOAT16、INT8）。

## UT 说明

- 用例形状照搬已合入主干的官方 ST 基准 `index/scatter/tests/st/atk_aclnnInplaceScatterUpdate.json`：data {1,7,1,7} 四维、indices {1} 一维、updates {1,7,1,7} 与 data 维度数量和大小一致、axis=-2。
- 测试范围仅覆盖 310B 目标下 scatter_update 主路径的正确性（先整表拷贝再 scatter），不扩展 dtype 组合与 axis 全组合。
- **UT 运行环境为 910B 仿真器，310B 以门禁编译为准**：仓内 kernel UT 框架（`AddOpTestCase`）的受支持仿真目标为 ascend910B1，故 UT 挂在 910B1 仿真器上验证逻辑正确性；310B 的编译验证由 CI 门禁承担。
- 多核阶段依赖由 kernel 内 `SyncAll()` 全核同步保障（同 `masked_scatter_v2` 先例）；UT 虽含 blockDim>1 的多核回归用例，但 910B 仿真器无法复现真实核间并发时序，不视为已完成多核竞态的实测验证。
- **ACLNN UT（`tests/ut/op_api/test_aclnn_scatter_update.cpp`）**：验证 `aclnnInplaceScatterUpdate` 两段接口（GetWorkspaceSize + 执行）的分派链连通性。910B1 仿真器上 `GetCurNpuArch() == DAV_2201`，走 Scatter OpDef 路径；310B 分支（DAV_3002 → ScatterUpdate OpDef）未覆盖，待真机验证。

## 贡献说明

| 贡献者      | 贡献方     | 贡献算子  | 贡献时间   | 贡献内容                |
| ----------- | ---------- | --------- | ---------- | ----------------------- |
| MuShui_CQ   | 个人开发者 | ScatterUpdate | 2026/11/19 | ScatterUpdate 算子适配开源仓 |
