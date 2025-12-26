# SyncBnTrainingUpdateV2

##  产品支持情况

| 产品 | 是否支持 |
| ---- | :----:|
|Atlas A2 训练系列产品/Atlas 800I A2 推理产品/A200I A2 Box 异构组件|√|

## 功能说明

- 计算批次 mean/var 并以 momentum 更新 running_mean/var；输出归一化结果。

- 计算公式：
$$
N = \sum_{i=0}^{K-1} n_i \quad (\text{总元素数，} K \text{为核数})
$$
$$
sum = \sum_{i=0}^{K-1} sum_i \quad (\text{全局总和})
$$
$$
sum\_sq = \sum_{i=0}^{K-1} sum\_sq_i \quad (\text{全局平方和})
$$
$$
\mu = \frac{sum}{N} \quad (\text{全局均值})
$$
$$
\text{var} = \frac{sum\_sq}{N} - \mu^2 \quad (\text{全局方差})
$$
$$
\hat{x}_{i,j} = x_{i,j} - \mu \quad (\text{子块元素中心化})
$$
$$
\sigma_{\varepsilon, i,j} = \sqrt{\sigma^2 + \varepsilon} \quad (\text{稳定化标准差计算})
$$
$$
y_{i,j} = \frac{x_{i,j} - \mu}{\sqrt{\sigma^2 + \varepsilon}} \quad (\text{子块归一化结果})
$$
$$
\text{new\_running\_mean} = \text{momentum} \times \text{running\_mean} + (1 - \text{momentum}) \times \mu
$$
$$
\text{new\_running\_var} = \text{momentum} \times \text{running\_var} + (1 - \text{momentum}) \times \text{var}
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
      <td>该批次数据，对应公式中n_i。</td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>x2</td>
      <td>输入</td>
      <td>全局中均值和方差，对应公式中running_mean/var。</td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y1</td>
      <td>输出</td>
      <td>该批次数据归一化后的值。</td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y2</td>
      <td>输出</td>
      <td>更新后的均值和方差，对应公式中new_running_mean/var。</td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## 约束说明

- 只支持四维张量（N,C,H,W）,按C轴批处理化

## 调用说明

| 调用方式 | 调用样例                                                                   | 说明                                                           |
|--------------|------------------------------------------------------------------------|--------------------------------------------------------------|
| aclnn调用 | [test_aclnn_sync_bn_training_update_v2_example](./examples/test_aclnn_sync_bn_training_update_v2.cpp) | 通过aclnnSyncBnTrainingUpdateV2接口方式调用SyncBnTrainingUpdateV2算子。 |

## 贡献说明

| 贡献者 | 贡献方 | 贡献算子 | 贡献时间 | 贡献内容 |
| ---- | ---- | ---- | ---- | ---- |
| Shi xiangyang | 个人开发者 | SyncBnTrainingUpdateV2 | 2025/12/26 |SyncBnTrainingUpdateV2算子适配开源仓 |