# LayerNormalizationGrad

## 产品支持情况

| 产品 | 是否支持 |
| ---- | :----:|
|Atlas A2 训练系列产品/Atlas 800I A2 推理产品|√|

## 功能说明

- 算子功能：计算层归一化（Layer Normalization）的反向梯度。

- 计算公式：

$$
x\_hat[i] = (x[i] - mean[i]) \times rstd[i]
$$

$$
dxhat[i] = dy[i] \times gamma
$$

$$
ds[i] = \sum_{j} dxhat[i,j] \times x\_hat[i,j]
$$

$$
db[i] = \sum_{j} dxhat[i,j]
$$

$$
dx[i] = rstd[i] \times (dxhat[i] - (db[i] + ds[i] \times x\_hat[i]) / D)
$$

$$
dgamma = \sum_{i} dy[i] \times x\_hat[i] \quad (axis=0)
$$

$$
dbeta = \sum_{i} dy[i] \quad (axis=0)
$$

其中：
- `dy [N, D]`：上游梯度
- `x [N, D]`：前向输入
- `gamma [D]`：缩放参数
- `mean [N]`：前向均值
- `rstd [N]`：前向标准差倒数 1/sqrt(var+eps)
- `D`：归一化维度大小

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
      <td>dy</td>
      <td>输入</td>
      <td>上游梯度输入，shape [N, D]。</td>
      <td>fp32/fp16/bf16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>x</td>
      <td>输入</td>
      <td>前向输入，shape [N, D]。</td>
      <td>fp32/fp16/bf16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>gamma</td>
      <td>输入</td>
      <td>缩放参数，shape [D]。</td>
      <td>fp32/fp16/bf16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>mean</td>
      <td>输入</td>
      <td>前向保存的均值，shape [N]。</td>
      <td>fp32/fp16/bf16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>rstd</td>
      <td>输入</td>
      <td>前向保存的1/sqrt(var+eps)，shape [N]。</td>
      <td>fp32/fp16/bf16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>dx</td>
      <td>输出</td>
      <td>对输入的梯度输出，shape与dy一致。</td>
      <td>fp32/fp16/bf16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>dgamma</td>
      <td>输出</td>
      <td>对gamma的梯度输出，shape与gamma一致。</td>
      <td>fp32/fp16/bf16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>dbeta</td>
      <td>输出</td>
      <td>对beta的梯度输出，shape与gamma一致。</td>
      <td>fp32/fp16/bf16</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## 约束说明

1. 所有输入（dy、x、gamma、mean、rstd）及输出（dx、dgamma、dbeta）的数据类型必须一致，支持 fp32、fp16、bf16。
2. 输入 dy 和 x 的 shape 必须完全一致。
3. gamma 的 shape 必须与 D 维度一致。
4. mean 和 rstd 的 shape 必须与 N 维度一致。
5. 输出 dx 的 shape 与 dy 一致，dgamma/dbeta 的 shape 与 gamma 一致。

## 调用说明

| 调用方式 | 调用样例 | 说明 |
|--------------|------------------------------------------------------------------------|--------------------------------------------------------------|
| aclnn调用 | [test_aclnn_layer_normalization_grad.cpp](./examples/test_aclnn_layer_normalization_grad.cpp) | 通过[aclnnLayerNormalizationGrad](./docs/aclnnLayerNormalizationGrad.md)接口方式调用LayerNormalizationGrad算子。 |

## 贡献说明

| 贡献者 | 贡献方 | 贡献算子 | 贡献时间 | 贡献内容 |
| ---- | ---- | ---- | ---- | ---- |
| Shi Xiangyang (shi-xiangyang225) | AISS Group, Harbin Institute of Technology (HIT) | LayerNormalizationGrad | 2026/5/13 | LayerNormalizationGrad算子适配开源仓（多核tiling、成本模型优化、列分块模式、aclnn测试通过） |
