# NormalizeBBox

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 950PR/Ascend 950DT</term>                       |    √     |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>     |    ×     |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>     |    ×     |

> 首版仅在 <term>Ascend 950PR/Ascend 950DT</term>（`DAV_3510`，arch35 RegBase）上以 AscendC 重实现。

## 功能说明

- 算子功能：将目标检测预选框的绝对像素坐标，按对应图像的高（height）与宽（width）逐 batch 归一化到 `[0, 1]` 区间。每个框由 4 个坐标构成，y 系坐标除以 height、x 系坐标除以 width。
- 计算公式：

  对第 b 个 batch，令 $h = shapeHw[b, 0]$、$w = shapeHw[b, 1]$（int32 转 float）：

  $$
  y_{b,i} = boxes_{b,i} / [h, w, h, w]
  $$

  其中 $i$ 遍历该 batch 内的每个框。boxes 第 0 维为 batch，coord 轴（大小为 4）与 batch 之间可有任意多个中间维（其乘积为每 batch 的框数 num），boxes 的 rank 支持 2~8。`reversedBox` 仅改变 coord 轴在内存中的位置，不改变数学语义：

  - `reversedBox = false`：boxes 形如 $(batch, \ldots, 4)$，coord 轴在最后一维（如 $(batch, num, 4)$、$(batch, H, W, 4)$）。
  - `reversedBox = true`：boxes 形如 $(batch, 4, \ldots)$，coord 轴在第 1 维（如 $(batch, 4, num)$、$(batch, 4, H, W)$）。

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
      <td>boxes</td>
      <td>输入</td>
      <td>表示传入的框绝对坐标张量，公式中的boxes。rank 2-8，dim0=batch，coord轴大小为4，中间维乘积为num。</td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>shapeHw</td>
      <td>输入</td>
      <td>逐 batch 的图像尺寸，[0]=height、[1]=width。rank 2，dim1 == 3。</td>
      <td>INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>reversedBox</td>
      <td>属性</td>
      <td>可选，boxes 坐标排布开关，默认 false。</td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>表示归一化后的输出张量，公式中的y。dtype/shape 与 boxes 一致。</td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## 约束说明

- `shapeHw` 的 batch（dim0）必须与 `boxes` 的 batch（dim0）一致。
- `boxes` 的 rank 须在 [2, 8] 范围内。`reversedBox = false` 时 `boxes` 末维须为 4；`reversedBox = true` 时 `boxes` 的 dim1 须为 4。

## 调用说明

| 调用方式 | 调用样例                                                                          | 说明                                                                                       |
|----------|-----------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------|
| aclnn调用 | [test_aclnn_normalize_bbox](./examples/test_aclnn_normalize_bbox.cpp)             | 通过[aclnnNormalizeBBox](./docs/aclnnNormalizeBBox.md)接口方式调用NormalizeBBox算子。      |
| 图模式调用 | [test_geir_normalize_bbox](./examples/test_geir_normalize_bbox.cpp)               | 通过GE图模式构建NormalizeBBox算子图并执行RunGraph验证。                                     |
