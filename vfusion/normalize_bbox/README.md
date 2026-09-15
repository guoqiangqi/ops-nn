# NormalizeBBox

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 950PR/Ascend 950DT</term>   |     √    |
|  <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>   |     √    |
|  <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>     |     √    |
|  <term>Atlas 200I/500 A2 推理产品</term>    |     √    |
|  <term>Atlas 推理系列产品</term>     |     √    |
|  <term>Atlas 训练系列产品</term>    |     √    |

> 上表表示NormalizeBBox在各产品形态上的可得性。本仓Ascend C实现只注册到
> <term>Ascend 950PR/Ascend 950DT</term>；其他产品使用CANN内置实现，接口面以对应
> CANN版本为准，不由本目录的arch35代码承载。

## 功能说明

- 算子功能：将目标检测预选框的绝对像素坐标，按对应图像的高（height）与宽（width）逐batch换算为相对尺度。输入坐标位于有效图像范围内时，结果通常位于`[0, 1]`；算子本身不做截断，负坐标或越界坐标会按原值缩放。每个框由4个坐标构成，y系坐标除以height、x系坐标除以width。
- 计算公式：

  对第b个batch，令$h = shapeHw[b, 0]$、$w = shapeHw[b, 1]$：

  $$
  y_{b,i} = boxes_{b,i} / [h, w, h, w]
  $$

  其中$i$遍历该batch内的每个框。boxes第0维为batch，coord轴（大小为4）与batch之间可有任意多个中间维（其乘积为每batch的框数num），boxes的rank支持2～8。`reversedBox`仅改变coord轴在内存中的位置，不改变数学语义：

  - `reversedBox = false`：boxes形如$(batch, \ldots, 4)$，coord轴在最后一维（如$(batch, num, 4)$、$(batch, H, W, 4)$）。
  - `reversedBox = true`：boxes形如$(batch, 4, \ldots)$，coord轴在第1维（如$(batch, 4, num)$、$(batch, 4, H, W)$）。

  计算精度与`boxes`一致：FLOAT 路径将`shapeHw`从INT32转换为FLOAT后做除法；FLOAT16路径先转换为FLOAT，再转换为FLOAT16后做除法。因此超出FLOAT16有限范围的图像尺寸可能在转换时成为无穷值。

## 参数说明

下表及后续约束针对本仓 Ascend 950 实现。

<table style="table-layout: auto; width: 100%">
<thead>
    <tr>
    <th style="white-space: nowrap">参数名</th>
    <th style="white-space: nowrap">输入/输出/属性</th>
    <th style="white-space: nowrap">描述</th>
    <th style="white-space: nowrap">数据类型</th>
    <th style="white-space: nowrap">数据格式</th>
    </tr>
</thead>
<tbody>
    <tr>
    <td>boxes</td>
    <td>输入</td>
    <td>表示传入的框绝对坐标张量，公式中的boxes。rank 2-8，dim0=batch，coord轴大小为4，中间维乘积为num。</td>
    <td>FLOAT、FLOAT16</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>shapeHw</td>
    <td>输入</td>
    <td>逐batch的图像尺寸，[0]=height、[1]=width；第3个元素为保留位，本算子不参与计算。rank 2，dim1 == 3。</td>
    <td>INT32</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>reversedBox</td>
    <td>属性</td>
    <td>可选，boxes坐标排布开关，默认false。</td>
    <td>BOOL</td>
    <td>-</td>
    </tr>
    <tr>
    <td>y</td>
    <td>输出</td>
    <td>表示归一化后的输出张量，公式中的y。dtype/shape与boxes一致。</td>
    <td>FLOAT、FLOAT16</td>
    <td>ND</td>
    </tr>
</tbody>
</table>

## 约束说明

- `shapeHw`的batch（dim0）必须与`boxes`的batch（dim0）一致。
- `boxes`的rank须在[2, 8]范围内。`reversedBox = false`时`boxes`末维须为4；`reversedBox = true`时`boxes`的dim1须为4。
- 支持空 Tensor：batch 或任一非坐标轴为0时，`y`按`boxes`形状空出；坐标轴是固定结构轴，仍必须等于4，不能以0表示空 Tensor。
- Host不校验`shapeHw`中的高度和宽度取值；调用方通常应传入正数。0、负数或转换后溢出的值按对应浮点数据类型的除法语义处理，算子不做钳制或替换。
- 本算子不提供aclnn单算子接口。执行通路为GE图模式；同时提供TensorFlow
  `NormalizeBBox` 自定义节点的图导入parser，用于将TensorFlow图中的同名节点解析为GE
  `NormalizeBBox`。该parser不是TensorFlow CPU/GPU执行kernel。

## 调用说明

| 调用方式   | 样例代码           | 说明                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| 图模式接口  | [test_geir_normalize_bbox.cpp](examples/arch35/test_geir_normalize_bbox.cpp) | 通过GE图模式构建NormalizeBBox算子图并执行RunGraph验证。 |
| TensorFlow图导入 | [normalize_bbox_tf_plugin.cpp](framework/normalize_bbox_tf_plugin.cpp) | 注册TensorFlow origin op `NormalizeBBox`，无属性转换，导入后仍由GE图通路执行。 |
