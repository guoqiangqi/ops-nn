# PSROIPoolingGradV2

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 950PR/Ascend 950DT</term>                     |     √    |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>    |    ×     |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>    |    ×     |
| <term>Atlas 200I/500 A2 推理产品</term>                      |    ×     |
| <term>Atlas 推理系列产品</term>                               |    ×     |
| <term>Atlas 训练系列产品</term>                               |    ×     |

## 功能说明

PSROIPoolingGradV2将PS ROI Pooling的上游梯度按位置敏感通道映射和bin面积散射回输入特征图空间。对于形状为`[B*R, O, G, G]`的输入`x`和形状为`[B, 5, R]`的 `rois`，输出形状为`[B, O*G*G, H, W]`。

同一输出元素的重叠贡献按固定的batch/ROI顺序累加；ROI bin边界使用分离的FP32 乘法与加法，禁止FMA 收缩，以保证离散覆盖区域和结果确定性。

## 参数说明

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
|:--|:--:|:--|:--:|:--:|
| x | 输入 | PS ROI Pooling 上游梯度，shape为 `[B*R, O, G, G]`。 | FLOAT32 | ND |
| rois | 输入 | ROI 数据，shape为 `[B, 5, R]`，每项为 `[batch_id, x1, y1, x2, y2]`。 | FLOAT32 | ND |
| spatial_scale | 属性 | ROI 坐标缩放比例，必须有限且大于0。 | FLOAT32 | - |
| output_dim | 属性 | 输出通道数O，必须大于0。 | INT | - |
| group_size | 属性 | 位置敏感分组大小G，取值范围为 `[1, 127]`。 | INT | - |
| input_size | 属性 | 输出空间尺寸`[H, W]`，H/W 均大于0。 | LIST_INT | - |
| y | 输出 | 输入特征图梯度，shape为`[B, O*G*G, H, W]`。 | FLOAT32 | ND |

## 约束说明

- `x` 必须为4维，`rois` 必须为3维且 `rois.shape[1] == 5`。
- `x.shape == [B*R, output_dim, group_size, group_size]`。
- ROI 四个坐标必须有限且大于等于 0；`batch_id` 必须为整数且位于 `[0, B)`。
- `R == 0` 时返回正确 shape 的全零输出。
- 算子为确定性实现，相同输入多次运行bit-exact。

## 调用说明

<table><thead>
  <tr>
    <th>调用方式</th>
    <th>调用样例</th>
    <th>说明</th>
  </tr></thead>
<tbody>
  <tr>
    <td>图模式调用</td>
    <td><a href="./examples/test_geir_psroi_pooling_grad_v2.cpp">test_geir_psroi_pooling_grad_v2</a></td>
    <td>参见<a href="../../docs/zh/invocation/quick_op_invocation.md">算子调用</a>完成算子编译和验证。</td>
  </tr>
</tbody>
</table>
