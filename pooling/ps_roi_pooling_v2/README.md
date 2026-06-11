# PsRoiPoolingV2

## 贡献说明

| 贡献者      | 贡献算子 | 贡献时间       | 贡献内容     |
|----------|------|------------|----------|
| CANN-BOT SIMT | ps_roi_pooling_v2 | 2026/06/08 | 新增PSROI Pooling V2算子 |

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

- 算子功能：实现 PSROI Pooling V2（Position-Sensitive Region of Interest Pooling V2），对每个 ROI 区域按照位置敏感的分数图进行池化，将不同位置的 ROI 区域映射到对应的通道组，输出固定大小的位置敏感特征图。

- 计算公式：

$$
y[\text{roi\_idx}, c_{\text{out}}, p_h, p_w] = \frac{1}{\text{bin\_area}} \sum_{h=h_{\text{start}}}^{h_{\text{end}}-1} \sum_{w=w_{\text{start}}}^{w_{\text{end}}-1} x[\text{batch\_id}, c_{\text{in\_start}} + c_{\text{out}}, h, w]
$$

其中：
- $c_{\text{in\_start}} = (p_h \times \text{group\_size} + p_w) \times \text{output\_dim}$
- 坐标量化采用 Ascend 方式：$\text{roi\_start} = \lfloor x + 0.5 \rfloor \times \text{spatial\_scale}$，$\text{roi\_end} = (\lfloor x + 0.5 \rfloor + 1) \times \text{spatial\_scale}$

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
      <td>x</td>
      <td>输入</td>
      <td>输入特征图，shape (N, C, H, W)，C = output_dim × group_size × group_size</td>
      <td>FLOAT16、FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>rois</td>
      <td>输入</td>
      <td>ROI坐标数据，shape (batch, 5, rois_num)，每行为 [batch_id, x1, y1, x2, y2]</td>
      <td>FLOAT16、FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>位置敏感池化输出，shape (batch*rois_num, output_dim, group_size, group_size)</td>
      <td>FLOAT16、FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>spatial_scale</td>
      <td>属性（REQUIRED）</td>
      <td>空间缩放因子，将ROI坐标映射到特征图坐标系</td>
      <td>Float</td>
      <td>-</td>
    </tr>
    <tr>
      <td>output_dim</td>
      <td>属性（REQUIRED）</td>
      <td>输出通道维度（类别数+1）</td>
      <td>Int</td>
      <td>-</td>
    </tr>
    <tr>
      <td>group_size</td>
      <td>属性（REQUIRED）</td>
      <td>池化网格大小，0 < group_size < 128</td>
      <td>Int</td>
      <td>-</td>
    </tr>
  </tbody></table>

## 约束说明

- 输入 x 的通道数 C 必须等于 output_dim × group_size × group_size
- group_size 必须 > 0 且 < 128
- x、rois、y 的 dtype 必须一致
- 不支持空 tensor（shape 含0维）
- 需 contiguous tensor
- 坐标量化采用 Ascend 方式（加0.5后floor + x2/y2加1），与 torchvision 的直接 floor/ceil 不同
- bin 面积为0时输出值为0
- ROI宽高最小值为0.1