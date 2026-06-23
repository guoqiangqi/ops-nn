# UpsampleLinear1d

## 贡献说明

| 贡献者      | 贡献算子 | 贡献时间       | 贡献内容     |
|----------|------|------------|----------|
| CANN-BOT SIMT | upsample_linear1d | 2026/6/8 | 新增UpsampleLinear1d算子 |

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 950PR/Ascend 950DT</term>                     |     √    |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>    |    ×     |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>    |    ×     |
| <term>Atlas 200I/500 A2 推理产品</term>                      |    ×     |
| <term>Atlas 推理系列产品</term>                               |    ×     |
| <term>Atlas 训练系列产品</term>                               |    ×     |

> 注：本版本仅针对Ascend950/950PR/950DT开发，A2/A3不在当前开发范围。CANN社区版8.5文档显示A2/A3也支持aclnnUpsampleLinear1d，后续版本可扩展。

## 功能说明

- 算子功能：对3D输入张量[N, C, L]在最后一个维度（长度维度L）上进行线性插值长度调整（支持上采样和下采样）。

- 计算公式：

**alignCorners=True时**：

$$
src\_idx = \frac{(L-1)}{(output\_size-1)} \times i
$$

$$
out[N, C, i] = (1-\lambda) \times input[N, C, w_0] + \lambda \times input[N, C, w_1]
$$

**alignCorners=False时**：

$$
src\_idx = scale \times (i+0.5) - 0.5, \quad src\_idx = max(src\_idx, 0)
$$

其中 scale = L / output\_size（当scales≤0）或 scale = 1 / scales（当scales>0）。

$$
out[N, C, i] = (1-\lambda) \times input[N, C, w_0] + \lambda \times input[N, C, w_1]
$$

其中 $\lambda = src\_idx - floor(src\_idx)$，$w_0 = floor(src\_idx)$，$w_1 = min(w_0+1, L-1)$。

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
      <td>3D输入张量，形状[N, C, L]，公式中的input。ND格式等效于NCL格式。</td>
      <td>FLOAT16、FLOAT、BF16</td>
      <td>ND/NCL</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>3D输出张量，形状[N, C, output_size]，公式中的out。ND格式等效于NCL格式。</td>
      <td>FLOAT16、FLOAT、BF16</td>
      <td>ND/NCL</td>
    </tr>
    <tr>
      <td>output_size</td>
      <td>属性（必填）</td>
      <td>目标输出长度，ListInt，size=1，取值>0。</td>
      <td>ListInt</td>
      <td>-</td>
    </tr>
    <tr>
      <td>align_corners</td>
      <td>属性（可选）</td>
      <td>对齐模式：True时边缘像素对齐，False时半像素偏移。默认false。</td>
      <td>Bool</td>
      <td>-</td>
    </tr>
    <tr>
      <td>scale</td>
      <td>属性（可选）</td>
      <td>缩放因子：≤0时使用output_size计算，>0时output_size=floor(L*scale)。默认0.0。注意：REG_OP中scale为Float类型，实际计算中使用double精度（C++ double映射）。</td>
      <td>Float（内部映射为double）</td>
      <td>-</td>
    </tr>
  </tbody></table>

## 约束说明

- 输入必须为3D张量[N, C, L]（ND/NCL格式等效）。
- 不支持空tensor（shape含0维）。
- 输出dtype与输入dtype保持一致。
- float16/bfloat16输入中间计算提升到float32精度。
- output_size与scale二选一：优先使用output_size，当scale>0时从scale计算output_size。
- alignCorners=False时，源索引clamp到≥0，避免负索引越界。
- alignCorners=True且output_size=1时，rwidth=0，仅复制输入首个元素。
- scale属性为Float类型，内部计算使用double精度映射。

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
    <td><a href="./examples/test_aclnn_upsample_linear1d_st.cpp">test_aclnn_upsample_linear1d_st</a></td>
    <td rowspan="2">参见<a href="../../docs/zh/invocation/quick_op_invocation.md">算子调用</a>完成算子编译和验证。</td>
  </tr>
  <tr>
    <td>图模式调用</td>
    <td><a href="./examples/test_geir_upsample_linear1d.cpp">test_geir_upsample_linear1d</a></td>
  </tr>
</tbody>
</table>