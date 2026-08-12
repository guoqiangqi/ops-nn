# MaxPoolV3Grad

## 贡献说明

| 贡献者      | 贡献算子 | 贡献时间    | 贡献内容     |
|----------|------|-----------|------------|
| CANN-BOT SIMT | max_pool_v3_grad | 2026/08/11 | 新增max_pool_v3_grad算子 |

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

- 算子功能：`MaxPoolV3` 前向最大池化算子的反向梯度算子。接收前向输入、前向输出和输出梯度，计算输入梯度并将其回传到前向池化窗口中最大值所在的输入位置。

- 计算公式：

对每个前向输出位置 `(n, c, oh, ow)`，找到其对应输入窗口中最大值的位置（第一个匹配位置），将输出梯度 `grad[n, c, oh, ow]` 回填（累加）到该输入位置：

$$
out\_grad[n, c, hi, wi] = \sum_{\substack{(oh, ow) \\ \text{where } orig\_input[n,c,hi,wi] \\ \text{is the max in window}(oh,ow)}} grad[n, c, oh, ow]
$$

其中：
- 窗口范围为 `[oh*stride_h - pad_top : oh*stride_h - pad_top + kH] × [ow*stride_w - pad_left : ow*stride_w - pad_left + kW]`，超出输入范围的部分视为 padding
- 当窗口中有多个元素等于最大值时，选择第一个找到的位置回填梯度（行优先扫描）
- 不同输出窗口命中同一输入位置时，梯度累加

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
      <td>orig_input</td>
      <td>输入</td>
      <td>前向MaxPoolV3的输入张量，4D (N,C,H,W)或(N,H,W,C)。</td>
      <td>FLOAT16、FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>orig_output</td>
      <td>输入</td>
      <td>前向MaxPoolV3的输出张量，shape必须等于grad.shape。</td>
      <td>FLOAT16、FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>grad</td>
      <td>输入</td>
      <td>输出梯度张量，shape必须等于orig_output.shape。</td>
      <td>FLOAT16、FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>out_grad</td>
      <td>输出</td>
      <td>输入梯度张量，shape=orig_input.shape，dtype=orig_input.dtype。</td>
      <td>FLOAT16、FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>ksize</td>
      <td>属性</td>
      <td>池化核大小，长度为4。N/C轴=1，H/W轴∈[1,255]。</td>
      <td>ListInt</td>
      <td>-</td>
    </tr>
    <tr>
      <td>strides</td>
      <td>属性</td>
      <td>步长，长度为4。N/C轴=1，H/W轴∈[1,63]。</td>
      <td>ListInt</td>
      <td>-</td>
    </tr>
    <tr>
      <td>padding_mode</td>
      <td>属性</td>
      <td>填充模式，取值"CALCULATED"、"SAME"或"VALID"。默认"CALCULATED"。</td>
      <td>String</td>
      <td>-</td>
    </tr>
    <tr>
      <td>pads</td>
      <td>属性</td>
      <td>填充大小，长度为4，顺序[top, bottom, left, right]。仅CALCULATED模式有效。默认{0,0,0,0}。</td>
      <td>ListInt</td>
      <td>-</td>
    </tr>
    <tr>
      <td>data_format</td>
      <td>属性</td>
      <td>数据布局格式，取值"NCHW"或"NHWC"。默认"NCHW"。</td>
      <td>String</td>
      <td>-</td>
    </tr>
    <tr>
      <td>global_pooling</td>
      <td>属性</td>
      <td>全局池化。true时ksize设为输入H/W维大小。默认false。</td>
      <td>Bool</td>
      <td>-</td>
    </tr>
    <tr>
      <td>ceil_mode</td>
      <td>属性</td>
      <td>向上取整模式。true时输出维度使用ceil计算。默认false。</td>
      <td>Bool</td>
      <td>-</td>
    </tr>
  </tbody></table>

## 约束说明

- 输入仅支持4维（N, C, H, W）或（N, H, W, C）。
- 三路输入（orig_input, orig_output, grad）和输出（out_grad）的dtype必须完全一致。
- orig_output.shape必须等于grad.shape，且等于由orig_input + ksize/strides/pads/ceil_mode计算的池化输出shape。
- ksize[0]=1, strides[0]=1（batch维度不池化）。NCHW格式下ksize[1]=1, strides[1]=1（通道维度不池化）。
- 支持空tensor（shape含0维时直接返回空输出）。
- 支持非连续tensor（通过AutoContiguous自动转换）。
- 确定性计算（基于比较回填，第一个最大值位置，不使用atomicAdd的非确定性路径）。
- 并列最大值保留第一个找到的位置（行优先扫描顺序）。
- NaN不匹配（IEEE 754：NaN != NaN），梯度不回填到NaN位置。
- Padding区域不参与最大值比较，梯度不回填到padding位置。
- float16累加使用float32中间工作区保证精度。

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
    <td><a href="./examples/test_geir_max_pool_v3_grad.cpp">test_geir_max_pool_v3_grad</a></td>
    <td>参见<a href="../../docs/zh/invocation/quick_op_invocation.md">算子调用</a>完成算子编译和验证。</td>
  </tr>
</tbody>
</table>
