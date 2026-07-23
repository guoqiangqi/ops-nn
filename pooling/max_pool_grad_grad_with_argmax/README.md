# MaxPoolGradGradWithArgmax

## 贡献说明

| 贡献者      | 贡献算子 | 贡献时间    | 贡献内容     |
|----------|------|-----------|------------|
| CANN-BOT SIMT | max_pool_grad_grad_with_argmax | 2026/07/13 | 新增max_pool_grad_grad_with_argmax算子 |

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

- 算子功能：最大池化（MaxPool）的二阶梯度反向传播算子。根据 `argmax` 索引从 `grad` 张量中收集（gather）值到 `output` 张量，用于二阶自动微分场景。

- 计算公式（固定局部索引模式，include_batch_in_index=false）：

$$
output[b, h, w, c] = grad[b, argmax[b, h, w, c]]
$$

其中 `argmax[b, h, w, c]` 是当前 batch 内池化最大值的局部展平索引（范围为 [0, H*W*C)），
kernel 通过 `batchId = flatIdx / argmaxBatchStride` 定位 batch，再通过 `grad[batchId * gradBatchStride + argmax[flatIdx]]` 完成 gather。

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
      <td>原始池化输入张量，shape=(N,H,W,C)。</td>
      <td>FLOAT16、FLOAT、BF16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>grad</td>
      <td>输入</td>
      <td>对x的梯度张量，shape和dtype与x完全相同。</td>
      <td>FLOAT16、FLOAT、BF16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>argmax</td>
      <td>输入</td>
      <td>池化最大值索引张量，shape为池化后输出shape，值为非负展平索引。</td>
      <td>INT32、INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>对池化输出的梯度张量，shape与argmax相同，dtype与x相同。</td>
      <td>FLOAT16、FLOAT、BF16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>ksize</td>
      <td>属性</td>
      <td>池化核大小，长度为4的正整数列表。NHWC: ksize[0]=1, ksize[3]=1。</td>
      <td>ListInt</td>
      <td>-</td>
    </tr>
    <tr>
      <td>strides</td>
      <td>属性</td>
      <td>步长，长度为4的正整数列表。NHWC: strides[0]=1, strides[3]=1。</td>
      <td>ListInt</td>
      <td>-</td>
    </tr>
    <tr>
      <td>padding</td>
      <td>属性</td>
      <td>填充模式，取值"SAME"或"VALID"。</td>
      <td>String</td>
      <td>-</td>
    </tr>
  </tbody></table>

## 约束说明

- 输入仅支持4维（N, H, W, C）。
- x.shape == grad.shape，argmax.shape == y.shape。
- ksize[0] == 1, strides[0] == 1（batch维度不池化）。
- NHWC格式下 ksize[3] == 1, strides[3] == 1（通道维度不池化）。
- 支持空tensor（input_size == 0时直接返回空output）。
- 支持非连续tensor（通过AutoContiguous自动转换）。
- 确定性计算（无累加和随机操作，结果确定）。
- x、grad、y的dtype必须一致；argmax的dtype独立选择（int32或int64）。
- 固定局部索引模式（include_batch_in_index=false），argmax索引为batch内局部索引。
