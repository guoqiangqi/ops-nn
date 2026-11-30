# anti_mx_quant

## 产品支持情况

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT系列产品</term>：支持
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3系列产品</term>：不支持
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2系列产品</term>：不支持
<!-- end id3 -->
<!-- npu="310b" id4 -->
- <term>Atlas 200I/500 A2推理产品</term>：不支持
<!-- end id4 -->
<!-- npu="310p" id5 -->
- <term>Atlas推理系列产品</term>：不支持
<!-- end id5 -->
<!-- npu="910" id6 -->
- <term>Atlas训练系列产品</term>：不支持
<!-- end id6 -->

## 功能说明

- 接口功能：将 `npu_dynamic_mx_quant` 量化得到的 FLOAT4/FLOAT8 Tensor 按尾轴反量化为 FLOAT16/BFLOAT16/FLOAT32，是 `npu_dynamic_mx_quant` 的逆过程，底层封装 `aclnnAntiMxQuantV2`。
- 兼容说明：沿用 `torch_npu.npu_anti_mx_quant` 的 `axis`、`dst_type`、`src_type` 语义，仅新增 `block_size`；省略 `block_size` 时保持原 V1 行为。

- 计算公式：

  $$
  X_{dq} = X_q \times scale
  $$

  - `mxscale` 为 FLOAT8_E8M0（OCP MX）时，`scale = 2^(byte - 127)`；
  - `mxscale` 为 FLOAT8_E4M3FN（NVFP4）时，`scale` 为 E4M3FN 编码值，仅支持 FLOAT4_E2M1 输入。

## 函数原型

```python
cann_ops_nn.anti_mx_quant(
    x,
    mxscale,
    *,
    axis=-1,
    dst_type=15,
    src_type=292,
    block_size=None,
) -> Tensor
```

## 参数说明

<table style="undefined;table-layout: fixed; width:1625px"><colgroup>
<col style="width: 147px">
<col style="width: 132px">
<col style="width: 132px">
<col style="width: 480px">
<col style="width: 330px">
<col style="width: 280px">
</colgroup>
<thead>
<tr>
    <th>参数名</th>
    <th>参数类型</th>
    <th>可选/必选</th>
    <th>描述</th>
    <th>数据类型</th>
    <th>维度(shape)</th>
</tr>
</thead>
<tbody>
    <tr>
        <td>x</td>
        <td>Tensor</td>
        <td>必选</td>
        <td>待反量化数据。FLOAT4 以 uint8 打包（每字节 2 个元素，最后一维为逻辑元素数的一半），由 src_type 指定具体格式；FLOAT8 直接使用对应 torch dtype。</td>
        <td>float8_e4m3fn、float8_e5m2、uint8（打包 FLOAT4）</td>
        <td>1-7维，尾轴为反量化轴</td>
    </tr>
    <tr>
        <td>mxscale</td>
        <td>Tensor</td>
        <td>必选</td>
        <td>块尺度。由 npu_dynamic_mx_quant 输出；uint8 原始字节按 block_size 区分：block_size=16 视为 FLOAT8_E4M3FN，其余视为 FLOAT8_E8M0。</td>
        <td>float8_e8m0fnu、float8_e4m3fn、uint8</td>
        <td>rank(x)+1；尾两维为 [ceil(ceil(x.shape[-1]/block_size)/2), 2]（x.shape[-1] 为逻辑元素数）</td>
    </tr>
    <tr>
        <td>axis</td>
        <td>int</td>
        <td>可选</td>
        <td>反量化轴，仅支持 -1 或 rank(x)-1。默认 -1。</td>
        <td>-</td>
        <td>-</td>
    </tr>
    <tr>
        <td>dst_type</td>
        <td>int</td>
        <td>可选</td>
        <td>输出 y 的数据类型：5=FLOAT16，6=FLOAT32，15=BFLOAT16。默认 15。</td>
        <td>-</td>
        <td>-</td>
    </tr>
    <tr>
        <td>src_type</td>
        <td>int</td>
        <td>可选</td>
        <td>输入 x 的数据类型：291=FLOAT8_E5M2，292=FLOAT8_E4M3FN，296=FLOAT4_E2M1，297=FLOAT4_E1M2。默认 292。FLOAT4 要求 x 为 uint8 打包且连续。</td>
        <td>-</td>
        <td>-</td>
    </tr>
    <tr>
        <td>block_size</td>
        <td>int</td>
        <td>可选</td>
        <td>反量化块大小。默认 None：走 aclnnAntiMxQuant（V1）自动推断（FLOAT8_E8M0→32，FLOAT8_E4M3FN→16）；显式传 32/64/16 时走 aclnnAntiMxQuantV2。FP8 + FLOAT8_E8M0 支持 32/64；FLOAT4 + FLOAT8_E8M0 固定 32；NVFP4 固定 16。</td>
        <td>-</td>
        <td>-</td>
    </tr>
</tbody>
</table>

## 返回值说明

<table style="undefined;table-layout: fixed; width:1625px"><colgroup>
<col style="width: 147px">
<col style="width: 132px">
<col style="width: 132px">
<col style="width: 480px">
<col style="width: 330px">
<col style="width: 280px">
</colgroup>
<thead>
<tr>
    <th>输出名</th>
    <th>输出类型</th>
    <th>可选/必选</th>
    <th>描述</th>
    <th>数据类型</th>
    <th>维度(shape)</th>
</tr>
</thead>
<tbody>
    <tr>
        <td>y</td>
        <td>Tensor</td>
        <td>必选</td>
        <td>反量化结果。FLOAT4 输入按逻辑元素数展开。</td>
        <td>float16、float32、bfloat16</td>
        <td>与 x 的逻辑 shape 一致</td>
    </tr>
</tbody>
</table>

## 约束说明

- x 与 mxscale 必须为 NPU Tensor，且位于同一 device。
- x 的 rank 为 1-7，mxscale 的 rank 为 rank(x)+1。
- FLOAT8 输入的 dtype 必须与 src_type 一致；FLOAT4 输入必须为 uint8 且连续。
- FLOAT8_E4M3FN scale 仅支持 FLOAT4_E2M1 x 且 block_size=16。
- FLOAT4 + FLOAT8_E8M0 仅支持 block_size=32。
- FLOAT8 + FLOAT8_E8M0 支持 block_size=32 或 64。
- `block_size` 省略时保持 V1 自动推断行为；NVFP4（E4M3FN scale）需显式传 16。
- 显式 `block_size` 时优先调用 V2；V2 不可用时，block32/block16 可按 scale dtype 回退 V1，block64 必须 V2。
- 空 Tensor 支持。
- 该接口支持单算子模式调用。

## 确定性计算

默认支持确定性计算。

## 调用示例

```python
import torch
import torch_npu
import cann_ops_nn

x = torch.randn(4, 128, dtype=torch.bfloat16).npu()

# FP8 E4M3 + E8M0
x_q, mxscale = torch_npu.npu_dynamic_mx_quant(
    x, axis=-1, dst_type=292, block_size=32
)
y = cann_ops_nn.anti_mx_quant(
    x_q, mxscale, axis=-1, dst_type=15, src_type=292
)

# NVFP4
x_q, mxscale = torch_npu.npu_dynamic_mx_quant(
    x, axis=-1, dst_type=296, block_size=16, scale_alg=3
)
y = cann_ops_nn.anti_mx_quant(
    x_q, mxscale, axis=-1, dst_type=15, src_type=296, block_size=16
)
```
