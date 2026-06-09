# SwigluGroupQuant

## 产品支持情况

| 产品 | 是否支持 |
| :--- | :------: |
| <term>Ascend 950PR/Ascend 950DT</term> | √ |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term> | × |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> | × |
| <term>Atlas 200I/500 A2 推理产品</term> | × |
| <term>Atlas 推理系列产品</term> | × |
| <term>Atlas 训练系列产品</term> | × |

## 功能说明

- 算子功能：融合实现 SwiGLU 激活和分组低比特量化，支持 Block FP8、MX FP8 和 MX FP4 输出。输入 `x` 的最后一维被均分为 `A` 和 `B`，先计算 `silu(A) * B`，再执行量化。

- 计算公式：

  $$
  y_{tmp}=silu(A) \times B
  $$

  当传入 `clamp_limit` 时：

  $$
  A=min(A, clamp\_limit)
  $$

  $$
  B=min(max(B, -clamp\_limit), clamp\_limit)
  $$

  当传入 `weight` 时，量化前执行：

  $$
  y_{tmp}=y_{tmp} \times weight
  $$

## 参数说明

<table style="undefined;table-layout: fixed; width: 980px"><colgroup>
  <col style="width: 120px">
  <col style="width: 100px">
  <col style="width: 420px">
  <col style="width: 240px">
  <col style="width: 100px">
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
      <td>输入张量，shape 为 [..., D]，最后一维 D 按左右两半做 SwiGLU。</td>
      <td>FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>weight</td>
      <td>可选输入</td>
      <td>量化前按 token 乘到 SwiGLU 输出上的权重。</td>
      <td>FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>group_index</td>
      <td>可选输入</td>
      <td>count 模式的 group token 数。</td>
      <td>INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>dst_type</td>
      <td>属性</td>
      <td>目标量化类型：35=FLOAT8_E5M2，36=FLOAT8_E4M3FN，40=FLOAT4_E2M1，41=FLOAT4_E1M2。</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>quant_mode</td>
      <td>属性</td>
      <td>量化模式。0 表示 Block FP8，1 表示 MX。</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>block_size</td>
      <td>属性</td>
      <td>量化块大小。0 表示使用默认值；Block FP8 支持 128，MX 支持 32。</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>round_scale</td>
      <td>属性</td>
      <td>是否将 scale 取整为 2 的幂。MX 模式必须为 true。</td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
    <tr>
      <td>clamp_limit</td>
      <td>属性</td>
      <td>SwiGLU 计算前的 clamp 阈值。默认不启用 clamp。</td>
      <td>FLOAT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>output_origin</td>
      <td>属性</td>
      <td>是否输出量化前的 SwiGLU 结果。MX FP4 模式下该输出仅作占位。</td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>量化输出。FP8 shape 为 [..., D/2]；FP4 每字节打包 2 个 4-bit 值，shape 为 [..., D/4]。</td>
      <td>FLOAT8_E4M3FN、FLOAT8_E5M2、FLOAT4_E2M1、FLOAT4_E1M2</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>scale_out</td>
      <td>输出</td>
      <td>量化 scale。Block FP8 输出 FLOAT32，shape 为 [..., ceil((D/2)/128)]；MX 输出 FLOAT8_E8M0，shape 为 [..., ceil(ceil((D/2)/32)/2), 2]。</td>
      <td>FLOAT32、FLOAT8_E8M0</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y_origin</td>
      <td>输出</td>
      <td>量化前的 SwiGLU 结果，shape 为 [..., D/2]。</td>
      <td>与 x 相同</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## 约束说明

- 输入 `x` 的 rank 必须大于 0，最后一维 `D` 必须大于等于 256 且能被 256 整除。
- `dst_type` 支持 `FLOAT8_E4M3FN`、`FLOAT8_E5M2`、`FLOAT4_E2M1`、`FLOAT4_E1M2`。
- `quant_mode=0` 时仅支持 FP8 输出，`block_size` 支持 0 或 128。
- `quant_mode=1` 时支持 FP8/FP4 输出，`block_size` 支持 0 或 32，`round_scale` 必须为 true。
- `clamp_limit` 不启用时使用默认占位值 -1.0；启用时必须大于等于 0。

## 调用说明

| 调用方式 | 调用样例 | 说明 |
| :------- | :------- | :--- |
| aclnn调用 | [test_aclnn_swiglu_group_quant](./examples/test_aclnn_swiglu_group_quant.cpp) | 通过 [aclnnSwigluGroupQuant](./docs/aclnnSwigluGroupQuant.md) 接口调用 SwigluGroupQuant 算子。 |
| 图模式调用 | - | 通过 [算子IR](./op_graph/swiglu_group_quant_proto.h) 构图方式调用 SwigluGroupQuant 算子。 |
