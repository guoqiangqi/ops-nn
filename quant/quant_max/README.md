# QuantMax

## 产品支持情况

| 产品 | 是否支持 |
| ---- | :----:|
|Ascend 950PR/Ascend 950DT|√|
|Atlas A3 训练系列产品/Atlas A3 推理系列产品|×|
|Atlas A2 训练系列产品/Atlas A2 推理系列产品|×|
|Atlas 200I/500 A2 推理产品|×|
|Atlas 推理系列产品|×|
|Atlas 训练系列产品|×|

> 说明：QuantMax 算子依赖 FP8 数据类型（FLOAT8_E5M2、FLOAT8_E4M3、HIFLOAT8），为 Ascend950（arch35）独有特性，因此仅支持 Atlas A5 系列产品。

## 功能说明

- 算子功能：对输入张量进行 FP8 量化，同时计算输入张量绝对值的最大值（per-tensor amax）。将量化（Elementwise Cast）与绝对值最大值计算（Reduction Max）融合为一个算子，减少 Global Memory 访问，提升推理性能。

- 计算公式：

$$y = \text{Cast}(x \times scale, \text{dst\_type}, \text{round\_mode})$$

$$amax = \max(|x|)$$

其中，$x$ 表示输入张量，$scale$ 表示量化缩放因子，$\text{dst\_type}$ 指定输出的 FP8 量化类型，$\text{round\_mode}$ 指定浮点到 FP8 的舍入模式，$amax$ 为输入张量所有元素绝对值的最大值。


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
      <td>待量化的输入张量，对应公式中的x。支持1-8维任意shape。</td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>scale</td>
      <td>输入</td>
      <td>量化缩放因子，对应公式中的scale。shape固定为[1]。</td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>量化后的输出张量，对应公式中的y。shape与x相同，数据类型由dst_type决定。</td>
      <td>HIFLOAT8、FLOAT8_E5M2、FLOAT8_E4M3</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>amax</td>
      <td>输出</td>
      <td>x绝对值的最大值（per-tensor标量），对应公式中的amax。shape固定为[1]，数据类型与x一致。</td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>dst_type</td>
      <td>属性</td>
      <td>指定输出量化数据类型。0=HIFLOAT8，1=FLOAT8_E5M2，2=FLOAT8_E4M3。</td>
      <td>int</td>
      <td>-</td>
    </tr>
    <tr>
      <td>round_mode</td>
      <td>属性</td>
      <td>FP32转FP8的舍入模式字符串。取值需为Cast API支持的有效舍入模式。</td>
      <td>string</td>
      <td>-</td>
    </tr>
  </tbody></table>

## 约束说明

- 仅支持 Ascend 950PR/Ascend 950DT（Atlas A5 系列），FP8 数据类型为 arch35 独有特性。
- x 的数据类型必须为 FLOAT、FLOAT16、BFLOAT16 之一。
- scale 的数据类型固定为 FLOAT，shape 固定为 [1]，仅支持 per-tensor 量化。
- y 的数据类型由 dst_type 属性决定，shape 与 x 完全一致。
- amax 的数据类型与 x 一致，shape 固定为 [1]。
- dst_type 取值范围为 {0, 1, 2}，超出范围返回参数错误。
- roundMode 必须为 Cast API 支持的有效舍入模式字符串，不支持空指针。
- 不支持空 Tensor 和 0 元素 Tensor。
- x 乘以 scale 的中间结果以 FP32 精度计算，若 x 为 FLOAT16 或 BFLOAT16，需先提升至 FP32 再乘以 scale 后 Cast 到目标 FP8 类型。
- 默认确定性实现，Max 归约满足交换律和结合律，并行归约结果天然确定性。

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
    <td><a href="./examples/test_aclnn_quant_max.cpp">test_aclnn_quant_max</a></td>
    <td rowspan="2">参见<a href="../../docs/zh/invocation/quick_op_invocation.md">算子调用</a>完成算子编译和验证。</td>
  </tr>
  <tr>
    <td>GE图模式调用</td>
    <td><a href="./examples/test_geir_quant_max.cpp">test_geir_quant_max</a></td>
  </tr>
</tbody>
</table>
