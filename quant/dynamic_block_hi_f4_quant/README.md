# DynamicBlockHiF4Quant

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>     |    ×     |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> |    ×     |
| <term>Atlas 200I/500 A2 推理产品</term>                      |    ×     |
| <term>Atlas 推理系列产品</term>                             |    ×     |
| <term>Atlas 训练系列产品</term>                              |    ×     |

## 功能说明

- 算子功能：对输入张量 x 进行基于 HiF4（HiFloat4）量化规范的动态量化，采用三层分层缩放架构（Block=64×64 + Sub-block=8×8 + Micro-block=4×4），同时对 -1 轴和 -2 轴方向按 64×64 基本块进行在线量化。

- 计算公式：

  对输入张量 x 沿 -1、-2 轴方向按 64 个元素为一组（Block），计算三层缩放因子 Ea/Eb/Ec，将输入值归一化后量化为 S1P2 格式的 HiFloat4 元素。

  最终数值通过三层缩放因子组合计算：

  `final_value = element_value × Ec × Eb × Ea`

  其中：
  - Ea：Block Scale，E6M2 格式（8-bit），64×64 元素共享。
  - Eb：Sub-block Scale，E1M0 格式（1-bit），8×8 元素共享。
  - Ec：Micro-block Scale，E1M0 格式（1-bit），4×4 元素共享。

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
    <td>待量化数据。</td>
    <td>FLOAT16、BFLOAT16</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>roundMode</td>
    <td>可选属性</td>
    <td>数据转换时的取整模式，支持 rint、trunc，默认 rint。</td>
    <td>STRING</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>scaleAlg</td>
    <td>可选属性</td>
    <td>Eb/Ec 缩放因子比较阈值选择，支持 0、1，默认 0。0=mte_first（有偏，建议PTQ推理场景使用）；1=unbiased（无偏，建议训练场景使用）。</td>
    <td>INT</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>y</td>
    <td>输出</td>
    <td>输入 x 量化后的对应结果，HiFloat4（S1P2）格式。</td>
    <td>HIFLOAT4</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>scale1</td>
    <td>输出</td>
    <td>三层缩放因子拼接输出（-1轴方向）。</td>
    <td>HIFLOAT4_SCALE</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>scale2</td>
    <td>输出</td>
    <td>三层缩放因子拼接输出（-2轴方向）。</td>
    <td>HIFLOAT4_SCALE</td>
    <td>ND</td>
  </tr>
</tbody></table>

## 形状推导

- y.shape 与 x.shape 相同（S1P2 打包格式，元素个数一致）。

- rank(scale1) = rank(x) + 1，先复制 x 完整 shape，将 -1 轴那一维替换为 `ceil(dim / 64)`，末尾追加维 1。

- rank(scale2) = rank(x) + 1，先复制 x 完整 shape，将 -2 轴那一维替换为 `ceil(dim / 64)`，末尾追加维 1。

- 以 x.shape = [128, 128] 为例：
  - y.shape = [128, 128]
  - scale1.shape = [128, ceil(128/64), 1] = [128, 2, 1]
  - scale2.shape = [ceil(128/64), 128, 1] = [2, 128, 1]

- 以 x.shape = [32, 128, 128] 为例：
  - y.shape = [32, 128, 128]
  - scale1.shape = [32, 128, 2, 1]
  - scale2.shape = [32, 2, 128, 1]

## 约束说明

- 输入 x 的维度范围为 [2, 7]。
- 输入 x 的 -1 轴和 -2 轴大小必须为 64 的倍数。
- round_mode 仅支持 "rint" 和 "trunc"，默认 "rint"。
- scale_alg 仅支持 0 和 1，默认 0。
- 输出 y 为 HIFLOAT4 格式（S1P2），每 2 个 4-bit 元素打包为 1 个 uint8。
- 输出 scale1、scale2 为 HIFLOAT4_SCALE 格式，存储打包的三层缩放因子（每 Block 4 字节：Ea + Eb + Ec 打包）。

## 调用说明

| 调用方式 | 调用样例 | 说明 |
| :------- | :------- | :--- |
| aclnn调用 | [test_aclnn_dynamic_block_hi_f4_quant](./examples/arch35/test_aclnn_dynamic_block_hi_f4_quant.cpp) | 通过 [aclnnDynamicBlockHiF4Quant](./docs/aclnnDynamicBlockHiF4Quant.md) 接口方式调用 DynamicBlockHiF4Quant 算子。 |
