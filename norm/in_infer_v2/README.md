# INInferV2

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 950PR/Ascend 950DT</term>   |     √    |
|  <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>   |     √    |
|  <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>     |     √    |
|  <term>Atlas 200I/500 A2 推理产品</term>    |     √    |
|  <term>Atlas 推理系列产品</term>    |     √    |
|  <term>Atlas 训练系列产品</term>    |     √    |

> 上表表示INInferV2在各产品形态上的可得性。本仓Ascend C实现只注册到
> <term>Ascend 950PR/Ascend 950DT</term>（`in_infer_v2_def.cpp` 仅有 `AddConfig("ascend950")`）；
> 其他产品使用 CANN 内置实现，接口面以对应 CANN 版本为准，不由本目录的 arch35 代码承载。

### 产品契约差异

- Ascend 950（本仓实现）：图上声明为 ND，x 支持 FLOAT16/FLOAT32，其余输入为 FLOAT32；
  Host 为兼容 GE 归一化标签也接受内存布局相同的 NCHW origin format。
- Atlas A2/A3（CANN 内置实现）：`ascend910b`/`ascend910_93` 的 op-info 契约为
  NC1HWC0；x 支持 FLOAT16/FLOAT32，gamma/beta/mean/variance 为 FLOAT32；
  x 为5维 `[N,C1,H,W,C0]`，统计量与仿射参数为 `[N,C1,1,1,C0]`；
  gamma/beta 可选，mean/variance 必选，epsilon 可选且缺省为 1e-5。

## 功能说明

- 算子功能：实例归一化推理（Instance Normalization Inference）。给定每个（N，C）的统计量mean/variance，对输入x做归一化，并可选地做gamma/beta仿射变换；同时将mean/variance透传到batch_mean/batch_variance输出。本算子不在算子内计算统计量，而是直接使用外部给定的mean/variance，常用于图融合场景。

- 计算公式：

  gamma/beta提供时：

  $$
  y = (x - mean) * {\gamma\over\sqrt {variance + ε}} + \beta
  $$

  gamma/beta不提供时：

  $$
  y = {{x - mean}\over\sqrt {variance + ε}}
  $$

  透传输出：

  $$
  batch\_mean = mean
  $$

  $$
  batch\_variance = variance
  $$

## 参数说明

下表及后续约束针对本仓 Ascend 950 实现。

<table style="undefined;table-layout: fixed; width: 1005px"><colgroup>
  <col style="width: 170px">
  <col style="width: 170px">
  <col style="width: 352px">
  <col style="width: 213px">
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
      <td><ul><li>表示归一化计算的输入张量，对应公式中的<code>x</code>。</li><li>shape为[N, C, R...]，rank支持2～8，dim0为N、dim1为C、后导维展平为归一化轴R。</li><li>fp16输入在算子内升fp32计算、单次舍入写回。</li></ul></td>
      <td>FLOAT32、FLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>gamma</td>
      <td>可选输入</td>
      <td><ul><li>表示仿射缩放参数，对应公式中的<code>γ</code>。</li><li>元素数必须等于N*C。</li><li>必须与beta同时提供或同时不提供。</li></ul></td>
      <td>FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>beta</td>
      <td>可选输入</td>
      <td><ul><li>表示仿射偏移参数，对应公式中的<code>β</code>。</li><li>元素数必须等于N*C。</li><li>必须与gamma同时提供或同时不提供。</li></ul></td>
      <td>FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>mean</td>
      <td>可选输入</td>
      <td><ul><li>表示每个(N, C)的均值，对应公式中的<code>mean</code>。</li><li>元素数必须等于N*C。</li><li>本仓 Ascend 950 的proto/def层声明为可选，实际必须提供，缺失时由tiling/infershape拦截报错。</li></ul></td>
      <td>FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>variance</td>
      <td>可选输入</td>
      <td><ul><li>表示每个(N, C)的方差，对应公式中的<code>variance</code>。</li><li>元素数必须等于N*C。</li><li>本仓 Ascend 950 的proto/def层声明为可选，实际必须提供，缺失时由tiling/infershape拦截报错。</li></ul></td>
      <td>FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>epsilon</td>
      <td>可选属性</td>
      <td><ul><li>表示添加到variance上的小量，以确保数值稳定，对应公式中的<code>ε</code>。</li><li>默认值为1e-5。</li></ul></td>
      <td>FLOAT32</td>
      <td>-</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td><ul><li>表示归一化结果，对应公式中的<code>y</code>。</li><li>shape与数据类型均与<code>x</code>一致。</li></ul></td>
      <td>FLOAT32、FLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>batch_mean</td>
      <td>可选输出</td>
      <td><ul><li>表示mean的透传拷贝，对应公式中的<code>batch_mean</code>。</li><li>shape与<code>mean</code>一致。</li></ul></td>
      <td>FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>batch_variance</td>
      <td>可选输出</td>
      <td><ul><li>表示variance的透传拷贝，对应公式中的<code>batch_variance</code>。</li><li>shape与<code>variance</code>一致。</li></ul></td>
      <td>FLOAT32</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## 约束说明

- x的rank为2～8，dim0=N、dim1=C，后导维为归一化轴R；所有维度必须非负。
- N*C、后导维乘积以及x总元素数必须可用int64_t表示；超出时Host显式拒绝，不进入Kernel。
- 图上仅声明 ND；若 GE 将同一连续布局以 NCHW origin format 下发，Host 也会接受。
- gamma/beta/mean/variance的元素数必须等于N*C；gamma与beta必须同时提供或同时不提供。
- mean/variance在proto/def层为可选声明，但实际必须提供。
- 支持空 Tensor；任一维为 0 时 y 按 x 形状空出，batch_mean/batch_variance 仍按输入 mean/variance 透传。

## 调用说明

> 本算子不提供 aclnn 单算子接口；本目录 `CMakeLists.txt` 使用
> `ACLNNTYPE aclnn_exclude`，仅支持 GE 图模式下发。

| 调用方式   | 样例代码           | 说明                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| 图模式调用 | [test_geir_in_infer_v2](./examples/arch35/test_geir_in_infer_v2.cpp) | 通过[算子IR](op_graph/in_infer_v2_proto.h)构图方式调用INInferV2算子（含gamma/beta全输入与缺席两种图）。 |
