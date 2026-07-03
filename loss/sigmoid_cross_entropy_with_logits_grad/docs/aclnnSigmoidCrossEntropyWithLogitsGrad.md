# aclnnSigmoidCrossEntropyWithLogitsGrad

## 产品支持情况

| 产品 | 是否支持 |
| :----------------------------------------- | :------:|
| <term>Ascend 950PR/Ascend 950DT</term> | √ |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term> | × |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> | √ |
| <term>Atlas 200I/500 A2 推理产品</term> | × |
| <term>Atlas 推理系列产品</term> | × |
| <term>Atlas 训练系列产品</term> | × |

> 本内置算子工程当前适配 Ascend 950PR/Ascend 950DT（arch35 = ascend950 后端）；Atlas A2 训练/推理系列产品（Ascend910B / Ascend910_93）通路同样支持。

## 功能说明

- **接口功能**：完成 `SigmoidCrossEntropyWithLogits`（二分类 / 多标签 sigmoid + BCE 合并损失）的**反向计算**，输出 logits 的梯度。支持可选的 `weight` / `pos_weight` 加权及 `reduction`（`none` / `mean` / `sum`）缩放，覆盖 PyTorch `BCEWithLogitsLoss.backward` 与 TensorFlow `tf.nn.sigmoid_cross_entropy_with_logits` 反向语义。
- **使用场景**：图像多标签分类、目标检测 classification head、NLP 多标签文本分类、推荐系统 CTR 模型、医学影像分割等任意 BCE-with-logits 损失函数的反向梯度计算。
- **计算公式**：

  设 $x$ 为 logits、$z$ 为 target、$\text{dout}$ 为上游梯度、$w$ 为 weight、$p$ 为 pos_weight、$\sigma(\cdot)$ 为 sigmoid、$N=\text{numel}(x)$，则：

  $$
  dx_i = \Bigl[\bigl(1+(p_i-1)z_i\bigr)\sigma(x_i) - p_i z_i\Bigr]\cdot \text{dout}_i \cdot w_i \cdot s
  $$

  其中 $s = 1/N$（`reduction = "mean"`）或 $1$（`"none"` / `"sum"`）。当 `pos_weight = 1` 时退化为基础形 $dx_i = (\sigma(x_i) - z_i) \cdot \text{dout}_i \cdot w_i \cdot s$。

- **与 V 版本对比**：本接口与同族 `aclnnBinaryCrossEntropyWithLogitsBackward`（V2 入口）在数学语义上等价，但**入口独立**，参数命名按本算子注册名同源；推荐 TF 风格调用方使用本接口。

## 函数原型

每个算子分为两段式接口，必须先调用"aclnnSigmoidCrossEntropyWithLogitsGradGetWorkspaceSize"接口获取计算所需 workspace 大小以及包含了算子计算流程的执行器，再调用"aclnnSigmoidCrossEntropyWithLogitsGrad"接口执行计算。

```Cpp
aclnnStatus aclnnSigmoidCrossEntropyWithLogitsGradGetWorkspaceSize(
  const aclTensor  *predict,
  const aclTensor  *target,
  const aclTensor  *dout,
  const aclTensor  *weight,
  const aclTensor  *posWeight,
  const char       *reduction,
  aclTensor        *gradient,
  uint64_t         *workspaceSize,
  aclOpExecutor   **executor)
```

```Cpp
aclnnStatus aclnnSigmoidCrossEntropyWithLogitsGrad(
  void           *workspace,
  uint64_t        workspaceSize,
  aclOpExecutor  *executor,
  aclrtStream     stream)
```

## aclnnSigmoidCrossEntropyWithLogitsGradGetWorkspaceSize

- **参数说明**

  <table style="table-layout: fixed; width: 1500px"><colgroup>
  <col style="width: 180px">
  <col style="width: 120px">
  <col style="width: 300px">
  <col style="width: 350px">
  <col style="width: 250px">
  <col style="width: 100px">
  <col style="width: 100px">
  <col style="width: 100px">
  </colgroup>
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出</th>
      <th>描述</th>
      <th>使用说明</th>
      <th>数据类型</th>
      <th>数据格式</th>
      <th>维度(shape)</th>
      <th>非连续Tensor</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>predict（aclTensor*）</td>
      <td>输入</td>
      <td>表示前向 sigmoid 的 logits 输入 $x$，对应公式中 predict。</td>
      <td><ul><li>支持空 Tensor。</li><li>数据类型与 target / dout / weight / posWeight 必须一致。</li><li>shape 与 target 必须一致。</li></ul></td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
      <td>0-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>target（aclTensor*）</td>
      <td>输入</td>
      <td>表示标签 $z$，对应公式中 target。</td>
      <td><ul><li>支持空 Tensor。</li><li>数据类型与 predict 保持一致。</li><li>shape 与 predict 一致。</li></ul></td>
      <td>数据类型与 predict 保持一致。</td>
      <td>ND</td>
      <td>0-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>dout（aclTensor*）</td>
      <td>输入</td>
      <td>表示上游梯度 grad_loss，对应公式中 dout。</td>
      <td><ul><li>支持空 Tensor。</li><li>数据类型与 predict 保持一致。</li><li>shape 需要与 predict 满足 <a href="../../../docs/context/broadcast关系.md">broadcast 关系</a>。</li></ul></td>
      <td>数据类型与 predict 保持一致。</td>
      <td>ND</td>
      <td>0-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>weight（aclTensor*）</td>
      <td>输入</td>
      <td>表示元素权重 $w$，对应公式中 weight。</td>
      <td><ul><li>支持空 Tensor。</li><li>可传入空指针，传 nullptr 时内部按 predict 的 dtype 和 shape OnesLike 补 1，退化为无 weight 场景。</li><li>数据类型与 predict 保持一致。</li><li>shape 需要与 predict 满足 <a href="../../../docs/context/broadcast关系.md">broadcast 关系</a>。</li></ul></td>
      <td>数据类型与 predict 保持一致。</td>
      <td>ND</td>
      <td>0-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>posWeight（aclTensor*）</td>
      <td>输入</td>
      <td>表示正样本权重 $p$，对应公式中 posWeight。</td>
      <td><ul><li>支持空 Tensor。</li><li>可传入空指针，传 nullptr 时内部按 predict 的 dtype 和 shape OnesLike 补 1，退化为基础形（无 pos_weight）。</li><li>数据类型与 predict 保持一致。</li><li>shape 需要与 predict 满足 <a href="../../../docs/context/broadcast关系.md">broadcast 关系</a>。</li></ul></td>
      <td>数据类型与 predict 保持一致。</td>
      <td>ND</td>
      <td>0-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>reduction（const char*）</td>
      <td>输入</td>
      <td>表示反向缩放模式，对应公式中 reduction，决定 scale $s$ 取值。</td>
      <td><ul><li>取值范围 "none" / "mean" / "sum"，超出返回 ACLNN_ERR_PARAM_INVALID。</li><li>"mean" 时 $s = 1/\max(1, N)$；"none" / "sum" 时 $s = 1$。</li><li>不可为空指针。</li></ul></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>gradient（aclTensor*）</td>
      <td>输出</td>
      <td>表示 logits 的梯度 $dx$，对应公式中 gradient。</td>
      <td><ul><li>不支持空 Tensor 写入。</li><li>数据类型与 predict 保持一致。</li><li>shape 与 predict 一致。</li></ul></td>
      <td>数据类型与 predict 保持一致。</td>
      <td>ND</td>
      <td>0-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>workspaceSize（uint64_t*）</td>
      <td>输出</td>
      <td>返回需要在 Device 侧申请的 workspace 大小。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>executor（aclOpExecutor**）</td>
      <td>输出</td>
      <td>返回 op 执行器，包含了算子计算流程。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
  </tbody></table>

- **返回值**

  aclnnStatus：返回状态码，具体参见[aclnn 返回码](../../../docs/context/aclnn返回码.md)。

  第一段接口完成入参校验，出现以下场景时报错：

  <table style="table-layout: fixed; width: 1000px"><colgroup>
  <col style="width: 300px">
  <col style="width: 150px">
  <col style="width: 550px">
  </colgroup>
  <thead>
    <tr>
      <th>返回值</th>
      <th>错误码</th>
      <th>描述</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>ACLNN_ERR_PARAM_NULLPTR</td>
      <td>161001</td>
      <td>predict、target、dout、reduction 或 gradient 存在空指针（weight、posWeight 允许为空指针）。</td>
    </tr>
    <tr>
      <td rowspan="5">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="5">161002</td>
      <td>predict、target、dout、weight、posWeight 或 gradient 的数据类型不在支持的范围之内（FLOAT、FLOAT16、BFLOAT16）。</td>
    </tr>
    <tr>
      <td>predict、target、dout、weight、posWeight、gradient 之间的数据类型不一致。</td>
    </tr>
    <tr>
      <td>predict / target / gradient 的 shape 不一致，或 shape 维度超过 8。</td>
    </tr>
    <tr>
      <td>dout / weight / posWeight 的 shape 与 predict 不满足 broadcast 规则。</td>
    </tr>
    <tr>
      <td>reduction 取值不在 "none" / "mean" / "sum" 范围内。</td>
    </tr>
  </tbody></table>

## aclnnSigmoidCrossEntropyWithLogitsGrad

- **参数说明**

  <table style="table-layout: fixed; width: 1000px"><colgroup>
  <col style="width: 180px">
  <col style="width: 120px">
  <col style="width: 700px">
  </colgroup>
  <thead>
    <tr><th>参数名</th><th>输入/输出</th><th>描述</th></tr>
  </thead>
  <tbody>
    <tr><td>workspace</td><td>输入</td><td>在 Device 侧申请的 workspace 内存地址。</td></tr>
    <tr><td>workspaceSize</td><td>输入</td><td>在 Device 侧申请的 workspace 大小，由第一段接口 aclnnSigmoidCrossEntropyWithLogitsGradGetWorkspaceSize 获取。</td></tr>
    <tr><td>executor</td><td>输入</td><td>op 执行器，包含了算子计算流程。</td></tr>
    <tr><td>stream</td><td>输入</td><td>指定执行任务的 Stream。</td></tr>
  </tbody></table>

- **返回值**

  aclnnStatus：返回状态码，具体参见[aclnn 返回码](../../../docs/context/aclnn返回码.md)。

## 约束说明

- 确定性说明：aclnnSigmoidCrossEntropyWithLogitsGrad 默认确定性实现（element-wise 算子，无并行归约，结果与计算顺序无关）。
- **数据类型一致性**：predict / target / dout / weight / posWeight / gradient 的数据类型必须完全一致；不一致返回 `ACLNN_ERR_PARAM_INVALID`。
- **中间精度策略**：FP16 / BF16 输入在 kernel 内部强制走 FP16/BF16 → FP32 → FP16/BF16 中间精度路径以防止 `exp/sigmoid` 数值溢出（OpDef 已声明 `PrecisionReduceFlag(true)`）。
- **空 Tensor / 0-D 标量**：均支持；`reduction = "mean"` 且 numel = 0 时 scale = $1/\max(1, N)$，防止除零。
- **数值上下溢**：FP16 sigmoid 在 `|x| > 11.09` 即饱和；FP16 上界 65504。kernel 已通过 FP32 中间精度保证 `|x|` 较大时 `dx` 仍为 finite 值（NaN/Inf 按 IEEE 754 传播）。
- **可选输入**：`weight` / `posWeight` 传 `nullptr` 时由内部 `OnesLike` 补 1，等价于不加权场景。
- <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>：当前唯一已注册后端；其余产品形态暂不支持。

## 调用示例

> 调用示例待 4.1 文档与示例阶段补齐，参考 [编译与运行样例](../../../docs/context/编译与运行样例.md) 完整流程：申请 Device 内存 → `aclnnSigmoidCrossEntropyWithLogitsGradGetWorkspaceSize` → 申请 workspace → `aclnnSigmoidCrossEntropyWithLogitsGrad` → 同步 Stream → 拷回结果。

```Cpp
// 调用示例占位，待 4.1 文档与示例阶段补齐
```
