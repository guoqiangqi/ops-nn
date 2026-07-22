# aclnnInplaceApplyFtrl

## 产品支持情况

> InplaceApplyFtrl 仅适配 ascend950（arch35 / DAV_3510）。下表按算子实际适配平台标注：仅 Ascend 950PR/950DT 支持。

| 产品 | 是否支持 |
| :----------------------------------------- | :------:|
| <term>Ascend 950PR/Ascend 950DT</term> | √ |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term> | × |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> | × |
| <term>Atlas 200I/500 A2 推理产品</term> | × |
| <term>Atlas 推理系列产品</term> | × |
| <term>Atlas 训练系列产品</term> | × |

## 功能说明

- **接口功能**：InplaceApplyFtrl 是 FTRL-Proximal（Follow The Regularized Leader - Proximal）在线学习优化算法的参数更新算子，用于推荐系统 / CTR 预估模型训练阶段 inplace 更新变量 var 与两个状态变量 accum、linear。支持 L1 正则化（产生稀疏解）、L2 正则化、自适应学习率（lr_power 控制），并新增数值稳定性变体 `multiplyLinearByLr`（对标 TensorFlow）。三显式 inplace 输出（varOut / accumOut / linearOut），输入输出同名，是否复用 buffer 由图编译器决定，算子侧不感知。

- **计算公式**（全程 FP32 计算；`multiplyLinearByLr` 选择两条数学等价路径之一）：

  记 `power = accum^{-lr\_power}`，`new\_power = accum\_new^{-lr\_power}`，`Δpower = new\_power - power`。

  标准路径（multiplyLinearByLr = false）：

  $$
  accum\_new = accum + grad^2
  $$

  $$
  linear\_new = linear + grad - \Delta power \cdot var / lr
  $$

  $$
  var\_new = \begin{cases} \dfrac{l1 \cdot sign(linear\_new) - linear\_new}{new\_power / lr + 2 \cdot l2} & |linear\_new| > l1 \\ 0 & \text{otherwise} \end{cases}
  $$

  MLBL 路径（multiplyLinearByLr = true，分子分母同乘 lr，数学等价，避免除以极小 lr）：

  $$
  linear\_new = linear + grad \cdot lr - \Delta power \cdot var
  $$

  $$
  var\_new = \begin{cases} \dfrac{l1 \cdot lr \cdot sign(linear\_new) - linear\_new}{new\_power + 2 \cdot l2 \cdot lr} & |linear\_new| > l1 \cdot lr \\ 0 & \text{otherwise} \end{cases}
  $$

  其中：`accum`、`linear` 原地更新为 `accum_new`、`linear_new`；`lr_power` 通常为 -0.5；L1 正则将 `|linear_new| ≤ l1`（MLBL 为 `≤ l1·lr`）的权重直接置零，产生稀疏解。

- **V 版本差异**：
  - **ApplyFtrl（库上 V1）**：单输出（var），accum / linear 通过 algorithmic inplace 写回输入 GM 地址；无 MLBL；无 aclnn 接口。
  - **InplaceApplyFtrl（本算子，V1 remake）**：三显式 inplace 输出（var / accum / linear），均 alias 对应 INPUT；新增 `multiplyLinearByLr` 数值稳定性变体；新增 aclnn 单算子接口。

## 函数原型

每个算子分为两段式接口，必须先调用"aclnnInplaceApplyFtrlGetWorkspaceSize"接口获取计算所需 workspace 大小以及包含了算子计算流程的执行器，再调用"aclnnInplaceApplyFtrl"接口执行计算。

```Cpp
aclnnStatus aclnnInplaceApplyFtrlGetWorkspaceSize(
  const aclTensor  *var,
  const aclTensor  *accum,
  const aclTensor  *linear,
  const aclTensor  *grad,
  const aclTensor  *lr,
  const aclTensor  *l1,
  const aclTensor  *l2,
  const aclTensor  *lrPower,
  bool              multiplyLinearByLr,
  aclTensor        *varOut,
  aclTensor        *accumOut,
  aclTensor        *linearOut,
  uint64_t         *workspaceSize,
  aclOpExecutor    **executor)
```

```Cpp
aclnnStatus aclnnInplaceApplyFtrl(
  void           *workspace,
  uint64_t        workspaceSize,
  aclOpExecutor  *executor,
  aclrtStream     stream)
```

## aclnnInplaceApplyFtrlGetWorkspaceSize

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
      <td>var（aclTensor*）</td>
      <td>输入</td>
      <td>待更新变量，对应公式中 var。</td>
      <td><ul><li>shape 需与 accum、linear、grad 一致。</li></ul></td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
      <td>1-8</td>
      <td>×</td>
    </tr>
    <tr>
      <td>accum（aclTensor*）</td>
      <td>输入</td>
      <td>梯度平方累积，对应公式中 accum。</td>
      <td><ul><li>shape 需与 var 一致。</li></ul></td>
      <td>数据类型与 var 保持一致。</td>
      <td>ND</td>
      <td>1-8</td>
      <td>×</td>
    </tr>
    <tr>
      <td>linear（aclTensor*）</td>
      <td>输入</td>
      <td>线性项，对应公式中 linear。</td>
      <td><ul><li>shape 需与 var 一致。</li></ul></td>
      <td>数据类型与 var 保持一致。</td>
      <td>ND</td>
      <td>1-8</td>
      <td>×</td>
    </tr>
    <tr>
      <td>grad（aclTensor*）</td>
      <td>输入</td>
      <td>当前 batch 梯度，对应公式中 grad。</td>
      <td><ul><li>shape 需与 var 一致。</li></ul></td>
      <td>数据类型与 var 保持一致。</td>
      <td>ND</td>
      <td>1-8</td>
      <td>×</td>
    </tr>
    <tr>
      <td>lr（aclTensor*）</td>
      <td>输入</td>
      <td>学习率，对应公式中 lr。</td>
      <td><ul><li>1-element Tensor（shape {1}）。</li></ul></td>
      <td>数据类型与 var 保持一致。</td>
      <td>ND</td>
      <td>1</td>
      <td>×</td>
    </tr>
    <tr>
      <td>l1（aclTensor*）</td>
      <td>输入</td>
      <td>L1 正则化系数，对应公式中 l1。</td>
      <td><ul><li>1-element Tensor（shape {1}）。</li></ul></td>
      <td>数据类型与 var 保持一致。</td>
      <td>ND</td>
      <td>1</td>
      <td>×</td>
    </tr>
    <tr>
      <td>l2（aclTensor*）</td>
      <td>输入</td>
      <td>L2 正则化系数，对应公式中 l2。</td>
      <td><ul><li>1-element Tensor（shape {1}）。</li></ul></td>
      <td>数据类型与 var 保持一致。</td>
      <td>ND</td>
      <td>1</td>
      <td>×</td>
    </tr>
    <tr>
      <td>lrPower（aclTensor*）</td>
      <td>输入</td>
      <td>lr 幂次，对应公式中 lr_power，通常为 -0.5。</td>
      <td><ul><li>1-element Tensor（shape {1}）。</li></ul></td>
      <td>数据类型与 var 保持一致。</td>
      <td>ND</td>
      <td>1</td>
      <td>×</td>
    </tr>
    <tr>
      <td>multiplyLinearByLr（bool）</td>
      <td>输入</td>
      <td>数值稳定性变体开关。true 时走 MLBL 路径（分子分母同乘 lr，避免除以极小 lr），默认 false。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>varOut（aclTensor*）</td>
      <td>输出</td>
      <td>更新后的变量，对应公式中 var_new，与输入 var 同名 inplace。</td>
      <td><ul><li>shape 与 dtype 需与 var 一致。</li></ul></td>
      <td>数据类型与 var 保持一致。</td>
      <td>ND</td>
      <td>1-8</td>
      <td>×</td>
    </tr>
    <tr>
      <td>accumOut（aclTensor*）</td>
      <td>输出</td>
      <td>更新后的累积，对应公式中 accum_new，与输入 accum 同名 inplace。</td>
      <td><ul><li>shape 与 dtype 需与 var 一致。</li></ul></td>
      <td>数据类型与 var 保持一致。</td>
      <td>ND</td>
      <td>1-8</td>
      <td>×</td>
    </tr>
    <tr>
      <td>linearOut（aclTensor*）</td>
      <td>输出</td>
      <td>更新后的线性项，对应公式中 linear_new，与输入 linear 同名 inplace。</td>
      <td><ul><li>shape 与 dtype 需与 var 一致。</li></ul></td>
      <td>数据类型与 var 保持一致。</td>
      <td>ND</td>
      <td>1-8</td>
      <td>×</td>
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

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/context/aclnn返回码.md)。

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
      <td>var、accum、linear、grad、lr、l1、l2、lrPower、varOut、accumOut、linearOut 存在空指针。</td>
    </tr>
    <tr>
      <td rowspan="3">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="3">161002</td>
      <td>输入数据类型不在支持的范围之内（仅 FLOAT、FLOAT16、BFLOAT16），或各 Tensor 数据类型不一致。</td>
    </tr>
    <tr>
      <td>var、accum、linear、grad 的 shape 不一致，或 rank 不在 [1,8] 范围。</td>
    </tr>
    <tr>
      <td>lr、l1、l2、lrPower 不是 1-element Tensor。</td>
    </tr>
  </tbody></table>

## aclnnInplaceApplyFtrl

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
    <tr><td>workspaceSize</td><td>输入</td><td>在 Device 侧申请的 workspace 大小，由第一段接口 aclnnInplaceApplyFtrlGetWorkspaceSize 获取。</td></tr>
    <tr><td>executor</td><td>输入</td><td>op 执行器，包含了算子计算流程。</td></tr>
    <tr><td>stream</td><td>输入</td><td>指定执行任务的 Stream。</td></tr>
  </tbody></table>

- **返回值**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/context/aclnn返回码.md)。

## 约束说明

- 确定性说明：aclnnInplaceApplyFtrl 默认确定性实现（逐元素计算，无跨元素累加，核间核内可确定性复现）。
- **数据类型约束**：仅支持 FLOAT / FLOAT16 / BFLOAT16；var / accum / linear / grad / lr / l1 / l2 / lrPower 及三输出 dtype 必须一致（同一 T）。FP16 / BF16 走 Cast up 到 FP32 计算策略（幂运算精度敏感，中间全程 FP32）。
- **shape 约束**：var / accum / linear / grad 四者 shape 必须完全一致，rank ∈ [1,8]，ND 格式；lr / l1 / l2 / lrPower 必须为 1-element Tensor。
- **inplace 语义**：varOut / accumOut / linearOut 与对应输入同名，是否复用 buffer 由图编译器决定，算子侧不感知。
- **属性约束**：`multiplyLinearByLr` 为编译期分支（tiling key），true 时走 MLBL 路径。两路径在 `lr > 0` 时数学等价。
- **数值边界**：当 accum=0 且 lr_power<0 时，幂运算 accum^(-lr_power) 溢出产生 inf，按 INF/NAN 标准处理（不做显式屏蔽）；MLBL 路径用于 lr 极小时避免除法数值失稳。
- **不支持稀疏梯度**（首版仅 dense）；`use_locking` 语义仅支持 false。

## 调用示例

> ⚠️ **调用示例待开发阶段补充**。aclnn 两段式接口代码完成后，此处补充 C++ 调用示例（对标 aclnnAdd 调用流程：申请 workspace → 执行计算 → 同步 → 释放）。

示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](../../../docs/context/编译与运行样例.md)。

```Cpp
// 调用示例占位，待 aclnn 接口开发阶段补充。
// 按 aclnnInplaceApplyFtrlGetWorkspaceSize / aclnnInplaceApplyFtrl 两段式流程填写：
//   1. 构造 var/accum/linear/grad + lr/l1/l2/lrPower aclTensor 与 varOut/accumOut/linearOut；
//   2. 调用 aclnnInplaceApplyFtrlGetWorkspaceSize 获取 workspaceSize 与 executor；
//   3. 申请 workspace；
//   4. 调用 aclnnInplaceApplyFtrl 执行；
//   5. aclrtSynchronizeStream 同步，校验输出，释放资源。
```
