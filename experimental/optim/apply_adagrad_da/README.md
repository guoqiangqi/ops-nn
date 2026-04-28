# ApplyAdagradDA

> TensorFlow `ApplyAdagradDA`（Adagrad Dual Averaging 优化器，Duchi et al. 2011）算子在 Ascend 950 上的自定义实现，支持稀疏线性模型的在线学习场景（推荐系统 / 广告 CTR 预估 / 在线学习）。

## 产品支持情况

| 产品 | 是否支持 |
| :----------------------------------------- | :------:|
| <term>Ascend 950PR/Ascend 950DT</term> | √ |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term> | × |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> | × |
| <term>Atlas 200I/500 A2 推理产品</term> | × |
| <term>Atlas 推理系列产品</term> | × |
| <term>Atlas 训练系列产品</term> | × |

> 本次交付仅适配 <term>Ascend 950PR/Ascend 950DT</term>（DAV_3510 / `__NPU_ARCH__ == 3510`）。其他产品后续按规划扩展。

## 功能说明

- **算子功能**：实现 TensorFlow `ApplyAdagradDA`（Adagrad Dual Averaging）优化器的单步更新，对参数张量 `var`、梯度累加器 `gradient_accumulator` (g)、梯度平方累加器 `gradient_squared_accumulator` (gg) 进行 **inplace** 更新，用于大规模稀疏线性模型的训练场景。

- **计算公式**（对每个元素 $i$，中间量全部在 fp32 域计算）：

  **步骤 1：梯度累加**

  $$
  g_t = g_{t-1} + \nabla_t
  $$

  $$
  gg_t = gg_{t-1} + \nabla_t^2
  $$

  **步骤 2：参数更新（按 L1 是否大于 0 分两个分支）**

  - 当 $\lambda_1 > 0$（含 L1 软阈值）：

    $$
    var = \frac{\eta \cdot \mathrm{sign}(g_t) \cdot \max(|g_t| - \lambda_1 T, 0)}{\lambda_2 T \eta + \sqrt{gg_t}}
    $$

  - 当 $\lambda_1 = 0$（简化更新）：

    $$
    var = -\frac{\eta \cdot g_t}{\lambda_2 T \eta + \sqrt{gg_t}}
    $$

  其中 $\eta=$ `lr`（学习率），$\lambda_1=$ `l1`（L1 正则化强度），$\lambda_2=$ `l2`（L2 正则化强度），$T=$ `global_step`（全局训练步数，int64 标量）。

- **使用场景**：Adagrad Dual Averaging 优化器的 step 阶段；与 TensorFlow `tf.raw_ops.ApplyAdagradDA` 语义对齐，`var` / `gradient_accumulator` / `gradient_squared_accumulator` 在函数返回后被原地覆盖。

- **版本差异**：v1.0 仅适配 Ascend 950 (DAV_3510)；相比 TensorFlow 原生算子，额外扩展 FLOAT16 / BFLOAT16 数据类型支持，放弃 FLOAT64（NPU 平台无原生 fp64 计算单元）。

## 参数说明

<table style="table-layout: fixed; width: 1576px"><colgroup>
<col style="width: 200px">
<col style="width: 170px">
<col style="width: 400px">
<col style="width: 260px">
<col style="width: 160px">
<col style="width: 140px">
</colgroup>
<thead>
  <tr>
    <th>参数名</th>
    <th>输入/输出</th>
    <th>描述</th>
    <th>数据类型</th>
    <th>数据格式</th>
    <th>维度 rank</th>
  </tr></thead>
<tbody>
  <tr>
    <td>var</td>
    <td>输入/输出（inplace）</td>
    <td>待更新的模型参数张量，对应公式中 var。函数返回后内容被覆盖。</td>
    <td>FLOAT、FLOAT16、BFLOAT16</td>
    <td>ND</td>
    <td>1-8</td>
  </tr>
  <tr>
    <td>gradient_accumulator</td>
    <td>输入/输出（inplace）</td>
    <td>梯度累加器 g，对应公式中的 g。shape、dtype 与 var 一致。</td>
    <td>与 var 一致</td>
    <td>ND</td>
    <td>1-8</td>
  </tr>
  <tr>
    <td>gradient_squared_accumulator</td>
    <td>输入/输出（inplace）</td>
    <td>梯度平方累加器 gg，对应公式中的 gg。shape、dtype 与 var 一致。</td>
    <td>与 var 一致</td>
    <td>ND</td>
    <td>1-8</td>
  </tr>
  <tr>
    <td>grad</td>
    <td>输入</td>
    <td>当前步梯度，对应公式中 ∇。shape、dtype 与 var 一致。</td>
    <td>与 var 一致</td>
    <td>ND</td>
    <td>1-8</td>
  </tr>
  <tr>
    <td>lr</td>
    <td>输入（attr / scalar）</td>
    <td>学习率，对应公式中 η。aclnn 接口为 double 标量，图模式 IR 为 Float attr。</td>
    <td>double（aclnn）/ Float（GE IR）</td>
    <td>-</td>
    <td>标量</td>
  </tr>
  <tr>
    <td>l1</td>
    <td>输入（attr / scalar）</td>
    <td>L1 正则化强度，对应公式中 λ₁。建议 ≥ 0；l1 &gt; 0 时启用软阈值更新分支。</td>
    <td>double（aclnn）/ Float（GE IR）</td>
    <td>-</td>
    <td>标量</td>
  </tr>
  <tr>
    <td>l2</td>
    <td>输入（attr / scalar）</td>
    <td>L2 正则化强度，对应公式中 λ₂。建议 ≥ 0。</td>
    <td>double（aclnn）/ Float（GE IR）</td>
    <td>-</td>
    <td>标量</td>
  </tr>
  <tr>
    <td>global_step</td>
    <td>输入（attr / scalar）</td>
    <td>全局训练步数，对应公式中 T。aclnn 接口为 int64_t 标量，图模式 IR 为 Int attr。</td>
    <td>int64_t（aclnn）/ Int（GE IR）</td>
    <td>-</td>
    <td>标量</td>
  </tr>
  <tr>
    <td>var_out</td>
    <td>输出（inplace 映射到 var）</td>
    <td>更新后的 var。aclnn 接口中与 var 指向同一块内存。</td>
    <td>与 var 一致</td>
    <td>ND</td>
    <td>1-8</td>
  </tr>
  <tr>
    <td>gradient_accumulator_out</td>
    <td>输出（inplace 映射到 gradient_accumulator）</td>
    <td>更新后的 g。aclnn 接口中与 gradient_accumulator 指向同一块内存。</td>
    <td>与 var 一致</td>
    <td>ND</td>
    <td>1-8</td>
  </tr>
  <tr>
    <td>gradient_squared_accumulator_out</td>
    <td>输出（inplace 映射到 gradient_squared_accumulator）</td>
    <td>更新后的 gg。aclnn 接口中与 gradient_squared_accumulator 指向同一块内存。</td>
    <td>与 var 一致</td>
    <td>ND</td>
    <td>1-8</td>
  </tr>
</tbody></table>

> **接口风格说明**：`lr / l1 / l2 / global_step` 在 aclnn L2 接口中以 `double / int64_t` **标量 attr** 形式传入（非 `aclTensor*`）；在 GE IR 图模式中以 `Float / Int` **Attr** 形式声明。这一设计与需求文档中的"标量 tensor"规格不完全相同，实现时 host Tiling 将 attr 下发到 Kernel 做分支与公式计算，语义等价。

## 约束说明

- **dtype 严格一致**：`var`、`gradient_accumulator`、`gradient_squared_accumulator`、`grad` 的数据类型必须完全一致（均为 FLOAT、FLOAT16 或 BFLOAT16 之一）。算子内部不做隐式 Cast。
- **标量类型固定**：
  - aclnn 接口中 `lr / l1 / l2` 固定为 `double`，`global_step` 固定为 `int64_t`。
  - GE IR Attr 中 `lr / l1 / l2` 为 `Float`，`global_step` 为 `Int`。
- **shape 约束**：
  - `var`、`gradient_accumulator`、`gradient_squared_accumulator`、`grad` 的 shape 必须完全相同，rank ∈ [1, 8]。
  - shape 可包含任意维度组合，支持 `[N]`、`[N, C]`、`[N, C, H, W]` 等常见形状。
- **空 tensor**：当 `var`/ `grad` 元素数为 0 时，接口直接返回成功，不执行任何计算（与 TensorFlow 行为一致）。
- **数值稳定性**：
  - 建议 `l1 ≥ 0`，`l2 ≥ 0`，`global_step ≥ 1`。
  - 当 `l2 = 0` 且 `gradient_squared_accumulator` 中存在 0 元素时，对应位置分母可能退化为 0，输出可能为 NaN / Inf（与 TensorFlow 原生行为一致，不做特殊保护）。
- **inplace 语义**：`var` / `gradient_accumulator` / `gradient_squared_accumulator` 在 aclnn 接口中既作为输入，也作为输出（两侧同地址同 dtype），函数返回后原张量内容被覆盖；图模式下三个输出与对应输入指向同一内存（与 TensorFlow IR 对齐）。
- **fp16 / bf16 精度**：Kernel 内部将低精度数据 Cast 到 fp32 做中间计算，最终再 Cast 回原 dtype 写回 GM，精度达到浮点计算类社区标准（MERE / MARE）。
- **L1 分支选择**：host Tiling 阶段根据 `l1` 取值编码 TilingKey，Kernel 通过 `if constexpr` 模板特化选择不同计算 DAG（避免运行时分支预测开销）。
- **非连续 tensor**：aclnn L2 接口内部做 Contiguous 处理，外部可直接传入非连续 tensor。
- **确定性**：纯逐元素计算，无 Reduce 与矩阵运算，相同输入相同硬件配置下输出 bit-exact 一致。

## 调用说明

<table><thead>
  <tr>
    <th>调用方式</th>
    <th>调用样例</th>
    <th>说明</th>
  </tr></thead>
<tbody>
  <tr>
    <td>aclnn 调用</td>
    <td><a href="./examples/test_aclnn_apply_adagrad_da.cpp">examples/test_aclnn_apply_adagrad_da.cpp</a></td>
    <td rowspan="2">
      编译与运行步骤：<br>
      1. 先在算子根目录执行 <code>bash build.sh --soc=ascend950</code> 构建自定义算子包，并安装 <code>custom_opp_*.run</code>；<br>
      2. 进入 <code>examples/</code> 目录执行 <code>bash run.sh --eager</code>（aclnn 示例）或 <code>bash run.sh --graph</code>（图模式示例）。<br>
      3. Mock 模式（无 NPU）：执行 <code>bash run.sh --mock</code>，走 CPU Golden 自测。
    </td>
  </tr>
  <tr>
    <td>图模式 (GE IR) 调用</td>
    <td><a href="./examples/test_geir_apply_adagrad_da.cpp">examples/test_geir_apply_adagrad_da.cpp</a></td>
  </tr>
</tbody></table>

### aclnn 两段式调用流程

1. 调用 `aclnnApplyAdagradDAGetWorkspaceSize` 传入 7 个 tensor（var / ga / gsa / grad + 3 个 Ref 输出占位 tensor）与 4 个标量 attr（`lr / l1 / l2 / global_step`），获取所需 workspace 大小与 `aclOpExecutor`。
2. 根据返回的 `workspaceSize` 在 Device 侧申请 workspace 内存。
3. 调用 `aclnnApplyAdagradDA` 执行 Kernel。`var / gradient_accumulator / gradient_squared_accumulator` 被 inplace 更新。

详细接口签名与参数说明见 [aclnn 接口文档](./docs/aclnnApplyAdagradDA.md)。

### 图模式 (GE IR) 调用流程

1. 调用 `ge::GEInitialize` 初始化 GE 运行时，创建 `Session`。
2. 基于 `op::ApplyAdagradDA` 算子构建计算图：4 个 Data 节点提供 `var / gradient_accumulator / gradient_squared_accumulator / grad`，4 个标量通过 `SetAttr("lr", ...)` / `SetAttr("l1", ...)` / `SetAttr("l2", ...)` / `SetAttr("global_step", ...)` 注入。
3. 调用 `session->AddGraph` + `session->RunGraph` 执行图。
4. 读取 `var_out / gradient_accumulator_out / gradient_squared_accumulator_out` 三个输出。

## 参考资源

- [需求分析文档](./docs/REQUIREMENTS.md)
- [详细设计文档](./docs/DESIGN.md)（手写 AscendC Kernel，注册算子方式）
- [aclnnApplyAdagradDA API 文档](./docs/aclnnApplyAdagradDA.md)
- [测试设计文档](./docs/TEST.md)
- [最终精度验收报告](./docs/precision-report.md)
- TensorFlow 基线：`tf.raw_ops.ApplyAdagradDA`（`tensorflow/core/kernels/training_ops.cc:113-136`）
- 论文：Duchi, J., Hazan, E., & Singer, Y. *Adaptive Subgradient Methods for Online Learning and Stochastic Optimization*, JMLR 2011
