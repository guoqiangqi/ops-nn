# ApplyAdamD（图模式算子，无 aclnn 接口）

> ⚠️ **本算子无 aclnn（L2）接口。**
> ApplyAdamD 为 TensorFlow / GE 风格的图模式算子，CANN 中**不提供** `aclnnApplyAdamDGetWorkspaceSize` / `aclnnApplyAdamD` 两段式函数原型，也无 `aclnn_apply_adam_d.h`。
> 调用方式：通过算子 IR（`REG_OP(ApplyAdamD)`）**构图（GE/IR）下发**。
> experimental 工程使用 `ACLNNTYPE aclnn_exclude`，不生成 aclnn 公共头。
>
> 本文档替代标准 `aclnn{Op}.md`，描述图模式调用形态（OpType、输入/输出/属性、dtype/format），不臆造 aclnn 函数原型。

## 产品支持情况

| 产品 | 是否支持 |
| :----------------------------------------- | :------:|
| <term>Ascend 950PR/Ascend 950DT</term> | √ |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term> | √ |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> | √ |
| <term>Atlas 200I/500 A2 推理产品</term> | × |
| <term>Atlas 推理系列产品</term> | √ |
| <term>Atlas 训练系列产品</term> | √ |

> 本任务（experimental）新增 **ascend910b（Atlas A2 训练/推理系列）** 原生开源 AscendC kernel；其余产品由既有实现支持。

## 功能说明

- 接口功能：根据 Adam 算法对参数张量 `var` 做单步更新。本算子与 `ApplyAdam` 计算逻辑相同，但**除原地更新 `var` 外，额外输出更新后的 `m` 和 `v`**（"_d" 变体）。
- 第三方框架兼容：TensorFlow `ApplyAdam`。
- 计算公式：

  $$
  lr' = learning\_rate \times \frac{\sqrt{1 - beta2\_power}}{1 - beta1\_power}
  $$

  $$
  m = m + (1 - beta1) \times (grad - m)
  $$

  $$
  v = v + (1 - beta2) \times (grad \times grad - v)
  $$

  - 若 use_nesterov = True：

    $$
    var = var - lr' \times \frac{m \times beta1 + (1 - beta1) \times grad}{\epsilon + \sqrt{v}}
    $$

  - 若 use_nesterov = False：

    $$
    var = var - lr' \times \frac{m}{\epsilon + \sqrt{v}}
    $$

  其中分母中的 $\sqrt{v}$ 使用**更新后**的 $v$；$\epsilon$ 为数值稳定小常数。BFLOAT16 / FLOAT16 输入在算子内部统一升精度到 FLOAT32 计算后再降回原数据类型。

## 调用形态（图模式 / GE IR）

本算子不提供两段式 aclnn 接口，调用形态如下：

| 项目 | 内容 |
| :--- | :--- |
| OpType | `ApplyAdamD` |
| IR 原型 | `REG_OP(ApplyAdamD)`（见 [算子 IR](../op_graph/apply_adam_d_proto.h)，本任务沿用 `optim/apply_adam_d/op_graph/apply_adam_d_proto.h`） |
| 输入个数 | 10（顺序固定，见下表） |
| 输出个数 | 3（`var`、`m`、`v`，原地 / ref 更新） |
| 属性个数 | 2（`use_locking`、`use_nesterov`） |
| 数据格式 | ND |
| 动态 shape | 支持（静态 / 动态 shape、动态 rank） |

## 参数说明

<table style="undefined;table-layout: fixed; width: 980px"><colgroup>
<col style="width: 110px">
<col style="width: 130px">
<col style="width: 300px">
<col style="width: 320px">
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
    <td>var</td>
    <td>输入（ref）</td>
    <td>待更新的参数张量，应来自Variable。与m/v/grad同shape。对应公式中var。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>m</td>
    <td>输入（ref）</td>
    <td>一阶矩估计，应来自Variable。与var同shape、同数据类型。对应公式中m。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>v</td>
    <td>输入（ref）</td>
    <td>二阶矩估计，应来自Variable。与var同shape、同数据类型。对应公式中v。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>beta1_power</td>
    <td>输入</td>
    <td>beta1的幂次，标量（shape为[1]或标量）。对应公式中beta1_power。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>beta2_power</td>
    <td>输入</td>
    <td>beta2的幂次，标量。对应公式中beta2_power。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>lr</td>
    <td>输入</td>
    <td>学习率learning_rate，标量。对应公式中learning_rate。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>beta1</td>
    <td>输入</td>
    <td>一阶矩估计的衰减率，标量。对应公式中beta1。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>beta2</td>
    <td>输入</td>
    <td>二阶矩估计的衰减率，标量。对应公式中beta2。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>epsilon</td>
    <td>输入</td>
    <td>用于数值稳定性的小常数，标量。对应公式中ε。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>grad</td>
    <td>输入</td>
    <td>梯度张量，与var同shape、同数据类型。对应公式中grad。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>use_locking</td>
    <td>属性</td>
    <td>是否使用锁机制保护var、m、v的更新操作，默认为False。</td>
    <td>Bool</td>
    <td>-</td>
    </tr>
    <tr>
    <td>use_nesterov</td>
    <td>属性</td>
    <td>是否使用Nesterov加速梯度，默认为False。决定var更新分支。</td>
    <td>Bool</td>
    <td>-</td>
    </tr>
    <tr>
    <td>var</td>
    <td>输出</td>
    <td>更新后的参数张量，与输入var同地址原地更新。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>m</td>
    <td>输出</td>
    <td>更新后的一阶矩估计，与输入m同地址原地更新。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>v</td>
    <td>输出</td>
    <td>更新后的二阶矩估计，与输入v同地址原地更新。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
    </tr>
</tbody></table>

## 约束说明

- var、m、v、grad 必须具有**相同的 shape**。
- beta1_power、beta2_power、lr、beta1、beta2、epsilon 必须为**标量**（shape 为 `[1]` 或标量）。
- 全部 10 个输入与 3 个输出的**数据类型必须一致**（与 var 相同），取值范围 {BFLOAT16, FLOAT16, FLOAT}。
- 数据格式均为 ND。
- 确定性说明：本算子为纯 Elementwise 计算，无跨元素归约 / 原子累加，**默认确定性实现**（相同输入产生相同输出）。
- 数值约束：`1 - beta1_power` 作分母须非 0（由调用方保证）；`v` 在 Adam 语义下非负，分母 `ε + sqrt(v)` 由 epsilon 提供数值稳定。
- 算子原型标注 deprecated（建议使用 `ApplyAdam`）；本任务仅补 ascend910b 端侧原生实现，不改变 IR 与功能定位。

## 调用说明

**本算子无 aclnn（L2）两段式接口，仅支持图模式（GE / IR 构图）调用。** 下文给出图模式调用形态与示例代码段。

| 调用方式 | 调用样例 | 说明 |
|--------------|----------|------|
| 图模式调用（GE / IR） | [test_geir_apply_adam_d](../examples/test_geir_apply_adam_d.cpp)（本算子 ascend910b GE IR 调用示例） | 通过[算子 IR](../op_graph/apply_adam_d_proto.h)（`REG_OP(ApplyAdamD)`）构图方式调用 ApplyAdamD 算子。 |

### 图模式调用示例（GE / IR 构图）

调用流程：`GEInitialize` → 用 `op::ApplyAdamD` 构造算子节点 → 依次 `set_input_*` 绑定 **10 个输入**（顺序固定）+ `set_attr_*` 设置 **2 个属性** → `Session::AddGraph` + `RunGraph` 下发，输出为原地 / ref 更新的 **3 个输出**（`var`、`m`、`v`）。下列代码段对齐 [`examples/test_geir_apply_adam_d.cpp`](../examples/test_geir_apply_adam_d.cpp)（完整可编译运行示例，含数据生成 / 计时 / 结果落盘）：

```cpp
#include "graph.h"
#include "ge_api.h"
#include "ge_ir_build.h"
#include "../op_graph/apply_adam_d_proto.h"  // REG_OP(ApplyAdamD)
using namespace ge;

// 构造 ApplyAdamD 单算子图：OpType = ApplyAdamD，10 输入 / 3 输出 / 2 属性。
// inDtype ∈ {DT_BF16, DT_FLOAT16, DT_FLOAT}；var/m/v/grad 同形张量，其余 6 个输入为标量(shape=[1])。
int BuildApplyAdamDGraph(DataType inDtype, Graph& graph,
                         std::vector<Operator>& inputs, std::vector<Operator>& outputs) {
    auto applyAdamD = op::ApplyAdamD("applyAdamD1");
    std::vector<int64_t> xShape = {2, 30};        // var / m / v / grad 同形张量
    std::vector<int64_t> sShape = {1};            // 标量形状

    // 为 10 个输入各构造一个 Data 占位节点（此处省略 Data/TensorDesc 构造细节，见示例 ADD_INPUT 宏）。
    auto var = op::Data("var").set_attr_index(0);  // 同理构造 m, v, beta1_power, beta2_power,
                                                   // lr, beta1, beta2, epsilon, grad
    // ... 为每个占位节点设置 TensorDesc(Shape, FORMAT_ND, inDtype) ...

    // 顺序固定绑定 10 个输入（与参数说明表一致）：
    applyAdamD.set_input_var(var)
              .set_input_m(m)
              .set_input_v(v)
              .set_input_beta1_power(beta1_power)
              .set_input_beta2_power(beta2_power)
              .set_input_lr(lr)
              .set_input_beta1(beta1)
              .set_input_beta2(beta2)
              .set_input_epsilon(epsilon)
              .set_input_grad(grad);

    // 设置 2 个属性（默认均为 false；use_nesterov=true 时切换 var 更新分支）：
    applyAdamD.set_attr_use_locking(false);
    applyAdamD.set_attr_use_nesterov(false);

    inputs = {var, m, v, beta1_power, beta2_power, lr, beta1, beta2, epsilon, grad};
    outputs.push_back(applyAdamD);  // 3 输出 var/m/v 由 applyAdamD 节点承载（原地 / ref 更新）
    return 0;
}

// 主流程（节选）：
// ge::GEInitialize(global_options);
// BuildApplyAdamDGraph(DT_FLOAT, graph, inputs, outputs);
// graph.SetInputs(inputs).SetOutputs(outputs);
// ge::Session* session = new Session(build_options);
// session->AddGraph(graph_id, graph, graph_options);
// session->RunGraph(graph_id, input /*已填数据的 Tensor*/, output);  // output 为更新后的 var/m/v
// ge::GEFinalize();
```

> 端到端 GE 建图运行需先将 ApplyAdamD 自定义算子包部署到 OPP（`ASCEND_CUSTOM_OPP_PATH`）。本环境亦提供 kernel 直调示例 `examples/test_kernel_direct_apply_adam_d.asc`（可在真实 NPU 跑通），详见 `examples/run.sh` 与 [README](../README.md) 「调用说明」。完整 GE IR 示例（含 10 输入 Data 节点构造、数据生成、属性设置、结果落盘）见 `experimental/optim/apply_adam_d/examples/test_geir_apply_adam_d.cpp`。
