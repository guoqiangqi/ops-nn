# GruBlockCell

GRU（门控循环单元）**单步前向全融合算子**，对标`tf.raw_ops.GRUBlockCell`（reset_before语义，TensorFlow通路）：给定当前步输入`x`、上一步隐状态`hPrev`、合并权重与偏置，一次调用完成2次GEMM、sigmoid/tanh门控与隐状态更新，输出`r`/`u`/`c`/`h`四个`[B, H]`张量。

本算子**GEIR-only交付**：不提供aclnn通路与接口，通过GE图模式以`op::GruBlockCell`构图调用，或经TensorFlow插件把`tf.raw_ops.GRUBlockCell`自动映射到本算子。

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 950PR/Ascend 950DT</term>   |     √    |
|  <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>   |     ×    |
|  <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>     |     ×    |
|  <term>Atlas 200I/500 A2 推理产品</term>    |     ×    |
|  <term>Atlas 推理系列产品</term>    |     ×    |
|  <term>Atlas 训练系列产品</term>    |     ×    |

## 功能说明

- **算子功能**：GRU单步cell前向计算（B=batch、I=inputSize、H=hiddenSize）。融合完成门控GEMM、候选GEMM、sigmoid/tanh门控激活与状态更新；`r`/`u`/`c`为反向传播所需的中间量外显输出，`h`为新隐状态。
- **计算公式**：

$$
ru\_bar = [x,\ h_{prev}] \cdot w_{ru} + b_{ru} \in \mathbb{R}^{B \times 2H}
$$

$$
r = \sigma(ru\_bar[:,\ 0{:}H]), \qquad u = \sigma(ru\_bar[:,\ H{:}2H])
$$

$$
c = \tanh\left([x,\ h_{prev} \odot r] \cdot w_c + b_c\right)
$$

$$
h = u \odot (h_{prev} - c) + c
$$

  其中σ为sigmoid，⊙为逐元素乘，$[x,\ h_{prev}]$表示沿axis 1拼接。
- **语义要点**：
  - **reset_before变体**：重置门r**先**与hPrev逐元素相乘、**再**进候选GEMM，区别于PyTorch GRU的reset_after语义（`torch.nn.functional.gru_cell`与本算子不等价，不做映射）。
  - **门序r|u**：wRu列序前H列对应r门、后H列对应u门。
  - **步内串行依赖**：候选GEMM依赖门控GEMM的输出r，单kernel内两段Cube计算串行执行。
  - **特殊值语义**：NaN逐元素传播；±Inf经sigmoid/tanh饱和（σ(±Inf)∈{0,1}、tanh(±Inf)=±1），不产生新NaN；全零输入时输出为确定值。

## 参数说明

|参数名|输入/输出/属性|描述|数据类型|数据格式|
|-----|-----------|----|---------|------|
|x|输入|当前步输入，即公式中`x`，shape [B, I]|FLOAT|ND|
|hPrev|输入|上一步隐状态，即公式中`h_prev`，shape [B, H]，dim0与x一致|FLOAT|ND|
|wRu|输入|r/u门合并权重，即公式中`w_ru`，shape [I+H, 2H]（行：x块+h块；列：r块\|u块）|FLOAT|ND|
|wC|输入|候选合并权重，即公式中`w_c`，shape [I+H, H]|FLOAT|ND|
|bRu|输入|r/u门合并偏置，即公式中`b_ru`，shape [2H]（须为rank-1；[1, 2H] size-1广播视图暂不支持，见约束说明）|FLOAT|ND|
|bC|输入|候选偏置，即公式中`b_c`，shape [H]（须为rank-1；[1, H] size-1广播视图暂不支持，见约束说明）|FLOAT|ND|
|r|输出|重置门激活（训练中间量），shape [B, H]|FLOAT|ND|
|u|输出|更新门激活（训练中间量），shape [B, H]|FLOAT|ND|
|c|输出|候选状态（训练中间量），shape [B, H]|FLOAT|ND|
|h|输出|新隐状态，shape [B, H]|FLOAT|ND|

## 约束说明

- **数据类型**：仅float32（6输入与4输出dtype必须一致，无fp16/bf16路径）。
- **数据格式**：仅ND。
- **shape范围**：B∈[1, 2³¹−1]，I∈[1, 65535]，H∈[1, 65535]；x/hPrev/wRu/wC为rank-2，bRu/bC为rank-1。
- **偏置广播视图限制**：[1, 2H]/[1, H] size-1广播视图当前被tiling阶段拒绝（GRAPH_FAILED）。依据（实测登记）：GEIR在线图路对rank-2 size-1视图输入的投递存在框架层缺陷——放行后pass1（c/h）输出数值损坏而pass0（r/u）正常，且与偏置取值无关（零偏置仍错、wC=0恢复），仅改输入声明形状即可复现/消失，原版kernel同样复现（非本实现引入）；放行会把干净报错变成静默错数，故维持rank-1要求，待框架侧修复后放开（届时kernel按ND连续存储平表读取，无需改动）。
- **片上容量约束**：隐状态维实际支持域为**H≤8152**（按8对齐后Hp≤8152）；H超限在host tiling阶段即被拒绝（GRAPH_FAILED），不下发设备执行。边界由 L1 的 aH 全幅回灌槽（h⊙r，pass1 的 h 段 Mmad 需整幅 A、H 向不可分片）决定，容量口径取平台查询值（见 op_host/arch35 tiling 的 PlatformCaps 三级取值）。逼近上界时 nL0c 被迫收窄，吞吐会显著下降（H=8152 约为 H=6144 的 1/8），属优雅降级非功能缺陷。
- **权重布局校验前移**：x/hPrev rank-2、x.shape[0]==hPrev.shape[0]、wRu [I+H, 2H]、wC [I+H, H]、bRu/bC元素数2H/H等约束在InferShape阶段校验（优于TF的kernel运行时校验），违规报`shape_mismatch`。
- **空tensor**：不支持（B/I/H≥1）。
- **属性**：无（对齐TF REGISTER_OP，属性面仅dtype约束T: {float}）。
- **实现形态**：fp32唯一路径，tilingKey恒0单档（静态shape统一kernel）；GM搬运无32B对齐要求，任意合法shape可执行。

## 调用说明

Ascend 950PR/Ascend 950DT ：

| 调用方式 | 调用样例 | 说明 |
|---------|---------|------|
| GE图模式 | [test_geir_gru_block_cell](examples/arch35/test_geir_gru_block_cell.cpp) | 通过[算子IR](op_graph/gru_block_cell_proto.h)以`op::GruBlockCell`构图，经`ge::Session`编译执行 |
| TensorFlow原生接口 | [gru_block_cell_tf_plugin](framework/gru_block_cell_tf_plugin.cpp) | `tf.raw_ops.GRUBlockCell`经TF插件自动映射为GruBlockCell算子 |
| aclnn API | - | 本算子GEIR-only交付，不提供aclnn接口 |

### GE图模式调用

前置条件：构建并安装算子包后，GE经`$ASCEND_OPP_PATH/vendors/<vendor_name>_nn`解析本算子的原型与tiling库。

调用链：`op::GruBlockCell`构图（6个`op::Data`输入+4个[B, H]输出描述）→`ge::Session::AddGraph`（编译：原型→InferShape→tiling→kernel binary→任务生成）→`RunGraph`（下发执行）→输出回收（r/u/c/h各[B, H]）。

```cpp
#include "graph.h"
#include "ge_api.h"    // ge::GEInitialize / ge::Session
#include "gru_block_cell_proto.h"  // 算子原型（op::GruBlockCell）

// 1) 构图：6输入 → GruBlockCell → 4输出
auto gruCellOp = op::GruBlockCell("gru_block_cell");
gruCellOp.set_input_x(dataX);       // x     [B, I]
gruCellOp.set_input_hPrev(dataH);   // hPrev [B, H]
gruCellOp.set_input_wRu(dataWRu);   // wRu   [I+H, 2H]
gruCellOp.set_input_wC(dataWC);     // wC    [I+H, H]
gruCellOp.set_input_bRu(dataBRu);   // bRu   [2H]
gruCellOp.set_input_bC(dataBC);     // bC    [H]

ge::TensorDesc outDesc(ge::Shape({B, H}), ge::FORMAT_ND, ge::DT_FLOAT);
gruCellOp.update_output_desc_r(outDesc);  // u/c/h同形 [B, H]

ge::Graph graph("gru_block_cell");
graph.SetInputs({dataX, dataH, dataWRu, dataWC, dataBRu, dataBC})
     .SetOutputs({gruCellOp});

// 2) 会话编译 + 执行 + 输出回收（feeds为6个host输入张量，GE负责H2D/D2H）
std::map<ge::AscendString, ge::AscendString> options = {
    {"ge.exec.deviceId", "0"}, {"ge.graphRunMode", "1"}};
ge::GEInitialize(options);
ge::Session session(std::map<ge::AscendString, ge::AscendString>{});
session.AddGraph(graphId, graph, options);  // 编译（含InferShape/tiling/kernel binary）
session.RunGraph(graphId, feeds, outputs);  // 执行；outputs依次为r/u/c/h
```

完整可运行样例（含确定性输入构造与独立双精度golden数值比对，容差rtol=1e-5/atol=1e-6）见[test_geir_gru_block_cell.cpp](examples/arch35/test_geir_gru_block_cell.cpp)。

### TensorFlow接入

本算子内置TF插件（构建产物`libcust_tf_parsers.so`），把`tf.raw_ops.GRUBlockCell`1:1自动映射为GruBlockCell：输入(x, h_prev, w_ru, w_c, b_ru, b_c)与输出(r, u, c, h)的顺序、shape、合并权重布局（w_ru [I+H,2H]、门序r|u）两侧完全一致，TF侧无属性且fp32唯一，故无需权重重排与子图展开：

```cpp
// framework/gru_block_cell_tf_plugin.cpp
REGISTER_CUSTOM_OP("GruBlockCell")
    .FrameworkType(TENSORFLOW)
    .OriginOpType("GRUBlockCell")
    .ParseParamsByOperatorFn(AutoMappingByOpFn)
    .ImplyType(ImplyType::TVM);
```

在线执行依赖TF-NPU适配器`npu_device`，且算子须在`tf.function`内调用（适配器仅对`tf.function`内的op触发GE图编译与NPU kernel下发）：

```python
import npu_device
import tensorflow as tf

with npu_device.open().as_default():
    @tf.function(autograph=False)
    def call_gru(x, h_prev, w_ru, w_c, b_ru, b_c):
        return tf.raw_ops.GRUBlockCell(
            x=x, h_prev=h_prev, w_ru=w_ru, w_c=w_c, b_ru=b_ru, b_c=b_c)

    r, u, c, h = call_gru(x, h_prev, w_ru, w_c, b_ru, b_c)
```
