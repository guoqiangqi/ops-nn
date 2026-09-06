# MultilabelMarginLoss — 需求文档（A5 / arch35 / Ascend950）

> 命名：CANN 官方 OpType = `MultilabelMarginLoss`（label 的 l 小写，`REG_OP(MultilabelMarginLoss)` / `OP_ADD`），对应 PyTorch `MultiLabelMarginLoss`（大写 L）。目录 `loss/multilabel_margin_loss`。
> A2 权威来源：canndev `ops/built-in/` —— proto `op_proto/nn_norm_ops.{h,cc}` `REG_OP(MultilabelMarginLoss)`；TBE `tbe/impl/multilabel_margin_loss.py`（实机 dtype/reduction 权威）；aclnn `op_api/inc/level2/aclnn_multilabel_margin_loss.h`。
> A5 现状：CANNBot 提交 `b87736be7` 仅落了一份**通用 AscendC kernel + def 挂 ascend950 config**，无 `op_kernel/arch35/` regbase、无 arch35 build 路由（`COMPUTE_UNIT/TILING_DIR`）、无 `config/ascend950/binary.json`、未验证 → **不构成 arch35 A5 实现**。本次为**新写 A5（arch35）**，可参考该通用代码的算法逻辑。

---

## 1. 功能概述

多标签间隔损失（multi-label margin ranking loss）。输入预测 `x` 与标签索引 `target`（同 shape，`target` 每行为若干有效类别下标，遇 `-1` 终止），逐样本计算多标签间隔损失，同时输出 `is_target` 标签位置掩码。核心模式：逐样本独立、静态 2D/1D 处理；`reduction` 支持 `none`/`mean`/`sum`。

## 2. 计算公式

对样本 n，设有效标签集合 `T_n`（`target[n]` 中 `-1` 之前的下标，去到首个 `-1`），非标签集合 = `{0..C-1} \ T_n`：
```
loss[n] = (1 / C) * Σ_{j∈T_n} Σ_{i∉T_n} max(0, 1 - (x[n][j] - x[n][i]))
```
并输出 `is_target[n][i] = 1 (i∈T_n) else 0`。`reduction`：`none`→逐样本 `loss`；`mean`→`Σloss / N`；`sum`→`Σloss`。

**infershape 结论**：输出 `y` —— `reduction=none`+2D→`[N]`，`none`+1D 或 `mean`/`sum`→标量 `[1]`；`is_target` 与 `target` 同 shape。def `DynamicShape/RankSupportFlag(true)`；infershape 传播动态维（-1 SetDim）+ 动态 rank（-2 UNKNOWN_RANK 透传，原实现漏了 -2，已照 nll_loss 补齐）；infershape UT 5/5 PASS（含 -1/-2）。

## 3. 910B/910C 支持范围

> 910B = ascend910b，910C = ascend910_93（A2 家族）。本节是客观基线，A5 对齐它。

### 3.1 原型（输入/输出/属性）

| 项 | 名称 | 类型 | 说明 |
|---|---|---|---|
| 输入 | `x` | FLOAT/FLOAT16/BF16, ND | 预测，`[N, C]`（2D）或 `[C]`（1D） |
| 输入 | `target` | INT32, ND | 标签下标，**与 x 同 shape**；每行有效标签后以 `-1` 填充 |
| 输出 | `y` | 同 x dtype, ND | 损失；`reduction=none`+2D→`[N]`，`none`+1D 或 `mean`/`sum`→标量 `[1]` |
| 输出 | `is_target` | INT32（GE 图路径）/ 跟随 `x` FLOAT·FLOAT16·BFLOAT16（aclnn 路径），ND | 与 `target` 同 shape，标记标签位置（0/1 掩码值由 target 派生）。**🆕 A5** aclnn **跟随 self**（torch 契约 is_target==self，免 int32→float Cast 依赖），GE 保 int32 对齐 A2，详见 `design_decision_is_target_dtype.md` |
| 属性 | `reduction` | String，默认 `"mean"` | `"none"`/`"mean"`/`"sum"` |

### 3.2 shape / dtype 约束

| 维度 | 910B/910C | 依据 |
|---|---|---|
| x/y dtype | **float32 / float16 / bfloat16** | TBE `check_dtype_rule(("bfloat16","float16","float32"))` |
| target/is_target dtype | int32 | TBE `check_dtype_rule(("int32",))` |
| shape | `[N,C]`（2D）或 `[C]`（1D）；**x.shape == target.shape** | TBE `_check_shape`（predict/label 同 shape）；`nd_flag = len==2` |
| reduction | none / mean / sum | TBE `check_redution_tuple=("none","mean","sum")` |

> proto REG_OP 的 `TensorType({DT_FLOAT,DT_FLOAT16,DT_BF16})` 与 TBE 实检一致（无过度声明分歧，区别于 NonZeroWithValue）。

### 3.3 通路（canndev 源码 + torch_npu 二进制逐条核实）

| 通路 | 910B/910C | 依据 |
|---|---|---|
| GE 图（geir） | ✅ | `nn_norm_ops.cc` REG_OP + INFER_FUNC_REG |
| tf | ❌ | tf_plugin 无本体（仅 shape 变体） |
| onnx | ❌ | 无 |
| caffe | ❌ | 无 |
| torch 单算子 | ✅ | `torch.nn.functional.multilabel_margin_loss`（标准 aten 经 PrivateUse1 注册到 NPU；dispatcher 权威判定） |
| aclnn | ✅ | `op_api/inc/level2/aclnn_multilabel_margin_loss.h` |

### 3.4 产品

ascend910b / ascend910_93（A2 家族）。

## 4. 本次需求目标架构

纯 A5：**Ascend950 / DAV_3510 / arch35**，regbase 实现，不照抄 A2 arch22/TIK。**A5 vs A2 差异必 soc 隔离，不碰 A2 功能/原型**。arch35 regbase 内核 / tiling / 双代路由属**实现细节**，见 02 设计。

## 5. 新增范围

支持面对齐 910B/910C（§3），A5 相对 A2 仅两项新增：

- 🆕【A5】**is_target aclnn 跟随 self**：is_target 掩码值由 target 派生（0/1）。GE 图路径保持 A2 的 int32；**aclnn 路径改为跟随 self dtype（fp32/fp16/bf16），对齐 torch 契约 is_target==self**，让 kernel 按 self dtype **直接产出**、消除对 base `Cast`(int32→float，含 fp16/bf16) 算子的依赖（该 Cast 在部分 950 环境未部署会致 aclnn 561103）。**注**：早期曾误定为"aclnn 恒 fp32"，但那违反 is_target==self（fp16/bf16 self 会被拒）且只堵 int32→fp32 一个 cast，已纠正为跟随 self。单算子级由 `op_host` tiling `CheckDtypeValid` 守护 `is_target∈{int32,=x}`。证据与决策见 `design_decision_is_target_dtype.md`。
- 🆕【A5】**-2 UNKNOWN_RANK（动态 rank）infershape 传播**：def 两代均声明 `DynamicRankSupportFlag(true)`，但 **A2 基线 infershape 未实现 -2**（漏了）；A5 补齐 -2 透传（infershape 输出两维均传 -2）。实现上 **soc 门控为 ascend950**（A2 走 else=基线原样、不处理 -2，不碰 A2）。**注**：`-1`（动态维）两代本就一致（非新增），仅 `-2` 为 A5 新增。

> 实现细节（arch35 regbase 内核/tiling/双代路由）见 02 设计，不在本节。

## 6. 附录

### 6.1【A2】输入输出约束

- `target` 每行是类别下标序列（`0..C-1`），有效段后以 `-1` 填充；解析到首个 `-1` 停止。越界/重复下标行为对齐 A2（A2 按其 TIK 语义处理，golden 以 A2 为准）。
- `y` 有效性：`reduction=none` 逐样本；否则聚合为标量。
- 确定性：逐样本独立、行内累加顺序固定 → 确定性稳定。

### 6.2 边界与异常（DFX）

| 项 | 声明 | 归属 |
|---|---|---|
| 空 tensor | **仅支持 N(batch)轴为空**：`[0,C]`(C≥1) 空进空出、真机 PASS。其余轴为空(类别维 C=0)不支持——对齐 torch/A2(要求 C≥1)，aclnn 拒绝为非法(`161002`，已真机验证) | 【A2】语义 |
| inf/nan | 对齐 A2/torch `if(z>0) sum+=z` 语义：`z=1-(x[j]-x[i])`，`z≤0` 及 `nan` 排除(贡献0)、`+inf` 贡献 inf(kernel 用 `CompareScalar(>0)+Select` 严格 >0，非 `Maxs`，故 nan 不传播) | 【A2】语义 |
| 低精度 fp16/bf16 | 中间累加用 fp32（对齐 A2 `nframe_float` fp32 中间量），末位 cast 回 x dtype | 【A2】TBE `calc intermediate variables in float32` |
| `-1` 填充/无有效标签行 | 该样本 `T_n=∅` → loss 贡献 0 | 【A2】语义 |
| -1 动态维(dynamic shape) | **支持**：def `DynamicShapeSupportFlag(true)`；infershape `-1` 维 SetDim 传播（如 `[-1,C]→y=[-1]`）。910B/910C 与 A5 一致 | 【A2】一致 |
| -2 动态 rank(UNKNOWN_RANK) | **A5 门控新增**：def 两代均声明 `DynamicRankSupportFlag(true)`，但 A2 基线 infershape 未实现；A5 补 `-2` 透传（两输出均 UNKNOWN_RANK），实现 **soc 门控为 ascend950**、A2 走基线不处理(见 §5)。infershape UT 5/5 PASS(含 -1、-2；-2 用例 mock 950) | 【A5】新增 |
| 非连续 | 不涉及（静态 2D/1D 连续处理，对齐 A2） | — |
