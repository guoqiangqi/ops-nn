# PoissonNllLoss — 需求文档（A5 / arch35 / Ascend950）

> 命名：CANN 官方 OpType = `PoissonNllLoss`（`REG_OP(PoissonNllLoss)` / `OP_ADD`），对应 PyTorch `torch.nn.PoissonNLLLoss` / `torch.nn.functional.poisson_nll_loss`。目录 `loss/poisson_nll_loss`。
> A2 权威来源：canndev `ops/built-in/` —— proto `op_proto/nn_norm_ops.h` `REG_OP(PoissonNllLoss)`（IR 输入 `input_x`/`target`、输出 `loss`）；TBE `tbe/impl/poisson_nll_loss.py`（实机 dtype/attr/shape 权威）。**A2 侧无 aclnn 接口**。
> A5 现状：本次为 arch35 **首个 AscendC 实现**（A2 仅 TBE，无 AscendC 算子）。def.cpp 仅 `AddConfig("ascend950")`。功能对齐 A2 TBE。

## 1. 功能概述

泊松分布负对数似然损失（Poisson negative log likelihood loss），常用于计数数据回归。输入预测 `input_x` 与目标 `target`（**同 shape**），逐元素计算损失，再按 `reduction` 归约。核心模式：逐元素（element-wise，无跨元素依赖）+ 末端可选全轴归约。

## 2. 计算公式

**log_input=True：**
```
loss = exp(input_x) - target * input_x
```
**log_input=False：**
```
loss = input_x - target * log(input_x + eps)
```
**full=True 额外加斯特林近似项：**
```
stirling = target*log(target) - target + 0.5*log(2π*target)   (target > 1)
stirling = 0                                                  (target ≤ 1)
loss = loss + stirling
```
**reduction：** `none`→逐元素 loss；`mean`→`Σloss / N`；`sum`→`Σloss`。

**算法与排布：**
- 计算主体为逐元素（element-wise，无跨元素依赖）：每个输出元素仅依赖同位 `input_x`/`target`；`full` 的斯特林项按 `target>1` 掩码逐元素条件计算。
- `reduction=mean/sum` 在末端做全轴归约 → 标量，不回流（非 Norm 类）。

**infershape 结论（严格非广播）**：`target` 与 `input_x` **shape 必须完全相同**——infershape 显式逐维校验，rank 不同或任一维不等即返回 `GRAPH_FAILED`（对齐 A2 TBE 入口硬校验 `if not operator.eq(shape_input, shape_target): raise`）。A2 compute 层虽调用 `tbe.broadcast`，但入口已强制等 shape，**A2 实际不支持广播**（broadcast 为恒等死代码）；A5 保持同契约。输出 shape：`reduction=none`→同 `input_x`；`mean`/`sum`→标量。

## 3. 910B/910C 支持范围

> 910B = ascend910b，910C = ascend910_93（A2 家族）。本节是客观基线，A5 对齐它。

### 3.1 原型 / shape·dtype 约束

| 维度 | 910B/910C | 依据 |
|---|---|---|
| input_x/target/loss dtype | **float16 / float32**；三者同 dtype（不支持混合） | TBE `poisson_nll_loss.py` dtype 校验 |
| shape | **input_x.shape == target.shape**（严格非广播）；空 tensor 不支持 | TBE 入口 `operator.eq(shape_input, shape_target)` 硬校验 |
| attr log_input | bool，默认 True | TBE 参数 |
| attr full | bool，默认 False | TBE 参数 |
| attr eps | float，默认 1e-8，**≠0** | TBE 入口 `if eps==0: raise` |
| attr reduction | none / mean / sum，默认 mean | TBE `reduction` 校验 |

> IR 原型：输入 `input_x` / `target`，输出 `loss`（`REG_OP(PoissonNllLoss)`，proto `nn_norm_ops.h`）。

### 3.2 通路（canndev 源码 + torch_npu 二进制逐条核实）

| 通路 | 910B/910C | 依据 |
|---|---|---|
| GE 图（geir） | ✅ | `nn_norm_ops.h` `REG_OP(PoissonNllLoss)` |
| aclnn | ❌ | A2 侧无 aclnn 接口 |
| tf | ❌ | 无 |
| onnx | ❌ | 无 |
| caffe | ❌ | 无 |
| torch 单算子 | ❌ 不涉及 | torch `poisson_nll_loss` 是 composite 分解，不走本融合算子；`aclnnPoissonNllLoss` 无 torch_npu 引用（dispatcher 权威判定） |

### 3.3 产品

ascend910b / ascend910_93（A2 家族）。

## 4. 本次需求目标架构

纯 A5：**Ascend950 / DAV_3510 / arch35**，regbase 实现，不照抄 A2 arch22/TIK。**A5 vs A2 差异必 soc 隔离，不碰 A2 功能/原型**。本次为 arch35 **首个 AscendC 实现**（A2 仅 TBE，无 AscendC 算子），def.cpp 仅 `AddConfig("ascend950")`。kernel/tiling/双缓冲分发等属**实现细节**，见 02 设计。

## 5. 新增范围

支持面（dtype/shape/attr/通路）**全对齐 910B/910C，无新增**。接口面同样对齐：无 aclnn（`ACLNNTYPE aclnn_exclude`），仅 GE 图（geir）单通路。

> 实现细节（kernel/tiling/双缓冲分发）见 02 设计，不在本节。

## 6. 附录

### 6.1【A2】广播不支持（严格非广播）

- `target` 与 `input_x` **shape 必须完全相同**：A2 compute 层虽调用 `tbe.broadcast`，但入口 `operator.eq(shape_input, shape_target)` 已强制等 shape，**broadcast 为恒等死代码**，A2 实际不支持广播。rank 不同或任一维不等 → infershape `GRAPH_FAILED`（对齐 A2 入口 raise）。A5 保持同契约。

### 6.2【A2】输入输出约束

- `input_x`/`target` 严格同 shape 同 dtype（非广播，见 §2 infershape 结论）；rank 支持动态（def `DynamicShape/RankSupportFlag(true)`）。
- `eps ≠ 0`（守护 log_input=False 路径的 `log(input_x+eps)`）；reduction 必须 ∈ {none,mean,sum}，否则拒绝。
- `loss` 有效性：`reduction=none` 逐元素同 input_x shape；`mean`/`sum` 聚合为标量。
- 确定性：`sum`/`mean` 归约走两阶段确定性归约（无 atomic），结果 bitwise 可复现（实现细节见 02）。

### 6.3 边界与异常（DFX）

| 项 | 声明 | 归属 |
|---|---|---|
| 空 tensor | **一律不支持**：任何维为 0（元素总数 0）→ tiling `totalIdx==0` 拒绝返回 `GRAPH_FAILED`。无「可空轴」（非归约轴亦不可空），对齐 A2 无空 tensor 路径 | 【A2】语义 |
| shape 不等（非广播） | rank 不同或任一维不等 → infershape `GRAPH_FAILED`（对齐 A2 入口 raise） | 【A2】语义 |
| eps=0 | tiling 拒绝 `GRAPH_FAILED`（对齐 A2 `if eps==0: raise`） | 【A2】语义 |
| reduction 非法 | 非 none/sum/mean 字符串 → tiling strcmp 三分支 else 拒绝 `GRAPH_FAILED` | 【A2】语义 |
| 低精度 fp16 | 内部提升 fp32 计算（exp/log/mul/sub 及归约累加恒 fp32），输出再 Cast 回 fp16，对齐 A2 fp32 中间量 | 【A2】TBE |
| exp 溢出 / log 域 | log_input=True 的 `exp(input_x)` 大值溢出、log_input=False 的 `log(input_x+eps)` 负域/近零行为对齐 torch/A2 golden（inf/nan 语义见 02 §6.x） | 【A2】语义 |
| -1/-2 动态 shape | def `DynamicShape/RankSupportFlag(true)`；infershape 逐维校验时跳过 -1 未知维、-2 未知 rank | 【A5】 |
