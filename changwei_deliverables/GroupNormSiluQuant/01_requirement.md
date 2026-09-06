# GroupNormSiluQuant 需求文档

## 1. 功能概述

对输入 `x` 按 group 做 GroupNorm 归一化，经仿射变换（gamma/beta）后做可选 SiLU 激活，再按 `quantScale` 做静态量化，输出 int8。同时输出每 group 的 mean、rstd。

融合：GroupNorm + (可选)SiLU + 静态量化(per-tensor / per-channel)。

## 2. 计算公式

对每个 group（含 shapeD 个通道、每通道 hwNum 个元素，group 内共 elemNum=shapeD*hwNum 个元素）：

```
mean  = Σx / elemNum
var   = Σ(x - mean)² / elemNum        // 两遍法(数值稳定,与实现/golden np.var 一致;勿用 Σx²/N-mean² 一遍法)
rstd  = 1 / sqrt(var + epsilon)
对通道 c:  scale = rstd * gamma[c],  bias = -scale * mean + beta[c]
x_norm = x * scale + bias
silu   = activate_silu ? x_norm / (1 + exp(-x_norm)) : x_norm
y[int8]= round( silu * (1 / quantScale[c 或 0]) )   // CastFromF16ToI8, 下溢钳 -128
```

## 3. 910B/910C 支持范围

> 910B = ascend910b，910C = ascend910_93（A2 家族）。本节是客观基线，A5 对齐它。

### 3.1 原型（输入/输出/属性）

| 名称 | 角色 | dtype | 说明 |
|---|---|---|---|
| x | Input(REQUIRED) | bf16 / fp16 | 形状含 N,C,H,W 语义;ND |
| gamma | Input(OPTIONAL) | bf16 / fp16 | 每通道仿射;长度 = shapeC;为空默认 1 |
| beta | Input(OPTIONAL) | bf16 / fp16 | 每通道仿射;长度 = shapeC;为空默认 0 |
| quantScale | Input(REQUIRED) | fp32 | 长度=1(per-tensor) 或 shapeC(per-channel) |
| yOut | Output(REQUIRED) | int8 | 量化输出,同 x 形状 |
| meanOut | Output(REQUIRED) | bf16 / fp16 | 每 group,长度 = N*numGroups |
| rstdOut | Output(REQUIRED) | bf16 / fp16 | 每 group |
| num_groups | Attr(REQUIRED) | int | group 数 |
| eps | Attr(OPTIONAL) | float=1e-5 | 归一化 epsilon |
| activate_silu | Attr(OPTIONAL) | bool=true | 是否做 SiLU |

### 3.2 shape / dtype 约束

- x/gamma/beta 三者 dtype **强制一致**（bf16 或 fp16）；quantScale 恒 fp32；mean/rstd 与 x 同 dtype。**A2 不支持 mix-type（fp32 gamma），arch35 亦不做**（已核实 def/kernel/tiling/aclnn 四处）。
- C 必须能被 num_groups 整除（shapeD = C / num_groups）。
- quantScale 元素数 shapeQuantScale ∈ {1, shapeC}。
- 仅 ND 格式。

### 3.3 通路（canndev 源码 + torch_npu 二进制逐条核实）

| 通路 | 910B/910C | 依据 |
|---|---|---|
| GE 图(geir) | ✅ | `op_graph` proto `REG_OP(GroupNormSiluQuant)`；GE built-in，geir example RunGraph 端到端验证（对齐 A2 内置 GE） |
| aclnn | ✅ | def/kernel/tiling/aclnn 四处已核实存在 aclnn 实现（`aclnnGroupNormSiluQuant`） |
| torch 单算子 | ❌ 不涉及 | torch_npu 无 `group_norm_silu_quant` 绑定；`npu_group_norm_silu` 是无 quant 的不同算子（dispatcher 权威判定） |
| torch 图 | ❌ 不涉及 | 无独立 torch 图通路 |
| tf | ❌ 不涉及 | 对齐 A2，无 tf plugin |
| onnx | ❌ 不涉及 | 对齐 A2，无 onnx plugin |

### 3.4 产品

ascend910b / ascend910_93（A2 家族）。

## 4. 本次需求目标架构

纯 A5：Ascend950 / DAV_3510 / arch35。regbase 实现，不照抄 A2 arch22。**A5 vs A2 差异必 soc 隔离，不碰 A2 功能/原型**。

## 5. 新增范围

无，全对齐 910B/910C 支持范围。

> 实现细节（arch35 内核/tiling 等）见 02 设计，不在本节。

## 6. 附录

### 6.1【A2】mix-type（fp32 gamma/beta）不支持

- A2 不支持 mix-type（fp32 gamma），arch35 亦仅 same-type（已核实 def/kernel/tiling/aclnn 四处，并已删除 tiling 残留 mix 死代码）。A5 对标时排除。

### 6.2【A5】空张量（elemNum=0）已支持

- arch35 已支持空张量（走 tilingKey 1000 empty_tensor 分支）。

### 6.3【A5】非 ascend950 平台不纳入

- 非 ascend950 平台（910b/910_93 由既有 A2 实现负责，本次不动）。
