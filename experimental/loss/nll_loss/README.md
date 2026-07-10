# NLLLoss

## 产品支持情况

| 产品 | 是否支持 |
|:---|:---:|
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>（ascend910b） | √ |
| <term>Ascend 950PR/Ascend 950DT</term> | × |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term> | × |
| <term>Atlas 200I/500 A2 推理产品</term> | × |
| <term>Atlas 推理系列产品</term> | × |
| <term>Atlas 训练系列产品</term> | × |

> 本算子为 `experimental/loss/nll_loss` 实验算子，提供 ascend910b（Atlas A2，arch DAV_2201，Ascend C MemBase）原生 AscendC kernel 实现，仅声明 `AddConfig("ascend910b")`。

## 功能说明

- 接口功能：计算负对数似然损失（Negative Log-Likelihood Loss）值，对标 `torch.nn.functional.nll_loss`。

- 计算公式：逐样本 $n$（记 $t = \text{target}[n]$，$w[t]$ 为存在 weight 时取 weight[t]，否则为 1）：
  - 当 $t = \text{ignoreIndex}$：$l_n = 0$，$w_n = 0$；
  - 否则：$l_n = - w[t] \cdot x_{n,t}$，$w_n = w[t]$。

  $$
  totalWeight = \sum_{n} w_n, \qquad
  y = \begin{cases}
      l_n, & \text{reduction} = \text{none}\ (\text{逐元素输出 } y_n)\\
      \sum_{n} l_n, & \text{reduction} = \text{sum}\\
      \dfrac{\sum_{n} l_n}{totalWeight}, & \text{reduction} = \text{mean}
  \end{cases}
  $$

  边界：`reduction=mean` 且 `totalWeight=0`（全部样本被忽略）时，$y$ 取 0（对齐 torch 的 0/0→nan→0 处理）。

## 参数说明

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
|---|---|---|---|---|
| x（self） | 输入 | 输入张量，shape (N, C) 或 (C)，C 为类别数。 | FLOAT、FLOAT16、BFLOAT16 | ND |
| target | 输入 | 真实标签（类别索引），取值 $[0, C-1]$ 或等于 ignore_index。 | INT32、INT64、UINT8 | ND |
| weight | 输入（可选） | 每个类别的缩放权重，shape (C)，缺省视作全 1；数据类型需与 x 一致。 | FLOAT、FLOAT16、BFLOAT16 | ND |
| reduction | 属性 | 归约方式，`none`/`mean`(默认)/`sum`。 | STRING | - |
| ignore_index | 属性 | 被忽略且不计入损失的目标值，默认 -100。 | INT | - |
| y | 输出 | 损失值。reduction=none 时 shape (N)，否则为标量。 | FLOAT、FLOAT16、BFLOAT16 | ND |
| total_weight | 输出 | 参与计算的权重和，标量。 | FLOAT、FLOAT16、BFLOAT16 | ND |

## 约束说明

- x 支持 1 维 (C) 或 2 维 (N, C)；target 相应为 0 维/1 维；weight 为 1 维 (C)，数据类型必须与 x 一致。
- 支持的芯片：ascend910b（Atlas A2 训练/推理系列产品）。
- 精度：FLOAT16 在 kernel 侧按 FLOAT 精度计算；BFLOAT16 以 FLOAT 累加后写回 BFLOAT16。

## 调用说明

| 调用方式 | 调用样例 | 说明 |
|---|---|---|
| aclnn 调用 | [aclnnNLLLoss](./docs/aclnnNLLLoss.md) | 通过两段式接口 `aclnnNLLLossGetWorkspaceSize` / `aclnnNLLLoss` 调用 NLLLoss 算子，文档内含完整调用示例代码。 |

## 性能

kernel 采用向量化批量 gather（批量 DataCopy target/x 行入 UB + Gather intrinsic 取 `x[n, target[n]]`/`weight[target[n]]` + ReduceSum 归约），并按需申请 workspace。在 ascend910b（910B3）真机、以已部署内置 aclnn `aclnnNLLLoss` 组合实现为基线的端到端 host wall-clock 对比中，代表性用例整体耗时约为基线的 0.52×（geomean），其中大 batch（N≥20000）场景约 0.32–0.58×（约 2–3× 领先）；小 batch（如 N=256）场景耗时被 aclnn 两段式调用固定开销主导，与基线同量级。

## 贡献说明

本算子为 SoC 扩展贡献：已提升算子 `loss/nll_loss` 仅覆盖 ascend950（arch35 SIMT/regbase）。本实验算子以其为语义/接口真值源、以 `torch.nn.functional.nll_loss` 为数值真值源，补齐 ascend910b（arch32/DAV_2201，Ascend C MemBase）原生 AscendC kernel 实现（按 N 维多核切分 + 逐样本 gather + FLOAT 累加 + 跨核 atomic-add 归约）。
