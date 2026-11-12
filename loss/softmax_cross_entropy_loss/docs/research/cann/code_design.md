# SoftmaxCrossEntropyLoss 交付件详细分析

## 算子概述

SoftmaxCrossEntropyLoss 是 CANN 注册的**分类交叉熵损失算子**，op_proto 注释明确标注兼容 ONNX 同名算子：对 scores 做 log_softmax 后按 labels 收取负对数概率得到逐样本损失，支持 weights 每类加权、ignore_index 样本掩蔽、reduction（none/sum/mean）三种归约，双输出 `loss` + `log_prop`（log 概率）。典型用于分类网络训练的 loss 计算与 ONNX 模型导入。注意：本算子的实现源码仓（ops-\*/canndev）未下载，本报告基于 op_proto 注册声明、torchair/op-plugin 适配层代码与 ONNX 官方规范完成力所能及的分析。

## 交付件覆盖总览

| 序号 | 交付件类型 | 状态 | 路径 | 一句话说明 |
|:-----|:-----------|:-----|:-----|:-----------|
| 1 | GEIR 原型 | ✅ | ascend/torchair/third_party/ascend/include/ops/op_proto/inc/nn_norm_ops.h:2232 | REG_OP 注册：2 必选输入 + 1 可选输入 + 2 属性 + 2 输出，标注兼容 ONNX 同名算子（third_party 禁搜区，上游预提取） |
| 2 | OpDef | ❌ | — | 源码仓未下载，无法获取 `*_def.cpp` 参数校验与 AICore 配置 |
| 3 | 信息库 | ❌ | — | 源码仓未下载，无法获取按芯片区分的 dtype/format 配置 |
| 4 | API 接口 | ❌ | — | 源码仓未下载，无 aclnn/l0op 接口（间接证据：同功能的 aclnnCrossEntropyLoss 存在，属另一算子） |
| 5 | Shape 推导 | ❌ | — | 源码仓未下载，无法获取 InferShape/InferDataType 实现 |
| 6 | Tiling | ❌ | — | 源码仓未下载，无法获取 TilingData 定义与切分策略 |
| 7 | Kernel | ❌ | — | 源码仓未下载，无法获取 AscendC/TBE/AICPU 实现（formula.md 因此基于文档公式推导） |
| 8 | 融合 PASS | ❌ | — | 源码仓未下载，无法确认是否存在融合 PASS |
| 9 | 框架注册 | ❌ | — | 源码仓未下载，无法获取 ONNX/TF plugin（op_proto 标注 ONNX 兼容，推测存在映射，未验证） |
| 10 | Torchair | ✅ | ascend/torchair/python/torchair/_ge_concrete_graph/auto_generated_ge_raw_ops.py:52919 | codegen 自动生成的 GE raw op 封装（可拼 GE 图），但无 FX converter 映射 |
| 11 | op-plugin | ⚠ | ascend/op-plugin/（同族参考） | 本体 0 命中无适配；同族 npu_softmax_cross_entropy_with_logits（deprecated）与 npu_cross_entropy_loss（现行）已分析作参考 |

状态：✅ 已找到并分析　❌ 未找到　⚠ 本体未找到，但存在同族/间接信源可作参考分析（本环境中 canndev 未下载，"仅 canndev 旧仓有"情形不存在，⚠ 为本报告扩展含义）

覆盖统计：**✅ 2　⚠ 1　❌ 8**（11 类交付件）

---

## GEIR 原型

### 算子注册信息

| 项目 | 内容 |
|:-----|:-----|
| 注册名 | SoftmaxCrossEntropyLoss |
| 注册位置 | `nn_norm_ops.h:2232`（torchair 捆绑 CANN op_proto 头，上游预提取） |
| 输入 scores | TensorType({DT_DOUBLE, DT_FLOAT16, DT_FLOAT, DT_BFLOAT16})，必选 |
| 输入 labels | TensorType({DT_INT32, DT_INT64})，必选 |
| 输入 weights | TensorType({DT_DOUBLE, DT_FLOAT16, DT_FLOAT, DT_BFLOAT16})，**可选** |
| 属性 ignore_index | Int，默认 0 |
| 属性 reduction | String，默认 "mean" |
| 输出 loss | TensorType({DT_DOUBLE, DT_FLOAT16, DT_FLOAT, DT_BFLOAT16}) |
| 输出 log_prop | TensorType({DT_DOUBLE, DT_FLOAT16, DT_FLOAT, DT_BFLOAT16})（命名 log_prop，语义同 ONNX log_prob） |
| 第三方兼容 | ONNX SoftmaxCrossEntropyLoss（op_proto 注释原文 "Compatible with the ONNX operator SoftmaxCrossEntropyLoss"） |
| 同文件同族算子 | SparseSoftmaxCrossEntropyWithLogits(:71)、SoftmaxCrossEntropyWithLogits(:94) |

### 类型支持矩阵

| dtype 类别 | double | float | float16 | bfloat16 | int32(labels) | int64(labels) |
|:-----------|:------:|:------:|:-------:|:--------:|:-------------:|:-------------:|
| op_proto 声明 | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |

注：op_proto 的 TensorType 仅声明类型集合；**各芯片实际使能的 dtype 组合由信息库（op_host/config）决定，该交付件未下载，芯片维度支持无法确认**。ONNX 规范的类型约束 T ∈ {bfloat16, double, float, float16}、Tind ∈ {int32, int64} 与 op_proto 声明完全一致。

### 与 ONNX 规范的签名差异（设计视角）

| 差异点 | 设计影响 |
|:-------|:---------|
| log_prop 为必选输出（ONNX log_prob 可选） | CANN 侧永远物化 log_softmax 结果，有利于反向复用，但 ONNX 模型仅要求单输出时会多产出一份全尺寸张量 |
| ignore_index 默认 0 | 与 PyTorch CrossEntropyLoss 默认 -100 不同：不显式传参时类别 0 的样本会被掩蔽，迁移时需注意 |
| weights 无 shape 约束声明 | op_proto 层面仅约束 dtype；语义按 ONNX 规范应为 1D 每类权重 [C]，实际校验依赖缺失的 OpDef/Shape 推导层确认 |

关联走读章节：算子声明层：op_proto 注册

## Torchair GE 图模式适配

### 封装设计

raw op 封装 `SoftmaxCrossEntropyLoss()`（auto_generated_ge_raw_ops.py:52925）由 codegen 从 CANN op_proto 聚合头 `all_ops.h` 生成（该文件共生成 1610 个 IR 封装），签名与 REG_OP 一一对应：`(scores, labels, weights, *, ignore_index=0, reduction="mean") -> (loss, log_prop)`。三个设计要点：

| 设计点 | 说明 |
|:-------|:-----|
| 可选输入占位 | weights=None 时以 `op.input.append('')` + `get_invalid_desc()` 填充槽位，GE 侧输入索引与 REG_OP 声明严格对齐 |
| 属性编码 | ignore_index 写 protobuf `.i` 整型字段；reduction 经 `compat_asbytes` 编码写 `.s` 字节字段 |
| 输入类型标注 | `auto_convert_to_tensor` 装饰器将 labels 标注为 `TensorType.TT_INDEX_NUMBER`（索引类张量），scores/weights 为 TT_UNKNOWN |

### 图模式可达性分析

对 `reference/ascend/torchair/`（排除 third_party）全量检索：`SoftmaxCrossEntropyLoss` 仅命中 raw op 文件一处，**无任何 `@register_fx_node_ge_converter` FX converter**。结论：

- 图模式"算子可用"：自定义 converter / GE 建图代码可直接调用 `ge.SoftmaxCrossEntropyLoss(...)` 拼图。
- 图模式"前端不可达"：PyTorch 侧 `cross_entropy_loss` 等 aten 算子不会自动映射到本算子；torchair converter 目录中 binary_cross_entropy 系列均抛 NotImplementedError，交叉熵类 converter 整体缺位。
- 与同族对照：torchair 亦未提供 `ge.SoftmaxCrossEntropyWithLogits` 的 converter，交叉熵损失族在 torchair 图模式下均依赖用户显式拼图或走 aclnn Eager 路径。

关联走读章节：Torchair GE 图模式适配

## op-plugin Eager 适配（同族参考）

### 本体状态

全仓检索 `SoftmaxCrossEntropyLoss` 0 命中：**op-plugin 无本算子 Eager 适配**，torch_npu 用户无法直接调起。Eager 侧的交叉熵需求由两条同族路径承接：

### 同族路径对比（设计视角）

| 维度 | npu_softmax_cross_entropy_with_logits | npu_cross_entropy_loss |
|:-----|:--------------------------------------|:------------------------|
| 实现模式 | aclops（OpCommand 按名调用，最早模式） | opapi-gen_opapi（按 yaml 自动生成，现行模式） |
| 调用算子 | CANN SoftmaxCrossEntropyWithLogits（nn_norm_ops.h:94） | aclnnCrossEntropyLoss / aclnnCrossEntropyLossGrad |
| 生命周期 | deprecated.yaml:78 已废弃 | op_plugin_functions.yaml:7149 exposed: all_version，现行 |
| 功能覆盖 | 无 weights/ignore_index/reduction；输出 loss[N]+backprop[N,C]，反向用 backprop 复算 | weight/reduction/ignore_index(-100)/label_smoothing/zloss 扩展；输出 loss+log_prob+zloss+lse_for_zloss 四元组 |
| 输出形状策略 | host 侧 KernelNpuOutputSize.cpp:1417 推导（loss=[N]） | yaml 声明 size/dtype 推导函数 + python meta（_meta_registrations.py:6644） |

### 架构判断

1. **功能演进主线**：老算子 SoftmaxCrossEntropyWithLogits（无归约，反向靠 backprop 输出）→ SoftmaxCrossEntropyLoss（ONNX 兼容，weights/ignore_index/reduction，log_prop 双输出）→ aclnnCrossEntropyLoss（label_smoothing/zloss 扩展）。本算子处于该演进链的中间形态，Eager 侧实际被 aclnnCrossEntropyLoss 路径承接。
2. **log_prob 输出契约的延续**：`npu_cross_entropy_loss` 同样输出 log_prob（shape=input, dtype=input），与本算子 log_prop 语义一致——双输出（loss + log_softmax）是 CANN 交叉熵族的稳定设计，反向梯度可直接用 log_prob 差分计算。
3. **ignore_index 默认值分歧**：本算子 op_proto 默认 0，npu_cross_entropy_loss 默认 -100（与 PyTorch 对齐）。若基于本算子做 Eager 适配，默认值语义需向 -100 靠拢以免掩蔽合法样本。

关联走读章节：op-plugin Eager 适配（同族算子参考）

## 缺失交付件汇总

以下 8 类交付件因 ops-\*/canndev 源码仓未下载而缺失，仅列出其对设计分析的影响，不生成空章节：

| 交付件 | 缺失导致的设计盲区 |
|:-------|:-------------------|
| OpDef | 无法确认 REQUIRED/OPTIONAL 参数校验、Format 约束、AICore 编译配置（动态 shape/静态编译标志） |
| 信息库 | 无法确认各芯片（ascend910b/950 等）实际使能的 dtype/format 组合 |
| API 接口 | 无法确认 aclnn 两段式接口签名、workspace 管理、SocVersion 分级的 dtype 支持列表 |
| Shape 推导 | 无法确认 loss/log_prop 的 shape 与 dtype 推导边界（N-D 输入、空 tensor 等） |
| Tiling | 无法确认多核切分、UB 切分与 Tiling 场景（Base/FullLoad 等）设计 |
| Kernel | 无法确认 AscendC 实现的计算流水、数值稳定性策略、多 dtype 模板（formula.md 据此降级为文档公式推导） |
| 融合 PASS | 无法确认是否存在交叉熵+并行 logits 的融合优化 |
| 框架注册 | 无法确认 ONNX NodeProto 参数解析映射（op_proto 的 ONNX 兼容注释暗示存在，未验证） |

关联走读章节：缺失链路：GE 编译执行侧
