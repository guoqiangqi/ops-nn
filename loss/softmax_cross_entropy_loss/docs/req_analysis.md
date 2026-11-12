# 目录

- [1 需求背景](#1-需求背景)
- [2 模型分析](#2-模型分析)
  - [2.1 模型场景](#21-模型场景)
  - [2.2 模型分析](#22-模型分析)
  - [2.3 社区演进分析](#23-社区演进分析)
  - [2.4 调用方式建议](#24-调用方式建议)
- [3 竞品分析 - Tensorflow](#3-竞品分析---tensorflow)
  - [3.1 算子基本信息](#31-算子基本信息)
  - [3.2 对外接口（Python API）](#32-对外接口python-api)
  - [3.3 算子声明](#33-算子声明)
  - [3.4 注册、Dispatch 与类型支持](#34-注册dispatch-与类型支持)
  - [3.5 OP 定义与封装](#35-op-定义与封装)
  - [3.6 Kernel 实现](#36-kernel-实现)
  - [3.7 实现评估与优化分析](#37-实现评估与优化分析)
- [4 竞品分析 - PyTorch](#4-竞品分析---pytorch)
  - [4.1 算子基本信息](#41-算子基本信息)
  - [4.2 对外接口（Python API）](#42-对外接口python-api)
  - [4.3 算子声明](#43-算子声明)
  - [4.4 注册、Dispatch 与类型支持](#44-注册dispatch-与类型支持)
  - [4.5 OP 定义与封装](#45-op-定义与封装)
  - [4.6 Kernel 实现](#46-kernel-实现)
  - [4.7 实现评估与优化分析](#47-实现评估与优化分析)
- [5 Cann方案分析](#5-cann方案分析)
  - [5.1 算子概述](#51-算子概述)
  - [5.2 交付件覆盖总览](#52-交付件覆盖总览)
  - [5.3 GEIR 原型](#53-geir-原型)
  - [5.4 Torchair GE 图模式适配](#54-torchair-ge-图模式适配)
  - [5.5 op-plugin Eager 适配（同族参考）](#55-op-plugin-eager-适配同族参考)
  - [5.6 缺失交付件汇总](#56-缺失交付件汇总)
- [6 框架差异对比](#6-框架差异对比)
- [7 客户需求](#7-客户需求)
  - [7.1 网络信息](#71-网络信息)
  - [7.2 运行环境](#72-运行环境)
  - [7.3 调用方式](#73-调用方式)
- [8 需求分析总结](#8-需求分析总结)
  - [8.1 交付件](#81-交付件)
  - [8.2 API接口设计](#82-api接口设计)

---

## 1 需求背景

SoftmaxCrossEntropyLoss 是**分类交叉熵损失算子**：把模型的未归一化输出（scores / logits）与类别索引标签（labels）转换为训练所需的损失值，将"softmax 归一化 + 负对数似然收取"两个数学步骤融合为单一算子，并同时物化 log_softmax 结果（log_prop 输出）。

核心数学定义（逐样本 i，类别维 C，标签 y_i）：

$$l_{i} = -\log \frac{e^{x_{i,y_{i}}}}{\sum_{c=0}^{C-1} e^{x_{i,c}}} = \log \sum_{c=0}^{C-1} e^{x_{i,c}} - x_{i,y_{i}}$$

必要的功能构成：

- **输入**：scores（logits，最后一维为类别维 C）；labels（类别索引，INT32/INT64，取值 [0, C)）；可选 weights（每类权重 [C]，服务类别不均衡场景的损失加权）
- **属性**：reduction（none/mean/sum，默认 mean；mean 的分母必须是非 ignore 的有效元素数）；ignore_index（被掩蔽的标签值，命中的样本不参与损失与归约）
- **输出**：loss（reduction=none 时逐样本向量，否则归约标量）；log_prop（log_softmax(scores)，与 scores 同形）

算子存在的必要性与设计动机：

- **数值稳定是硬性要求**：先算 softmax 再取 log 存在上溢/下溢风险，算子必须内建"减行最大值 + log-sum-exp"形式；FP16/BF16 输入需内部 FP32 累加（主流框架的事实标准）
- **融合消除中间张量**：竞品 PyTorch 以 log_softmax + nll_loss 两算子组合实现，中间 log 概率张量需两次全局访存落盘（大词表场景 [B·S, V] 可达百万行 × 数万列）；融合单算子以 loss + log_prop 双输出省去中间张量往返全局内存
- **反向一体化**：反向梯度 (p − onehot)·d_loss 与前向同访存量级，前向物化的 log_prop 可直接复用于反向差分计算，避免反向重算 softmax

CANN 侧该算子已在 op_proto 注册并声明兼容 ONNX 同名算子，但缺少 aclnn 接口与 op-plugin Eager 适配，torch_npu 用户当前无法直接调起。本次需求按"单算子模式 + PyTorch"补齐交付件。

## 2 模型分析

[research/model_research.md](research/model_research.md)

### 2.1 模型场景

SoftmaxCrossEntropyLoss 在模型中承担**监督训练的目标函数**角色，出现在两大类位置：

- **分类模型头**：ResNet / VGG / EfficientNet / ViT 等视觉模型的全局池化 + 全连接分类头之后，以及 BERT 微调时的句级分类头之后，将 logits 与类别标签转换为标量损失
- **语言模型 LM Head**：BERT 掩码语言模型（MLM）、GPT / LLaMA 等 decoder-only 模型的下一个词预测（next-token prediction）损失，是所有语言模型预训练的核心目标函数

该算子**仅存在于训练图**（前向算损失、反向传梯度），推理部署图中不包含。因此在模型侧的定位是"训练专属算子"，出现频率与所有分类模型 / 语言模型的训练（预训练 + 微调）需求成正比。

竞品接口对应关系：PyTorch `F.cross_entropy`（log_softmax + nll_loss 组合）、TensorFlow `tf.nn.sparse_softmax_cross_entropy_with_logits`、ONNX `SoftmaxCrossEntropyLoss`（opset 13，CANN 算子声明兼容的规范）。

---

### 2.2 模型分析

#### 2.2.1 ResNet-50（视觉分类 CNN 代表）

##### 2.2.1.1 模型结构

```mermaid
%%{init: { 'htmlLabels': true} }%%
graph TB
    A["输入图像 [N,3,224,224]"] --> B["Conv + BN + ReLU + MaxPool"]
    B --> C["残差块 Conv→BN→ReLU→Conv→BN→Add(捷径)→ReLU ×N"]
    C --> D["全局平均池化"]
    D --> E["全连接分类头（1000 类 logits）"]
    E -->|"scores: [N,1000]"| F["SoftmaxCrossEntropyLoss"]
    G["labels: [N]（ImageNet 类别索引）"] --> F
    F --> H["loss（标量，reduction=mean）"]
    F -.->|"log_prob: [N,1000]（可选输出）"| I["训练监控 / 蒸馏"]
```

##### 2.2.1.2 算子输入输出

| 参数 | 类型 | 形状 | 描述 |
|:-----|:-----|:-----|:-----|
| scores | Tensor | [N, 1000] | 全连接层输出 logits（FP32 训练为主，混合精度下为 FP16/BF16），N 为 batch size，类别数 C=1000（ImageNet-1k） |
| labels | Tensor | [N] | 类别索引，取值 [0, C)，INT32/INT64 |
| loss | Tensor | 标量 | reduction='mean' 下的批平均损失（reduction='none' 时为 [N]） |
| log_prob | Tensor | [N, 1000] | log_softmax 结果（可选第二输出） |

##### 2.2.1.3 计算逻辑

- 主干特征经全局平均池化与全连接层得到逐样本 1000 维 logits
- 逐样本计算 softmax 交叉熵：$$l_{i} = -\log \frac{e^{x_{i,y_{i}}}}{\sum_{c=0}^{C-1} e^{x_{i,c}}}$$，等价于数值稳定的 log-sum-exp 形式 $$l_{i} = \log \sum_{c=0}^{C-1} e^{x_{i,c}} - x_{i,y_{i}}$$
- 按 reduction 归约（默认 mean）得到标量损失，供优化器反向传播
- 反向梯度为 $$\frac{\partial l_{i}}{\partial x_{i,c}} = p_{i,c} - \mathbb{1}[c = y_{i}]$$，即 softmax 概率减去标签独热

##### 2.2.1.4 参考信息

| 描述 | 链接 | 来源类型 |
|:-----|:-----|:-----|
| ResNet 论文（Deep Residual Learning for Image Recognition，ILSVRC 2015 分类冠军，最深 152 层，ImageNet 集成 top-5 错误 3.57%） | https://arxiv.org/abs/1512.03385 | arxiv |

#### 2.2.2 BERT（Encoder-only 预训练：MLM + NSP）

##### 2.2.2.1 模型结构

```mermaid
%%{init: { 'htmlLabels': true} }%%
graph TB
    A["输入 token 序列"] --> B["Token + Segment + Position Embedding 求和"]
    B --> C["双向 Self-Attention"]
    C --> D["Add & LayerNorm"]
    D --> E["FFN (GELU)"]
    E --> F["Add & LayerNorm ×L 层"]
    F -->|"T_i 掩码位置隐向量 [B,S,H]"| G["MLM 输出头 → 词表 logits"]
    F -->|"C（[CLS] 隐向量）[B,H]"| H["NSP 输出头 → 2 类 logits"]
    G -->|"scores: [B,S,V]"| I["SoftmaxCrossEntropyLoss（逐 token）"]
    J["labels: [B,S]（非掩码位 = ignore_index）"] --> I
    H -->|"scores: [B,2]"| K["SoftmaxCrossEntropyLoss（二分类）"]
    L["labels: [B]（IsNext / NotNext）"] --> K
```

##### 2.2.2.2 算子输入输出

MLM 任务（V = 30,000，WordPiece 词表，论文原文值）：

| 参数 | 类型 | 形状 | 描述 |
|:-----|:-----|:-----|:-----|
| scores | Tensor | [B, S, V] | MLM 输出头 logits，B 为 batch，S 为序列长度，V 为词表大小 |
| labels | Tensor | [B, S] | 被掩码位置填原始 token id，其余位置填 ignore_index（HuggingFace 实现取 -100） |
| loss | Tensor | 标量 | 仅在掩码位置计算的平均交叉熵 |

NSP 任务：

| 参数 | 类型 | 形状 | 描述 |
|:-----|:-----|:-----|:-----|
| scores | Tensor | [B, 2] | [CLS] 最终隐向量经输出层变换得到的 IsNext / NotNext logits |
| labels | Tensor | [B] | 二分类标签（训练数据 50% 真实下一句 / 50% 随机句） |
| loss | Tensor | 标量 | 二分类交叉熵 |

##### 2.2.2.3 计算逻辑

- 论文原文（§3.1 Task #1）：随机掩码 15% 的 WordPiece token（其中 80% 替换为 [MASK]、10% 替换为随机 token、10% 保持不变），掩码位置的最终隐向量送入"输出 softmax over the vocabulary"，论文明确指出 $$T_{i}$$ "will be used to predict the original token with **cross entropy loss**"
- 论文原文（§3.1 Task #2）：[CLS] 向量 C 用于 NSP 二分类
- 微调阶段（§4.1 GLUE）：句级分类头同样使用标准 softmax 交叉熵，论文表述为 "a standard classification loss with C and W, i.e., log(softmax(CW^T))"
- HuggingFace `ForMaskedLMLoss` 实现（已验证源码）：logits 先上转 FP32，展平为 [B·S, V] 与 [B·S]，再调用 `F.cross_entropy(..., ignore_index=-100)`——通过 ignore_index 屏蔽非掩码位置，实现"仅预测被掩码词"

##### 2.2.2.4 参考信息

| 描述 | 链接 | 来源类型 |
|:-----|:-----|:-----|
| BERT 论文（BERTBASE L=12/H=768/110M，BERTLARGE L=24/H=1024/340M，11 项 NLP 任务 SOTA） | https://arxiv.org/abs/1810.04805 | arxiv |
| HuggingFace 统一损失实现（ForMaskedLMLoss / fixed_cross_entropy） | https://raw.githubusercontent.com/huggingface/transformers/main/src/transformers/loss/loss_utils.py | github |

#### 2.2.3 LLaMA（Decoder-only LM Head 训练损失）

##### 2.2.3.1 模型结构

```mermaid
%%{init: { 'htmlLabels': true} }%%
graph TB
    T["token ids [B,S]"] --> E0["Token Embedding"]
    subgraph Decoder["Decoder Layer ×N"]
        A1["RMSNorm"] --> A2["自注意力 (RoPE)"]
        A2 --> A3["残差相加"]
        A3 --> A4["RMSNorm"]
        A4 --> A5["SwiGLU FFN"]
        A5 --> A6["残差相加"]
    end
    E0 --> Decoder
    Decoder --> N1["最终 RMSNorm"]
    N1 --> LM["lm_head: Linear(H→V, 无 bias, 权重与 Embedding 绑定)"]
    LM -->|"scores(logits): [B,S,V]"| SCEL["SoftmaxCrossEntropyLoss"]
    LB["labels（右移一位的 token ids）[B,S]"] --> SCEL
    SCEL --> LOSS["loss（标量，mean）"]
```

##### 2.2.3.2 算子输入输出

| 参数 | 类型 | 形状 | 描述 |
|:-----|:-----|:-----|:-----|
| scores | Tensor | [B, S, V] | lm_head 输出 logits，V 为 SentencePiece 词表大小（典型数万量级；同代大规模模型如 PaLM 达 256k），S 可达数千 token |
| labels | Tensor | [B, S] | 右移一位的 token id（第 t 位预测第 t+1 个 token），padding 位填 ignore_index（HuggingFace 实现取 -100） |
| loss | Tensor | 标量 | 逐 token 交叉熵均值 |
| log_prob | Tensor | [B, S, V] | log_softmax 结果（可选输出，训练监控/蒸馏用） |

##### 2.2.3.3 计算逻辑

- lm_head 将最终隐状态投影到词表维度：HuggingFace 源码（已验证）`self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)`，且 `_tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}`（输入输出嵌入权重绑定）
- 标签右移（已验证源码）：`labels = nn.functional.pad(labels, (0, 1), value=ignore_index)`，`shift_labels = labels[..., 1:]`，实现"tokens < n 预测 n"
- 损失计算（已验证源码 `ForCausalLMLoss`）：先 `logits.float()` 上转精度避免精度问题，展平为 [B·S, V] 后调用 `F.cross_entropy(logits, shift_labels, ignore_index=-100)`
- 梯度累积场景：HuggingFace `fixed_cross_entropy` 采用 reduction='sum' 后除以有效 token 数 `num_items_in_batch`，而非简单 mean——保证多卡/多步累积下归约语义精确
- LLaMA 论文（摘要已验证）：7B–65B 基座模型在数万亿 token 上以标准语言建模目标训练

##### 2.2.3.4 参考信息

| 描述 | 链接 | 来源类型 |
|:-----|:-----|:-----|
| LLaMA 论文（LLaMA: Open and Efficient Foundation Language Models，7B–65B） | https://arxiv.org/abs/2302.13971 | arxiv |
| HuggingFace LlamaForCausalLM 实现（lm_head / loss_function 调用链） | https://github.com/huggingface/transformers/blob/main/src/transformers/models/llama/modeling_llama.py | github |
| HuggingFace CausalLM 损失实现（ForCausalLMLoss：FP32 上转 + 标签右移 + ignore_index=-100） | https://raw.githubusercontent.com/huggingface/transformers/main/src/transformers/loss/loss_utils.py | github |

---

### 2.3 社区演进分析

围绕"softmax + 交叉熵"这一基础损失，社区在大模型训练工程上形成了明确的优化路线：

```mermaid
%%{init: { 'htmlLabels': true} }%%
graph LR
    A["朴素组合：Softmax → Log → NLL"] --> B["数值稳定融合：max 稳定 + log-sum-exp（log_softmax 与 NLL 融合）"]
    B --> C["大词表 + 张量并行：Megatron VocabParallelCrossEntropy"]
    B --> D["训练稳定性正则：z-loss（PaLM）"]
    B --> E["泛化正则：label smoothing"]
    B --> F["高维扩展：K-dim 逐像素损失（语义分割）"]
```

**数值稳定融合（当前标准形态）**。直接计算 softmax 再取对数存在上溢/下溢风险，所有主流实现均采用 max 减法 + log-sum-exp：Megatron-LM 源码（已验证）先求 `logits_max` 并做跨卡 MAX all-reduce，再计算 `exp(logits - logits_max)`，损失为 `log(sum_exp_logits) - predicted_logit`；HuggingFace 实现统一将 logits 上转 FP32 后调用 `F.cross_entropy`。数值稳定与内部高精度累加已是事实上的硬性要求。

**大词表 + 张量并行（Megatron-LM VocabParallelCrossEntropy，已验证源码）**。LM 训练中 logits [S, B, V] 在 V 达数十万时通信与显存开销巨大。Megatron 方案将词表维 V 按张量并行（TP）秩切分，每卡只持有本地分片 [S, B, V/P]：跨卡仅需对 `logits_max`（MAX）、`predicted_logits` 与 `sum_exp_logits`（SUM）做 [S, B] 级别的 all-reduce，通信量从 O(S·B·V) 降为 O(S·B)；反向梯度 `grad = softmax - onehot` 直接在本地分片上 scatter 计算。同一文件同时提供 fused 与 unfused 两种实现（源码注释引用 `fused_cross_entropy.py`），并支持 label_smoothing。

**z-loss 训练稳定正则（PaLM，论文原文已验证）**。PaLM 540B 训练在标准语言建模损失（无 label smoothing）之外附加辅助损失 $$L_{z} = 10^{-4} \cdot (\log Z)^{2}$$，约束 softmax 归一化项 log(Z) 接近 0 以提升训练稳定性（PaLM 256k 词表、6144 TPU v4 训练）。

**label smoothing 正则**。PyTorch `F.cross_entropy` 提供 `label_smoothing` 参数（目标分布混合均匀分布）；Megatron `vocab_parallel_cross_entropy` 同样支持该参数（源码已验证，公式注释引自 NeMo）；PaLM 则明确不使用 label smoothing。

**高维 K-dim 扩展（语义分割等逐像素分类）**。ONNX 规范（已验证）支持 scores 形状 (N, C, D1, …, Dk) 的高维损失，labels 为 (N, D1, …, Dk)；HuggingFace `ForSemanticSegmentationLoss`（已验证源码）将分割 logits 上采样到标签尺寸后逐像素计算交叉熵，默认 `ignore_index=255` 屏蔽无效像素。

**各框架接口语义对比（均已验证官方文档/源码）**：

| 框架接口 | 关键语义 |
|:---------|:---------|
| PyTorch `F.cross_entropy` | 输入为 unnormalized logits；`ignore_index` 默认 -100；`reduction` 默认 'mean'；支持类别权重 `weight`（[C] 向量，mean 时按加权和归一）、label_smoothing、概率型 target；形状支持 (C)/(N,C)/(N,C,d1..dK) |
| TensorFlow `tf.nn.sparse_softmax_cross_entropy_with_logits` | 内部执行 softmax，要求传入 unscaled logits；labels 必须 int32/int64 且取值 [0, num_classes)（越界 CPU 报错、GPU 返回 NaN）；返回与 labels 同形状的逐样本损失，**无内置 reduction**；支持高维（dim 维为类别维） |
| ONNX `SoftmaxCrossEntropyLoss`（since 13） | function 型算子；scores (N,C) 或 (N,C,D1..Dk)；可选 weights；属性 ignore_index（INT，可选）、reduction（STRING，默认 mean）；输出 output + 可选 log_prob；T ∈ {bfloat16, double, float, float16}，Tind ∈ {int32, int64} |
| HuggingFace transformers | CausalLM/MaskedLM/TokenClassification/分类任务统一走 `F.cross_entropy(ignore_index=-100)`；分割任务 ignore_index=255；logits 上转 FP32；梯度累积场景用 sum + 除以有效样本数 |

---

### 2.4 调用方式建议

面向算子开发决策，模型侧给出的调用画像如下：

- **场景定位**：纯训练算子（预训练 + 微调），推理图不含。性能与精度验收应以训练脚本（PyTorch Eager + autograd、NPU 混合精度训练）为主场景，反向传播与前向同等重要
- **调用模式**：主流为 PyTorch Eager 模式（HuggingFace Trainer / Megatron 训练框架直接调用 `F.cross_entropy` 或等价融合实现）；图模式下 ONNX 将其定义为 function 型算子（可分解为基础算子组合），CANN 侧保持整算子注册可同时服务两类调用
- **典型 dtype**：scores 以 FP16/BF16 为主（混合精度训练），FP32 为数值基准；labels 以 INT64 为主（PyTorch/HuggingFace），INT32 需兼容（ONNX/TF 均支持）；**内部计算建议 FP32**（HuggingFace 与 Megatron 均显式上转，log-sum-exp 对精度敏感）
- **典型 shape**：两大类——2D [N, C]（视觉分类，C≈1000 量级，N 为 batch）与 3D [B, S, V]（语言模型，V 数万~数十万，B·S 展平后可达百万级行）；高维 (N, C, D1..Dk)（分割逐像素分类）为可选扩展。大 V 场景的性能瓶颈在 C/V 维归约带宽与 logits 显存
- **属性语义**：`reduction='mean'` 为默认高频路径，且 mean 的分母必须是"非 ignore 的有效元素数"（PyTorch 语义已验证）；`ignore_index` 高频使用但各框架默认值不一（CANN 0 / PyTorch -100 / HF 分割 255），属性必须支持显式传任意值；`weights` 类别加权为低频可选（长尾分类）
- **输出设计**：loss 主输出必须；`log_prob` 第二输出对齐 ONNX 规范，服务训练监控 / 知识蒸馏场景
- **数值与实现要点**：max 减法 + log-sum-exp 必须内建；反向梯度 $$(p - \text{onehot}) \cdot d_{loss}$$ 与前向同访存量级，需与前向一体优化；社区融合变体（vocab 并行、z-loss）发生在算子外围的分布式训练框架层，单算子语义保持不变

## 3 竞品分析 - Tensorflow

[research/opensource/tensorflow/code_design.md](research/opensource/tensorflow/code_design.md)

### 3.1 算子基本信息

| 项目 | 内容 |
| :--- | :--- |
| 算子名称 | SparseSoftmaxCrossEntropyWithLogits（稀疏主算子）；SoftmaxCrossEntropyWithLogits（稠密对照） |
| Op 注册名（CamelCase） | SparseSoftmaxCrossEntropyWithLogits / SoftmaxCrossEntropyWithLogits |
| Python 接口 | `tf.nn.sparse_softmax_cross_entropy_with_logits`（v1: nn_ops.py:4536；v2: nn_ops.py:4659）；`tf.nn.softmax_cross_entropy_with_logits`（nn_ops.py:4442）/ `_v2`（nn_ops.py:4246） |
| 框架版本/分支 | master（commit 87a97a3655f，源码仓）；运行时 TensorFlow 2.21.0（golden 校验环境） |
| 设备支持 | CPU（Eigen ThreadPool）+ GPU（Eigen GpuDevice/CUB）；GPU 无 double 类型注册 |
| Kernel 路径 | tensorflow/core/kernels/sparse_xent_op.cc（OpKernel+注册）、sparse_xent_op.h（Eigen kernel）、sparse_xent_op_gpu.cu.cc（GPU 特化）；稠密版对应 xent_op.cc / xent_op.h |
| 编程语言 | C++（Eigen 表达式模板，CUDA 由 Eigen 自动生成，仅行最大值走 CUB） |
| 功能描述 | 计算 logits 与稀疏类别标签的 softmax 交叉熵：`loss_i = -log softmax(x_i)[y_i]`，同时输出解析梯度 `backprop = softmax(x) - onehot(y)` |

与 CANN SoftmaxCrossEntropyLoss 的语义映射：`features`↔`scores`、`labels`↔`labels`（INT32/INT64 索引）、`loss`↔`loss`；TF 的 `backprop` 输出为 dL/dlogits，CANN 的 `log_prop` 输出为 log_softmax 概率，二者语义不同但同为前向派生量。TF 无 `ignore_index`/`reduction`/`weights` 属性，reduction 由调用方另行组合。

---

### 3.2 对外接口（Python API）

#### 3.2.1 Python 层接口定义

主接口 `sparse_softmax_cross_entropy_with_logits`（nn_ops.py:4536）：

- 输入：`labels`（`[d_0, ..., d_{r-1}]`，int32/int64，值域 `[0, num_classes)`）、`logits`（`[d_0, ..., d_{r-1}, num_classes]`，float16/float32/float64）
- 输出：与 `labels` 同形、与 `logits` 同 dtype 的逐样本 loss
- 约束：`labels.shape.rank == logits.shape.rank - 1`；logits 不可为标量；非法标签 CPU 报错、GPU 返回 NaN（docstring，nn_ops.py:4570-4573）

#### 3.2.2 功能用例

```python
# 来自 nn_ops.py:4685-4691 的 doctest
logits = tf.constant([[2., -5., .5, -.1],
                      [0., 0., 1.9, 1.4],
                      [-100., 100., -100., -100.]])
labels = tf.constant([0, 3, 1])
tf.nn.sparse_softmax_cross_entropy_with_logits(
    labels=labels, logits=logits).numpy()
# array([0.29750752, 1.1448325 , 0.        ], dtype=float32)
```

#### 3.2.3 输入输出与支持数据类型

| 侧 | 名称 | 形状 | 数据类型 |
| :--- | :--- | :--- | :--- |
| 输入 | features（logits） | [B, C] | half / bfloat16 / float / double（Attr T） |
| 输入 | labels | [B] | int32 / int64（Attr Tlabels，默认 DT_INT64） |
| 输出 | loss | [B] | 同 T |
| 输出 | backprop | [B, C] | 同 T |

Python 层额外类型策略：float16 logits 提升为 float32 计算再转回（nn_ops.py:4599-4600、4629-4632）；v2 接口支持任意 rank（内部展平为 2-D，nn_ops.py:4643-4650）。

---

### 3.3 算子声明

#### 3.3.1 REGISTER_OP 声明

`SparseSoftmaxCrossEntropyWithLogits`（nn_ops.cc:1336-1357）：

- `.Input("features: T")`、`.Input("labels: Tlabels")`
- `.Output("loss: T")`、`.Output("backprop: T")`
- `.Attr("T: {half, bfloat16, float, double}")`、`.Attr("Tlabels: {int32, int64} = DT_INT64")`
- `SetShapeFn`：features 强制 rank 2、labels 强制 rank 1、第 0 维 Merge 校验；输出 loss=[B]、backprop=[B,C]

稠密对照 `SoftmaxCrossEntropyWithLogits`（nn_ops.cc:1304-1334）：labels 类型为 T（one-hot/概率分布），SetShapeFn 额外允许两输入广播对齐（`BroadcastBinaryOpOutputShapeFn`）。

#### 3.3.2 Shape 推导 / 变体与分组

- 稀疏版：静态强约束（2-D/1-D/Merge），无广播语义。
- 稠密版：先尝试 Merge 两个 rank-2 输入，失败后走广播推导，输出 batch 取广播后第 0 维。
- 两算子各自有独立的梯度注册（nn_grad.py:566 / nn_grad.py:591），正向无 `Grad`/`Backprop` 后缀，反向不设独立正向算子。

---

### 3.4 注册、Dispatch 与类型支持

#### 3.4.1 Kernel 注册 / Dispatch 映射

sparse_xent_op.cc:129-152：CPU 8 项（float/double/half/bfloat16 × int32/int64），GPU 8 项（float/half/bfloat16 × int32/int64）；GPU 缺 double。稠密版 xent_op.cc:135-154：CPU 走 `TF_CALL_half/float/double/bfloat16` 宏，GPU 走 `TF_CALL_GPU_NUMBER_TYPES`（含 half/bfloat16/float，无 double）。

#### 3.4.2 注册宏/机制

`REGISTER_KERNEL_BUILDER(Name(...).Device(DEVICE_CPU/GPU).TypeConstraint<T>("T").TypeConstraint<Index>("Tlabels"), SparseSoftmaxXentWithLogitsOp<...>)`——双模板参数（浮点类型 × 索引类型）组合注册，稀疏版手写枚举 16 项，未用 TF_CALL 批量宏。

#### 3.4.3 类型支持（TF_CALL 宏 / 类型矩阵）

| 设备 | 浮点 T | 索引 Tlabels |
| :--- | :--- | :--- |
| CPU | float、double、Eigen::half、bfloat16 | int32、int64 |
| GPU | float、Eigen::half、Eigen::bfloat16 | int32、int64 |

GPU 模板实例化在 sparse_xent_op_gpu.cu.cc:73-83 显式完成（functor + 两个 generator 的 float/half/bfloat16 × int32/int64）。

---

### 3.5 OP 定义与封装

#### 3.5.1 OpKernel 子类结构

`SparseSoftmaxXentWithLogitsOp<Device, T, Index>`（sparse_xent_op.cc:54-112）：构造函数无属性提取；`Compute()` 流程为——形状校验（4 项 OP_REQUIRES）→ GPU 确定性开关检查 → 分配 scratch 临时张量 → `forward_input_or_allocate_output` 规划两个输出 → 空 batch 短路 → CPU 非法标签预检 → 调用 functor。

#### 3.5.2 数据类型转换规则

- Kernel 内不做隐式类型提升，T 与 Tlabels 由模板参数决定；float16 的精度提升仅发生在 Python 封装层（nn_ops.py:4599-4600）。
- `To32Bit(...)`（sparse_xent_op.h:32-41）将 Eigen 张量视图切换为 32 位索引模式，统一 CPU/GPU 表达式编译。

#### 3.5.3 输入输出规格约束

- logits 必须 2-D 且 C≥1；labels 必须 1-D 且与 logits 第 0 维一致（sparse_xent_op.cc:62-79）。
- 空 batch（B=0）合法：直接返回空 loss/backprop（sparse_xent_op.cc:102 短路）。
- 非法标签：CPU `CheckInvalidLabelIndex`（sparse_xent_op.cc:36-51）以 minmax_element 预检并抛 InvalidArgument；GPU 由 generator 中 `FastBoundsCheck` 产生 quiet_NaN（sparse_xent_op.h:74-76、114-116）。
- 内存规划：loss 可复用 labels 输入缓冲、backprop 可复用 logits 输入缓冲（`forward_input_or_allocate_output`，sparse_xent_op.cc:96-100）；scratch [B] 由 `allocate_temp` 分配。

---

### 3.6 Kernel 实现

#### 3.6.1 空 Tensor 处理

`logits.dim_size(0) > 0` 判断（sparse_xent_op.cc:102）：batch 为 0 时跳过 functor，返回空输出；`CheckInvalidLabelIndex` 对空标签直接放行（sparse_xent_op.cc:37）。`num_classes == 0` 被 C≥1 约束拦截。

#### 3.6.2 计算确定性

GPU 路径被标记为非确定（稀疏 softmax 浮点归约顺序不定），`OpDeterminismRequired()` 为真时直接报 Unimplemented（sparse_xent_op.cc:81-89）；Python 层在开启确定性开关时改走 `log_softmax_v2 + gather + where` 组合路径（nn_ops.py:4506-4525），组合路径本身即 GPU 加速且确定。

#### 3.6.3 边界值处理

- 非法标签：CPU 报错 / GPU NaN（上述）。
- 大数值 logits：减行最大值后 `exp(z)` 最大为 exp(0)=1，不溢出；`log(s_i)` 中 s_i ≥ 1 恒成立，无 log(0)。
- NaN/Inf 输入按 IEEE 语义自然传播。

#### 3.6.4 Workspace 内存占用

仅 1 个临时张量 scratch（形状 [B]，dtype 同 T，sparse_xent_op.cc:91-93），充当行最大值与行和两个角色的缓冲；backprop（[B,C]）复用 logits 输入内存作为中间缓冲（z、exp(z)），不额外占用 workspace。

#### 3.6.5 Scalar 输入处理

无标量输入；labels 为向量而非标量（稠密版 SetShapeFn 支持标量广播的边界路径，但 kernel 主体按矩阵处理）。

#### 3.6.6 Tiling 分块 / Launch 配置

无显式 launch 配置：Eigen 表达式模板按设备自动生成 kernel 并选择线程布局；GPU 仅行最大值归约显式走 CUB `ReduceImpl`（sparse_xent_op_gpu.cu.cc:52-54，形状参数 2/rows/cols/1/1 表示 [rows,cols] 矩阵沿最内维归约）。数据划分按行（batch）组织：

```mermaid
%%{init: { 'htmlLabels': true} }%%
graph TD
    A["logits [B, C]<br/>backprop 复用该缓冲"] --> B["scratch[B]<br/>m_i = max_j x_ij"]
    B --> C["z_ij = x_ij - m_i<br/>写入 backprop[B,C]"]
    C --> D["s_i = Σ_j exp(z_ij)<br/>覆盖 scratch"]
    D --> E["loss_i = log(s_i) - z[i,y_i]<br/>输出 loss[B]"]
    C --> F["e_ij = exp(z_ij)<br/>backprop 就地覆盖"]
    F --> G["backprop_ij = e_ij/s_i - 1{j==y_i}"]
```

#### 3.6.7 计算执行步骤

1. `m_i = max_j x_ij`（RowMaxReduction，CPU: Eigen maximum，GPU: CUB Max）
2. `z_ij = x_ij - m_i`（广播减，写 backprop）
3. `s_i = Σ_j exp(z_ij)`（写 scratch）
4. `loss_i = log(s_i) - z_{i,y_i}`（LossGenerator 逐元素 + 沿类归约）
5. `backprop_ij = exp(z_ij)`（就地）
6. `backprop_ij = exp(z_ij)/s_i - 1{j==y_i}`（GradGenerator，即 softmax(x)-onehot(y)）

#### 3.6.8 模板分支与实现

- 设备分支：CPU/GPU 共用 `SparseXentEigenImpl`（sparse_xent_op.h:166-226），仅 `RowMaxReduction` 在 GPU 特化为 CUB（sparse_xent_op_gpu.cu.cc:35-56）。
- 确定性分支：`config.is_op_determinism_enabled()`（nn_ops.py:4506）切换组合路径，kernel 层无分支。
- dtype 分支：单模板覆盖全部浮点类型；float16 精度提升仅在 Python 层。稠密版 `XentEigenImpl`（xent_op.h:51-110）与稀疏版同构，差异仅在 loss 由完整标签分布加权：`loss_i = Σ_j l_ij·(log s_i - z_ij)`，backprop 为 `softmax - l`。

---

### 3.7 实现评估与优化分析

#### 3.7.1 关键优化点（精度/性能/泛化性）

| 类别 | 优化点 | 位置 | 说明 |
| :--- | :--- | :--- | :--- |
| 精度优化 | 减行最大值防 exp 溢出 | sparse_xent_op.h:195-204 | z=x-max，exp 输入 ≤ 0，恒不溢出；s_i≥1 保证 log 安全 |
| 精度优化 | 避免 log(exp())：loss 直接用 log(s)-z | sparse_xent_op.h:174-176、209-214 | 复用 z 中间量，比"先算 softmax 再取 log"少一次大数减法，减小舍入误差 |
| 精度优化 | float16 输入提升 float32 计算 | nn_ops.py:4599-4600 | exp/log 在 fp16 下量化误差大，提升后再降回 |
| 性能优化 | forward 产出解析梯度 backprop | nn_ops.cc:1339-1340 | 反向图零重算，nn_grad.py:602-603 直接乘 grad_loss |
| 性能优化 | in-place 缓冲复用 | sparse_xent_op.cc:96-100 | backprop 复用 logits 缓冲经历 z→exp(z)→梯度三阶段；scratch 两用 |
| 性能优化 | GPU 行最大值走 CUB 归约 | sparse_xent_op_gpu.cu.cc:52-54 | 稀疏版仅此一处特化，其余表达式 Eigen 生成 |
| 泛化性优化 | CPU/GPU 同源 Eigen 实现 | sparse_xent_op.h:163-166 | 一份模板同时服务两设备，降低维护成本 |

#### 3.7.2 NPU 可迁移性评估（4 级分类）

| 优化点 | 等级 | 说明 |
| :--- | :--- | :--- |
| 减最大值 + log-sum 数值稳定策略 | 直接复用 | 纯算法逻辑，与硬件无关 |
| loss_i = log(s)-z_{i,y_i} 合并计算 | 直接复用 | 纯数学等价变形 |
| in-place 缓冲复用（backprop 三阶段） | 适配移植 | 需按 NPU UB/RAM 分配方式重新规划 buffer 生命周期 |
| CUB 行最大值归约 | 适配移植 | 归约语义可用 NPU 归约原语（如 WholeReduce）替换 |
| forward 返回 backprop 供反向复用 | 部分借鉴 | 架构策略；CANN 算子契约输出 log_prop，是否合并梯度输出需按 aclnn 接口定义决策 |
| Eigen 表达式模板自动生成 kernel | GPU特有（编译期技术） | 生成机制不可迁移，但其"行级流水 + 就地变换"的数据流可作 NPU Tiling 参考 |

#### 3.7.3 不足与改进空间

- GPU 不支持 double（注册缺失，稀疏/稠密均无），高精度场景受限。
- 非法标签的 CPU/GPU 行为不一致（报错 vs NaN），跨设备语义有差异；golden 对拍时需按设备区分。
- GPU 非确定性需要 Python 组合路径兜底，增加了 API 层分支复杂度。
- 稀疏版不支持 batch>2 维的原生 kernel（高维由 Python reshape 降维），多次内存拷贝可优化。

## 4 竞品分析 - PyTorch

[research/opensource/pytorch/code_design.md](research/opensource/pytorch/code_design.md)

### 4.1 算子基本信息

| 项目 | 内容 |
| :--- | :--- |
| 算子名称 | cross_entropy_loss（aten 组合算子，snake_case） |
| Python 接口 | `torch.nn.functional.cross_entropy`（torch/nn/functional.py:3508） |
| 框架版本/分支 | master（commit b8d63894，源码仓）；运行时 torch 2.10.0+cpu（golden 校验环境） |
| 设备支持 | 全后端（CompositeImplicitAutograd 组合分解；子算子 log_softmax/nll_loss 各自 dispatch CPU/CUDA/MTIA/MPS/XPU 等） |
| Kernel 路径 | 组合入口 aten/src/ATen/native/LossNLL.cpp:632；子算子 CUDA：cuda/SoftMax.cu、cuda/PersistentSoftmax.cuh、cuda/Loss.cu、cuda/NLLLoss2d.cu；CPU：cpu/SoftMaxKernel.cpp、cpu/LogSoftmaxKernelImpl.h、LossNLL.cpp |
| 编程语言 | C++ / CUDA（`__global__` kernel）、CPU 向量化（at::vec） |
| 功能描述 | 计算 logits 与目标（类别索引或类别概率）的交叉熵损失：内部组合 `log_softmax`（数值稳定）与 `nll_loss`（加权负对数似然），支持 weight/ignore_index/reduction/label_smoothing 四个参数 |

与 CANN SoftmaxCrossEntropyLoss 的语义映射：`self`↔`scores`、`target`↔`labels`（INT64/INT32 索引）、`weight`↔`weights`、`ignore_index`↔`ignore_index`、`reduction`↔`reduction`、`loss`↔`loss`；PyTorch 不单独输出 log_softmax 中间结果（CANN 的 `log_prop` 输出在 PyTorch 中是内部子算子 `log_softmax` 的输出）。

---

### 4.2 对外接口（Python API）

#### 4.2.1 Python 层接口定义

`F.cross_entropy(input, target, weight=None, size_average=None, ignore_index=-100, reduce=None, reduction="mean", label_smoothing=0.0)`（functional.py:3508-3517）。支持 torch_function 协议分发（functional.py:3576-3588）。

#### 4.2.2 功能用例

```python
# 来自 functional.py:3564-3567 的 doctest
>>> input = torch.randn(3, 5, requires_grad=True)
>>> target = torch.randint(5, (3,), dtype=torch.int64)
>>> loss = F.cross_entropy(input, target)
>>> loss.backward()

# 概率软标签（functional.py:3571-3573）
>>> input = torch.randn(3, 5, requires_grad=True)
>>> target = torch.randn(3, 5).softmax(dim=1)
>>> loss = F.cross_entropy(input, target)
```

#### 4.2.3 输入输出与支持数据类型

| 侧 | 名称 | 形状 | 数据类型 |
| :--- | :--- | :--- | :--- |
| 输入 | input（self） | (C) / (N,C) / (N,C,d₁,...,d_K) | float32/float64（索引目标）；float16/bfloat16 仅 CUDA 子算子路径 |
| 输入 | target | () / (N) / (N,d₁,...,d_K)（索引）或同 input（概率） | int64（索引；CPU nll 额外允许 uint8）；float（概率目标） |
| 输入 | weight（可选） | (C,) | 同 input |
| 属性 | reduction | — | none=0 / mean=1 / sum=2（枚举），默认 mean |
| 属性 | ignore_index | — | SymInt，默认 -100；仅索引目标有效 |
| 属性 | label_smoothing | — | float ∈ [0,1]，默认 0.0 |
| 输出 | loss | 标量（mean/sum）或逐样本形状 | 同 input |

---

### 4.3 算子声明

#### 4.3.1 native_functions.yaml func 行

`cross_entropy_loss(Tensor self, Tensor target, Tensor? weight=None, int reduction=Mean, SymInt ignore_index=-100, float label_smoothing=0.0) -> Tensor`（native_functions.yaml:9445），`python_module: nn`。

#### 4.3.2 Shape 推导 / 变体与分组

- 无独立 SetShapeFn/Meta：输出形状由组合子算子决定（nll_loss Meta：reduction=none 且 2D → [batch]，否则标量，LossNLL.cpp:81-86；4D → [N,H,W] 或标量）。
- 变体与分组：`cross_entropy_loss`（组合入口）→ 分解为 `log_softmax.int`（:3712，function/method 变体）→ `_log_softmax`（:3720，structured_delegate）→ `_log_softmax.out`（:3724，structured，真 kernel）；`nll_loss`（:11899）→ `nll_loss_forward.output`（:11904，structured，双输出 output+total_weight）；反向 `nll_loss_backward.grad_input`（:11917）、`_log_softmax_backward_data.out`（:3736）。高维由 `nll_loss_nd_symint`（LossNLL.cpp:678）view 成 4D 走 `nll_loss2d` 家族。
- 正反向判定：`cross_entropy_loss` 无 `_backward` 后缀，为正向；`nll_loss_backward`/`_log_softmax_backward_data` 为反向独立算子（本报告仅作链路说明）。

---

### 4.4 注册、Dispatch 与类型支持

#### 4.4.1 Kernel 注册 / Dispatch 映射

| 子算子 | 声明位置 | CUDA 目标 | CPU 目标 |
| :--- | :--- | :--- | :--- |
| _log_softmax.out | native_functions.yaml:3724-3731 | log_softmax_cuda_out（SoftMax.cu:1435） | log_softmax_cpu_out（SoftMax.cpp:330） |
| nll_loss_forward.output | native_functions.yaml:11904-11911 | nll_loss_forward_out_cuda（Loss.cu） | nll_loss_forward_out_cpu（LossNLL.cpp:463） |
| nll_loss_backward.grad_input | native_functions.yaml:11917-11925 | nll_loss_backward_out_cuda（Loss.cu:435） | nll_loss_backward_out_cpu（LossNLL.cpp:476） |
| nll_loss2d_forward | native_functions.yaml（nll_loss2d 家族） | nll_loss2d_forward_out_cuda（NLLLoss2d.cu:238） | LossNLL.cpp / NLLLoss2d.cpp |

`cross_entropy_loss` 自身 dispatch 仅一行 `CompositeImplicitAutograd: cross_entropy_loss_symint`（native_functions.yaml:9447-9448），无设备 kernel。

#### 4.4.2 注册宏/机制

组合层为 CompositeImplicitAutograd（自动微分公式由分解链路隐式生成，无手写 derivative）。kernel 层：`AT_DISPATCH_FLOATING_TYPES_AND2(Half, BFloat16)`（SoftMax.cu:1120、Loss.cu:307/354/379）分发浮点类型；`AT_DISPATCH_NLL_LOSS_INDEX_TYPES`（Loss.cu:152-155）分发标签索引类型（Byte/Long）。structured kernel 机制：`structured_delegate` + `TORCH_META_FUNC` + `TORCH_IMPL_FUNC` 三段式。

#### 4.4.3 类型支持（AT_DISPATCH 宏 / 类型矩阵）

| 路径 | 浮点类型（AT_DISPATCH_FLOATING_TYPES_AND2） | 索引类型 |
| :--- | :--- | :--- |
| log_softmax CUDA/CPU | float、double、half、bfloat16 | — |
| nll_loss CUDA | float、double、half、bfloat16 | uint8、int64（AT_DISPATCH_NLL_LOSS_INDEX_TYPES） |
| nll_loss CPU | float、double、half、bfloat16 | uint8、int64 |
| cross_entropy Python（索引目标） | float32/float64 稳定支持；fp16/bf16 依赖子算子路径 | int64（uint8 仅 CPU nll 内部） |

累加精度：CUDA kernel 使用 `acc_type<scalar_t, true>`（half/bfloat16 → float，SoftMax.cu:1121、Loss.cu:389）；CPU log_softmax 使用 `acc_type<scalar_t, false>`（LogSoftmaxKernelImpl.h:25 经 vec::map_reduce_all）。

---

### 4.5 OP 定义与封装

#### 4.5.1 Meta 函数（TORCH_META_FUNC）

`TORCH_META_FUNC(nll_loss_forward)`（LossNLL.cpp:37-89）：输入约束 1D/2D、target ≤1D 且 Long/Byte、batch 维一致、weight 为 [C]；输出推导——`reduction==None && n_dims==2` → output=[batch]，否则标量；total_weight 恒标量。`_log_softmax` 的 Meta（SoftMax.cpp 区域）推导输出与输入同 shape、half_to_float 时 dtype 提升为 float（SoftMax.cu:1214 使用 accscalar_t 输出指针）。

#### 4.5.2 数据类型转换规则

- 组合层强制 `at::log_softmax(self, class_dim, self.scalar_type())`（LossNLL.cpp:660）：log_softmax 在输入 dtype 下计算（kernel 内部以 accscalar_t 累加）。
- 概率目标路径 target 直接为浮点；索引目标必须 int64（TORCH_CHECK，LossNLL.cpp:50-53）。
- half_to_float 标志（`_log_softmax` 第三参）仅 CUDA 支持半精度→float 输出转换；CPU 显式 TORCH_CHECK 拒绝（SoftMax.cpp:335-337）。

#### 4.5.3 输入输出规格约束

- class_dim 固定：1-D 输入取 dim 0，否则 dim 1（LossNLL.cpp:658、504、573）；与 TF"最后一维"约定不同，NCHW 布局下无需转置。
- ignore_index 仅对索引目标有效（概率目标 TORCH_CHECK ignore_index<0，LossNLL.cpp:644）。
- 空 batch：nll_loss mean → NaN、sum → 0（LossNLL.cpp:218-229；CUDA 同语义 Loss.cu:340-351）。
- 标签越界：CPU TORCH_CHECK_INDEX 报错（LossNLL.cpp:200-204）；CUDA 设备侧 `CUDA_KERNEL_ASSERT`（Loss.cu:157-162）。

---

### 4.6 Kernel 实现

#### 4.6.1 空 Tensor 处理

- log_softmax：`input.numel()==0` 直接返回（SoftMax.cpp:339-341）；CUDA host_softmax `input.numel() > 0` 才进入分派（SoftMax.cu:1108）。
- nll_loss：reduction=none 且 batch=0 时 CUDA 提前 return 避免 0-block launch（Loss.cu:301-305）；归约分支空 target → mean 填 NaN / sum 填 0（LossNLL.cpp:218-229）。
- nll_loss_nd 空输入 view 兜底（LossNLL.cpp:735-744，`view({n, c, 0, 0})`）。

#### 4.6.2 计算确定性

nll_loss2d 归约 kernel 使用 `gpuAtomicAdd`（NLLLoss2d.cu:124-125），浮点原子加顺序不定 → `alertNotDeterministic`（NLLLoss2d.cu:249）。nll_loss 2D 归约为单 block 树归约（确定性）；log_softmax warp/block 归约模式固定（确定性）。

#### 4.6.3 边界值处理

- ignore_index 命中：loss 置 0、不计入 total_weight（Loss.cu:175-178、243；LossNLL.cpp:195-198、254-257）。
- mean 分母为 0（全部忽略或 weight 全 0）：1-D CUDA kernel 输出 NaN（Loss.cu:206-208）；2D kernel `sh_inputs[0]/acc_weight[0]` 按 IEEE 语义得 NaN/inf。
- warp kernel 越界槽位填 -inf（PersistentSoftmax.cuh:116），保证 max/exp 语义。
- softmax 全掩码时输出 NaN（PersistentSoftmax.cuh:208-209，`sum==0` 分支）。

#### 4.6.4 Workspace 内存占用

- log_softmax CUDA：warp 路径无额外显存（寄存器驻留）；block 路径共享内存 = `block.x/warp_size × sizeof(accscalar_t)`（归约槽）或 `dim_size×sizeof(scalar_t)+归约槽`（Smem 版，SoftMax.cu:1149、1202）；分批 chunk 上限 2^30 样本（SoftMax.cu:1127）。
- nll_loss CUDA 2D 归约：动态共享内存 `2 × nthreads × sizeof(accscalar_t)`（Loss.cu:394，loss 与 weight 两组部分和）。
- nll_loss 输出 total_weight 标量张量（反向归一化分母复用，structured 第二输出）。
- CPU log_softmax：chunk 化临时缓冲（max_input_arr + tmp_sum_scalar，LogSoftmaxKernelImpl.h:58-59），chunk 大小按 L1D 友好公式（LogSoftmaxKernelImpl.h:33-42）。

#### 4.6.5 Scalar 输入处理

reduction 为标量枚举、ignore_index/label_smoothing 为标量属性，随 kernel 参数直传（如 Loss.cu:172-176、187-195），无 Scalar 张量输入。

#### 4.6.6 Tiling 分块 / Launch 配置

```mermaid
%%{init: { 'htmlLabels': true} }%%
graph TD
    A["log_softmax：按行分块<br/>C≤2048 且 ≤8KB：warp kernel（每 warp 1-2 样本）<br/>C>2048：每 block 1 样本<br/>Reg 版（reg_cnt 1-9）/ Smem 版 / 通用版"] --> B["归约两遍：blockMax → blockSum<br/>ILP=float4/sizeof(scalar_t) 向量化"]
    C["nll_loss 2D：单 block nthreads=clamp(2^round(log2(N/16)), 32, 1024)<br/>线程 strided 累加 → 树形归约"] --> D["no_reduce：GET_BLOCKS×CUDA_NUM_THREADS<br/>grid-stride 一线程一样本"]
    E["nll_loss2d：blocks_per_sample×CUDA_NUM_THREADS<br/>跨 block atomicAdd 汇总"] --> F["size_average 收尾 kernel：out /= total_weight"]
```

关键阈值常量：warp 路径上限 `dim_size<=2048 && dim_size*sizeof(scalar_t)<=8192`（SoftMax.cu:1125）；Reg 版寄存器档上限 `potential_reg_cnt < 10`（SoftMax.cu:1159）；nll 线程数公式（Loss.cu:147-149）；chunk 上限 `1<<30`（SoftMax.cu:1127）。

#### 4.6.7 计算执行步骤（索引目标默认路径）

1. `logp = log_softmax(x, class_dim)`：每行 `m=max_j x`、`s=Σ exp(x-m)`、`logp = x - m - log(s)`（warp：PersistentSoftmax.cuh:151-207；block：SoftMax.cu:776-787 + LogSoftMaxForwardEpilogue:44-46）
2. 逐样本 `loss_i = -w[y_i] · logp[i, y_i]`，`y_i==ignore_index → 0`（Loss.cu:173-183）
3. 归约：none → [N]；sum → Σloss_i；mean → Σloss_i / total_weight（无权：非忽略样本数；有权：Σw[y_i]，Loss.cu:262-269）

#### 4.6.8 模板分支与实现

| 分支 | 触发条件 | 实现 |
| :--- | :--- | :--- |
| 概率目标 | `self.sizes()==target.sizes()`（LossNLL.cpp:640） | cross_entropy_loss_prob_target（:498）：`-(logp·l).sum(class_dim)` 及其 mean/sum 归约 |
| 标签平滑 | `label_smoothing>0`（LossNLL.cpp:650） | cross_entropy_loss_label_smoothing（:566）：`(1-ε)·nll + (ε/C)·smooth_loss`，smooth_loss=-Σ_c logp（加权变体 :587），ignore 掩码 :592-593 |
| 索引目标（默认） | 其余（LossNLL.cpp:657） | log_softmax + nll_loss_nd 组合（:658-664） |
| nll 维度分支 | dim 1/2、4、3/≥5（LossNLL.cpp:714-751） | nll_loss / nll_loss2d / view 后 nll_loss2d |
| log_softmax CUDA 档位 | C≤2048 且 ≤8KB；reg_cnt<10；can_use_smem；兜底 | softmax_warp_forward / cunn_SoftMaxForwardReg / Smem / cunn_SoftMaxForward（SoftMax.cu:1125-1208） |

---

### 4.7 实现评估与优化分析

#### 4.7.1 关键优化点（精度/性能/泛化性）

| 类别 | 优化点 | 位置 | 说明 |
| :--- | :--- | :--- | :--- |
| 精度优化 | 减最大值防 exp 溢出 | PersistentSoftmax.cuh:151-165、SoftMax.cu:776-783 | 与 TF 同策略；exp 输入 ≤0 |
| 精度优化 | logp = x - m - log(s) 单次 log | LogSoftMaxForwardEpilogue（SoftMax.cu:40-50） | log(sum) 预计算一次，逐元素只做加减 |
| 精度优化 | accscalar_t 高精度累加 | SoftMax.cu:1121、Loss.cu:389 | half/bf16 用 float 累加归约和 |
| 精度优化 | CPU 减法顺序注释保护 | LogSoftmaxKernelImpl.h:93-104 | 先减 max 再减 logsum，避免大数吃小数（issue #11752） |
| 精度优化 | CPU 8 级级联求和 | LossNLL.cpp:240-286 | 降低长 batch 顺序累加舍入误差 |
| 性能优化 | 小 C 走 warp 纯 shuffle kernel | SoftMax.cu:1125-1134、PersistentSoftmax.cuh:39-58 | 无共享内存、无 syncthreads，C≤2048 免全局内存二遍读 |
| 性能优化 | 四档 kernel 自适应分派 | SoftMax.cu:1125-1208 | warp→寄存器→共享内存→通用，按 C 与对齐性选择 |
| 性能优化 | ILP 向量化 + 16B 对齐处理 | SoftMax.cu:739-773、789-793 | float4 向量化读写，未对齐首部标量补偿 |
| 性能优化 | grid-stride 一线程一样本 | Loss.cu:173 | no_reduce 场景零冗余 |
| 性能优化 | nll 线程数自适应 | Loss.cu:147-149 | 保证每线程 ≥16 样本摊薄 launch 开销 |
| 泛化性优化 | 组合算子架构 | native_functions.yaml:9447 | 一份组合逻辑覆盖全后端，新后端只需实现子算子 |
| 泛化性优化 | label_smoothing/概率目标扩展 | LossNLL.cpp:498/566 | 组合层加分支即可扩展语义，不动 kernel |

#### 4.7.2 NPU 可迁移性评估（4 级分类）

| 优化点 | 等级 | 说明 |
| :--- | :--- | :--- |
| log_softmax 数值稳定策略（max 减 + logsum） | 直接复用 | 纯算法逻辑 |
| nll_loss 语义（gather + 加权 + ignore + 三归约） | 直接复用 | 索引聚合逻辑与硬件无关，可用 Gather/归约原语表达 |
| warp shuffle 归约 | 适配移植 | 对应 NPU Vector 归约指令/WholeReduce |
| 四档 kernel 按 C 自适应分派 | 部分借鉴 | 分档思想可参考（UB 容量/寄存器约束不同），阈值需重标定 |
| ILP 向量化 + 对齐补偿 | 适配移植 | NPU DataCopy 32B 对齐语义下需重写对齐策略 |
| gpuAtomicAdd 跨 block 归约 | 适配移植 | NPU 有 atomic 语义，但大规模 nll_loss2d 建议 SinglePass 归约重设计 |
| CompositeImplicitAutograd 组合架构 | 部分借鉴 | CANN 单算子（含 log_prop 输出）为融合边界，宜单 kernel 融合实现 log_softmax+nll，减少中间张量落盘 |

#### 4.7.3 不足与改进空间

- 组合路径产生中间张量 logp [N,C] 落盘（log_softmax 输出再被 nll 读取），融合成单 kernel 可省一半全局内存流量——正是 CANN SoftmaxCrossEntropyLoss 单算子（loss+log_prop 双输出）的优化动机。
- CPU nll_loss 归约以 scalar_t（可能为 half）累加（LossNLL.cpp:249-251），半精度长 batch 精度弱于 CUDA 的 accscalar_t 路径。
- fp16/bf16 依赖子算子路径，CPU log_softmax 拒绝 half_to_float（SoftMax.cpp:335-337），能力不对齐。
- ignore_index 对概率目标不支持（LossNLL.cpp:644），语义与索引目标不对称。

## 5 Cann方案分析

[research/cann/code_design.md](research/cann/code_design.md)

### 5.1 算子概述

SoftmaxCrossEntropyLoss 是 CANN 注册的**分类交叉熵损失算子**，op_proto 注释明确标注兼容 ONNX 同名算子：对 scores 做 log_softmax 后按 labels 收取负对数概率得到逐样本损失，支持 weights 每类加权、ignore_index 样本掩蔽、reduction（none/sum/mean）三种归约，双输出 `loss` + `log_prop`（log 概率）。典型用于分类网络训练的 loss 计算与 ONNX 模型导入。注意：本算子的实现源码仓（ops-\*/canndev）未下载，本报告基于 op_proto 注册声明、torchair/op-plugin 适配层代码与 ONNX 官方规范完成力所能及的分析。

### 5.2 交付件覆盖总览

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

### 5.3 GEIR 原型

#### 5.3.1 算子注册信息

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

#### 5.3.2 类型支持矩阵

| dtype 类别 | double | float | float16 | bfloat16 | int32(labels) | int64(labels) |
|:-----------|:------:|:------:|:-------:|:--------:|:-------------:|:-------------:|
| op_proto 声明 | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |

注：op_proto 的 TensorType 仅声明类型集合；**各芯片实际使能的 dtype 组合由信息库（op_host/config）决定，该交付件未下载，芯片维度支持无法确认**。ONNX 规范的类型约束 T ∈ {bfloat16, double, float, float16}、Tind ∈ {int32, int64} 与 op_proto 声明完全一致。

#### 5.3.3 与 ONNX 规范的签名差异（设计视角）

| 差异点 | 设计影响 |
|:-------|:---------|
| log_prop 为必选输出（ONNX log_prob 可选） | CANN 侧永远物化 log_softmax 结果，有利于反向复用，但 ONNX 模型仅要求单输出时会多产出一份全尺寸张量 |
| ignore_index 默认 0 | 与 PyTorch CrossEntropyLoss 默认 -100 不同：不显式传参时类别 0 的样本会被掩蔽，迁移时需注意 |
| weights 无 shape 约束声明 | op_proto 层面仅约束 dtype；语义按 ONNX 规范应为 1D 每类权重 [C]，实际校验依赖缺失的 OpDef/Shape 推导层确认 |

关联走读章节：算子声明层：op_proto 注册

### 5.4 Torchair GE 图模式适配

#### 5.4.1 封装设计

raw op 封装 `SoftmaxCrossEntropyLoss()`（auto_generated_ge_raw_ops.py:52925）由 codegen 从 CANN op_proto 聚合头 `all_ops.h` 生成（该文件共生成 1610 个 IR 封装），签名与 REG_OP 一一对应：`(scores, labels, weights, *, ignore_index=0, reduction="mean") -> (loss, log_prop)`。三个设计要点：

| 设计点 | 说明 |
|:-------|:-----|
| 可选输入占位 | weights=None 时以 `op.input.append('')` + `get_invalid_desc()` 填充槽位，GE 侧输入索引与 REG_OP 声明严格对齐 |
| 属性编码 | ignore_index 写 protobuf `.i` 整型字段；reduction 经 `compat_asbytes` 编码写 `.s` 字节字段 |
| 输入类型标注 | `auto_convert_to_tensor` 装饰器将 labels 标注为 `TensorType.TT_INDEX_NUMBER`（索引类张量），scores/weights 为 TT_UNKNOWN |

#### 5.4.2 图模式可达性分析

对 `reference/ascend/torchair/`（排除 third_party）全量检索：`SoftmaxCrossEntropyLoss` 仅命中 raw op 文件一处，**无任何 `@register_fx_node_ge_converter` FX converter**。结论：

- 图模式"算子可用"：自定义 converter / GE 建图代码可直接调用 `ge.SoftmaxCrossEntropyLoss(...)` 拼图。
- 图模式"前端不可达"：PyTorch 侧 `cross_entropy_loss` 等 aten 算子不会自动映射到本算子；torchair converter 目录中 binary_cross_entropy 系列均抛 NotImplementedError，交叉熵类 converter 整体缺位。
- 与同族对照：torchair 亦未提供 `ge.SoftmaxCrossEntropyWithLogits` 的 converter，交叉熵损失族在 torchair 图模式下均依赖用户显式拼图或走 aclnn Eager 路径。

关联走读章节：Torchair GE 图模式适配

### 5.5 op-plugin Eager 适配（同族参考）

#### 5.5.1 本体状态

全仓检索 `SoftmaxCrossEntropyLoss` 0 命中：**op-plugin 无本算子 Eager 适配**，torch_npu 用户无法直接调起。Eager 侧的交叉熵需求由两条同族路径承接：

#### 5.5.2 同族路径对比（设计视角）

| 维度 | npu_softmax_cross_entropy_with_logits | npu_cross_entropy_loss |
|:-----|:--------------------------------------|:------------------------|
| 实现模式 | aclops（OpCommand 按名调用，最早模式） | opapi-gen_opapi（按 yaml 自动生成，现行模式） |
| 调用算子 | CANN SoftmaxCrossEntropyWithLogits（nn_norm_ops.h:94） | aclnnCrossEntropyLoss / aclnnCrossEntropyLossGrad |
| 生命周期 | deprecated.yaml:78 已废弃 | op_plugin_functions.yaml:7149 exposed: all_version，现行 |
| 功能覆盖 | 无 weights/ignore_index/reduction；输出 loss[N]+backprop[N,C]，反向用 backprop 复算 | weight/reduction/ignore_index(-100)/label_smoothing/zloss 扩展；输出 loss+log_prob+zloss+lse_for_zloss 四元组 |
| 输出形状策略 | host 侧 KernelNpuOutputSize.cpp:1417 推导（loss=[N]） | yaml 声明 size/dtype 推导函数 + python meta（_meta_registrations.py:6644） |

#### 5.5.3 架构判断

1. **功能演进主线**：老算子 SoftmaxCrossEntropyWithLogits（无归约，反向靠 backprop 输出）→ SoftmaxCrossEntropyLoss（ONNX 兼容，weights/ignore_index/reduction，log_prop 双输出）→ aclnnCrossEntropyLoss（label_smoothing/zloss 扩展）。本算子处于该演进链的中间形态，Eager 侧实际被 aclnnCrossEntropyLoss 路径承接。
2. **log_prob 输出契约的延续**：`npu_cross_entropy_loss` 同样输出 log_prob（shape=input, dtype=input），与本算子 log_prop 语义一致——双输出（loss + log_softmax）是 CANN 交叉熵族的稳定设计，反向梯度可直接用 log_prob 差分计算。
3. **ignore_index 默认值分歧**：本算子 op_proto 默认 0，npu_cross_entropy_loss 默认 -100（与 PyTorch 对齐）。若基于本算子做 Eager 适配，默认值语义需向 -100 靠拢以免掩蔽合法样本。

关联走读章节：op-plugin Eager 适配（同族算子参考）

### 5.6 缺失交付件汇总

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

## 6 框架差异对比

基于 CANN / TensorFlow / PyTorch 三方分析结果（research/ 下三个 code_design.md），差异汇总如下：

| 对比项 | CANN（SoftmaxCrossEntropyLoss） | TensorFlow（SparseSoftmaxCrossEntropyWithLogits） | PyTorch（cross_entropy_loss） |
|:-------|:-------------------------------|:------------------------------------------------|:------------------------------|
| 算子名 | SoftmaxCrossEntropyLoss（op_proto 注册，兼容 ONNX） | SparseSoftmaxCrossEntropyWithLogits（稠密对照：SoftmaxCrossEntropyWithLogits） | cross_entropy_loss（aten 组合算子，接口 F.cross_entropy） |
| 核心公式 | loss_i = log Σ_c exp(x_ic) − x_i,y_i（log_softmax + NLL 融合）；log_prop = log_softmax(scores) | loss_i = log(s_i) − z_i,y_i；backprop = softmax(x) − onehot(y)（前向直接产出解析梯度） | 组合实现：logp = x − m − log(Σexp(x−m))；loss_i = −w[y_i]·logp[i,y_i]，none/sum/mean 三归约 |
| 数值稳定性 | 语义要求内建（kernel 缺失未验证；golden 以减最大值 + log-sum-exp 实现） | 减行最大值：exp 输入 ≤0 恒不溢出，s_i ≥ 1 无 log(0) | 减最大值 + accscalar_t（half/bf16→float）累加 + warp 越界槽位填 -inf |
| 类型支持 | scores：fp16/fp32/fp64/bf16；labels：int32/int64（op_proto 声明，芯片实际使能待信息库确认） | T：half/bf16/float/double；Tlabels：int32/int64；GPU 无 double；fp16 在 Python 层上转 fp32 计算 | 索引目标 fp32/fp64 稳定（fp16/bf16 依赖 CUDA 子算子路径）；target int64（uint8 仅 CPU nll 内部）；另支持概率软标签（float target） |
| 参数差异 | weights 可选输入 + ignore_index（默认 0）+ reduction（默认 mean）+ 双输出 loss/log_prop | 无 weights/ignore_index/reduction（归约由调用方组合）；双输出 loss/backprop | weight[C] + ignore_index（默认 -100）+ reduction（默认 mean）+ label_smoothing；单输出 loss |
| 计算精度 | op_proto 无内建声明；模型侧要求内部 FP32 累加（竞品事实标准） | fp16 在 Python 层提升 fp32 计算 | kernel 内 acc_type（half/bf16→float）累加；CPU nll 以 scalar_t 累加，半精度长 batch 弱于 CUDA |
| 算法实现 | 未获取（源码仓缺失）；同族现行路径 npu_cross_entropy_loss → aclnnCrossEntropyLoss（含 label_smoothing/zloss 扩展） | CPU/GPU 同源 Eigen 表达式模板；GPU 仅行最大值特化为 CUB；forward 产出解析梯度反向零重算 | CompositeImplicitAutograd 组合分解为 log_softmax + nll_loss；log_softmax 四档 kernel（warp/Reg/Smem/通用）自适应分派 |
| workspace 使用 | 未获取（源码仓缺失） | 1 个 scratch[B] 临时张量两用（行 max → 行和）；loss/backprop in-place 复用输入缓冲 | warp 路径寄存器驻留零额外显存；block 路径共享内存；nll 2D 动态共享内存 2×nthreads×accscalar_t；组合路径 logp[N,C] 中间张量落盘 |

关键差异要点：

- **算子边界划分**：TF"前向带梯度"（loss + backprop）、PyTorch"前向只出 loss、反向独立成算子"、CANN"loss + log_prop 双输出"是三种契约形态。CANN 形态与 PyTorch 组合路径相比省去 logp 中间张量落盘；与 TF 相比把复用对象从梯度改为 log_softmax（可同时服务反向差分与训练监控/蒸馏）
- **归约归属**：TF 算子内无归约（逐样本输出），PyTorch/CANN 将 reduction 内建为属性/参数——后者对 mean 分母语义（非 ignore 有效元素数）和分布式训练场景更友好
- **ignore_index 默认值分歧**：CANN 0 / PyTorch -100 / TF 无此参数——接口与适配层必须显式传参并对齐调用方语义（详见 8.2.3）

## 7 客户需求

来源：**用户给定**

### 7.1 网络信息

Prof 包含：网络信息、算子的规格信息、性能数据。

本次用户未提供具体网络信息（待补充）。模型研究结论给出的负载画像可作为规格设计参考：

- 典型 shape：2D [N, C]（视觉分类，C≈1000 量级）；3D [B, S, V]（语言模型 LM Head，V 数万~数十万，B·S 展平后可达百万行）；高维 (N, C, D1..Dk)（逐像素分类）为可选扩展
- 典型 dtype：scores FP16/BF16（混合精度训练）为主、FP32 为数值基准；labels INT64 为主、INT32 需兼容
- 高频路径：reduction='mean' + ignore_index 显式传参；反向传播与前向同等重要

### 7.2 运行环境

| 项目 | 内容 |
|:-----|:-----|
| 芯片平台 | Atlas A5（ASCEND950，NpuArch = DAV_3510，arch35） |
| 形态 | A5 训练 = Ascend950DT（本算子为训练专属损失，主场景）；A5 推理 = Ascend950PR |
| 关键硬件参数（DAV_3510 参考值） | UB 248KB / L0C 256KB / BT 4KB；核数、频率、Memory 依形态而异（如 950PR PCIE 28 Cube 核 / Server 32 核，1.65GHz）；运行时必须以 PlatformAscendC 接口获取实际值，禁止硬编码 |

### 7.3 调用方式

| 类别 | 描述 |
|---|---|
| 调用方式 | 单算子模式（aclnn 接口） |
| 调用框架 | PyTorch（Eager，经 op-plugin 适配） |

## 8 需求分析总结

来源：基于竞品分析、模型分析、客户需求推导出的交付件和接口定义。调用方式组合为**单算子模式 + PyTorch（Eager）**，按交付件推导规则必需交付件 = aclnnAPI、OpDef、信息库、infershape、tiling、kernel、op-plugin。

### 8.1 交付件

| 交付件 | 是否需要 | 备注 |
|---|---|---|
| GEIR | 已有，维持 | op_proto 已注册（nn_norm_ops.h:2232，兼容 ONNX）；非本需求新增项，已有能力不可收窄 |
| OpDef | 是 | 单算子模式必需；当前缺失，需新建（含参数校验与 AICore 编译配置） |
| 信息库 | 是 | 单算子模式必需；当前缺失；决定 A5（DAV_3510，950DT/950PR）实际使能的 dtype/format 组合 |
| infershape | 是 | 单算子模式必需；当前缺失；loss（reduction=none → labels 形状，否则标量）与 log_prop（同 scores）推导 |
| tiling | 是 | 单算子模式必需；当前缺失；按 DAV_3510（UB 248KB 等）规划，大 C/V 维归约是切分重点 |
| kernel | 是 | 单算子模式必需；当前缺失；建议单 kernel 融合 log_softmax + NLL，内部 FP32 累加，双输出 |
| fusion_pass | 否 | 单算子模式非必需 |
| TensorFlow 插件 | 否 | 调用框架为 PyTorch |
| aclnnAPI | 是 | 单算子模式必需；当前无 aclnn 接口，需新建（见 8.2.1） |
| Pytorch Eager模式 | 是 | op-plugin 本体适配缺失，需新建（对齐 F.cross_entropy 参数语义） |
| Pytorch 原生图模式 | 否 | torchair 仅有 raw op 封装、无 FX converter；不在本需求范围 |
| Ascend IR图模式 | 否 | 同上 |

补充说明：Eager 侧同功能需求已由同族 npu_cross_entropy_loss → aclnnCrossEntropyLoss 路径承接（含 label_smoothing/zloss 扩展）。本算子补齐后与该路径构成能力竞合，分工建议：本算子面向 **ONNX 契约的双输出标准形态**（log_prop 必选物化），aclnnCrossEntropyLoss 面向 PyTorch 扩展语义（label_smoothing/zloss）；接口命名与文档需明确区分，避免用户混淆。

### 8.2 API接口设计

#### 8.2.1 ACLNN接口设计

全新 aclnn 接口（本算子当前无任何 aclnn 实现），按 op_proto 声明能力 + PyTorch 语义设计，两段式接口如下：

```cpp
aclnnStatus aclnnSoftmaxCrossEntropyLossGetWorkspaceSize(
    const aclTensor* scores,       // 输入；[N, C] 或 [N, C, D1..Dk]，最后一维为类别维 C；
                                   // DT_FLOAT/DT_FLOAT16/DT_BFLOAT16/DT_DOUBLE；Format: ND
    const aclTensor* labels,       // 输入；去掉类别维后与 scores 同形；DT_INT64/DT_INT32；
                                   // 元素取值 [0, C) 或等于 ignoreIndex
    const aclTensor* weights,     // 可选输入；[C]，dtype 与 scores 一致；缺省传 nullptr
    const int64_t ignoreIndex,   // 属性；被掩蔽的标签值；命中样本 loss 置 0 且不计入归约分母
    const char* reduction,        // 属性；"none"/"mean"/"sum"；mean 分母 = 非 ignore 有效元素数
                                   //（有 weights 时为 Σ weights[y_i]）
    const aclTensor* loss,         // 输出；reduction="none" 时与 labels 同形，否则为标量；dtype 同 scores
    const aclTensor* logProb,     // 输出；与 scores 同形同 dtype；log_softmax(scores)
    uint64_t* workspaceSize,
    aclOpExecutor** executor);

aclnnStatus aclnnSoftmaxCrossEntropyLoss(
    void* workspace, uint64_t workspaceSize,
    aclOpExecutor* executor, const aclrtStream stream);
```

设计要点：

- **能力范围**：全新接口按实际需求声明，dtype 覆盖 op_proto 集合（scores fp16/bf16/fp32/fp64 × labels int32/int64）；各芯片实际使能组合由信息库裁剪
- **ignoreIndex 显式传参**：op_proto 默认 0 与 PyTorch 默认 -100 存在分歧，aclnn 层不设默认值，由 op-plugin 适配层按 PyTorch 语义传 -100（见 8.2.3）
- **双输出必选**：与 GEIR 契约一致（能力不可收窄），logProb 前向物化服务反向复用；用户不需要时仅需忽略该输出
- **数值策略**：FP16/BF16 输入内部 FP32 累加（对齐 PyTorch acc_type 与 TF Python 层上转的事实标准）
- **返回码**：ACLNN_SUCCESS；参数非法（labels 越界、weights 形状非 [C]、reduction 非法枚举）返回 ACLNN_ERR_INVALID_PARAM 系列，具体码值在实现阶段定义

#### 8.2.2 GEIR设计

本算子 GEIR 已注册（nn_norm_ops.h:2232），本需求**维持现状、能力不收窄**，字段定义如下：

| 字段分组 | 字段名 | 字段类型 | 字段类型范围 | 默认值 | Format | 说明 |
|---|---|---|---|---|---|---|
| INPUT | scores | Tensor | double/float/float16/bf16 | NA | ND | logits，最后一维为类别维 C |
| INPUT | labels | Tensor | int32/int64 | NA | ND | 类别索引，取值 [0, C) 或等于 ignore_index |
| OPTIONAL_INPUT | weights | Tensor | double/float/float16/bf16 | NA | ND | 每类权重 [C]，缺省不加权 |
| ATTR | ignore_index | Int | — | 0 | — | 被掩蔽的标签值 |
| ATTR | reduction | String | none/mean/sum | mean | — | 归约模式 |
| OUTPUT | loss | Tensor | double/float/float16/bf16 | NA | ND | reduction=none 时逐样本，否则标量 |
| OUTPUT | log_prop | Tensor | double/float/float16/bf16 | NA | ND | log_softmax(scores) |

#### 8.2.3 框架兼容性

各竞品接口参数对比：

| 参数 | CANN（GEIR/aclnn） | PyTorch F.cross_entropy | TensorFlow sparse_softmax_cross_entropy_with_logits | ONNX SoftmaxCrossEntropyLoss |
|---|---|---|---|---|
| logits | scores | input | features | scores |
| 标签 | labels（int32/int64 索引） | target（int64 索引；另支持概率软标签） | labels（int32/int64 索引） | labels（int32/int64 索引） |
| 类权重 | weights 可选 [C] | weight 可选 [C] | 无 | weights 可选 [C] |
| 掩蔽 | ignore_index，默认 0 | ignore_index，默认 -100 | 无 | ignore_index 可选 |
| 归约 | reduction，默认 mean | reduction，默认 mean（另有 label_smoothing） | 无（逐样本输出，归约由调用方组合） | reduction，默认 mean |
| 输出 | loss + log_prop | loss（标量/逐样本） | loss + backprop（逐样本） | output + 可选 log_prob |

差异说明与合理性论证：

- **aclnn 对标 PyTorch**：参数名与语义对齐 F.cross_entropy（weights/ignore_index/reduction 三要素齐全），PyTorch 为本算子的主调用框架；适配层（op-plugin）显式传 ignore_index=-100 对齐 PyTorch 缺省语义，规避 op_proto 默认 0 掩蔽类别 0 合法样本的迁移陷阱
- **GEIR 对标 ONNX**：TF 无同名算子（族内近亲 SparseSoftmaxCrossEntropyWithLogits 无归约/掩蔽），GEIR 维持 op_proto 现状即维持 ONNX 兼容契约——这是本算子区别于 aclnnCrossEntropyLoss 的存在价值
- **双输出 vs PyTorch 单输出**：PyTorch 组合路径内部必然产生 logp[N,C] 中间张量，CANN 将其契约化为第二输出，反向可直接差分复用，避免重算 softmax；代价是 GE 侧永远物化一份全尺寸张量（CANN 分析已标注），Eager 侧由调用方决定是否使用
- **TF backprop vs CANN log_prop**：TF 选择"前向带解析梯度"（反向零重算），CANN 选择"前向带 log_softmax"（同时服务反向差分与训练监控/蒸馏），两者同为前向派生量；CANN 方案对 PyTorch autograd 的接入更自然（log_prob 可直接支持 _log_softmax_backward 差分）
- **mean 分母语义**：对齐 PyTorch 已验证语义——非 ignore 的有效元素数；有 weights 时按 Σ weights[y_i] 加权归一，保证分布式/梯度累积场景归约精确
