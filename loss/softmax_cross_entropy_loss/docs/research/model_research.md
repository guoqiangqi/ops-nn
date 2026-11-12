# SoftmaxCrossEntropyLoss 模型分析

## 模型场景

SoftmaxCrossEntropyLoss 在模型中承担**监督训练的目标函数**角色，出现在两大类位置：

- **分类模型头**：ResNet / VGG / EfficientNet / ViT 等视觉模型的全局池化 + 全连接分类头之后，以及 BERT 微调时的句级分类头之后，将 logits 与类别标签转换为标量损失
- **语言模型 LM Head**：BERT 掩码语言模型（MLM）、GPT / LLaMA 等 decoder-only 模型的下一个词预测（next-token prediction）损失，是所有语言模型预训练的核心目标函数

该算子**仅存在于训练图**（前向算损失、反向传梯度），推理部署图中不包含。因此在模型侧的定位是"训练专属算子"，出现频率与所有分类模型 / 语言模型的训练（预训练 + 微调）需求成正比。

竞品接口对应关系：PyTorch `F.cross_entropy`（log_softmax + nll_loss 组合）、TensorFlow `tf.nn.sparse_softmax_cross_entropy_with_logits`、ONNX `SoftmaxCrossEntropyLoss`（opset 13，CANN 算子声明兼容的规范）。

---

## 模型分析

### ResNet-50（视觉分类 CNN 代表）

#### 模型结构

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

#### 算子输入输出

| 参数 | 类型 | 形状 | 描述 |
|:-----|:-----|:-----|:-----|
| scores | Tensor | [N, 1000] | 全连接层输出 logits（FP32 训练为主，混合精度下为 FP16/BF16），N 为 batch size，类别数 C=1000（ImageNet-1k） |
| labels | Tensor | [N] | 类别索引，取值 [0, C)，INT32/INT64 |
| loss | Tensor | 标量 | reduction='mean' 下的批平均损失（reduction='none' 时为 [N]） |
| log_prob | Tensor | [N, 1000] | log_softmax 结果（可选第二输出） |

#### 计算逻辑

- 主干特征经全局平均池化与全连接层得到逐样本 1000 维 logits
- 逐样本计算 softmax 交叉熵：$$l_{i} = -\log \frac{e^{x_{i,y_{i}}}}{\sum_{c=0}^{C-1} e^{x_{i,c}}}$$，等价于数值稳定的 log-sum-exp 形式 $$l_{i} = \log \sum_{c=0}^{C-1} e^{x_{i,c}} - x_{i,y_{i}}$$
- 按 reduction 归约（默认 mean）得到标量损失，供优化器反向传播
- 反向梯度为 $$\frac{\partial l_{i}}{\partial x_{i,c}} = p_{i,c} - \mathbb{1}[c = y_{i}]$$，即 softmax 概率减去标签独热

#### 参考信息

| 描述 | 链接 | 来源类型 |
|:-----|:-----|:-----|
| ResNet 论文（Deep Residual Learning for Image Recognition，ILSVRC 2015 分类冠军，最深 152 层，ImageNet 集成 top-5 错误 3.57%） | https://arxiv.org/abs/1512.03385 | arxiv |

### BERT（Encoder-only 预训练：MLM + NSP）

#### 模型结构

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

#### 算子输入输出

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

#### 计算逻辑

- 论文原文（§3.1 Task #1）：随机掩码 15% 的 WordPiece token（其中 80% 替换为 [MASK]、10% 替换为随机 token、10% 保持不变），掩码位置的最终隐向量送入"输出 softmax over the vocabulary"，论文明确指出 $$T_{i}$$ "will be used to predict the original token with **cross entropy loss**"
- 论文原文（§3.1 Task #2）：[CLS] 向量 C 用于 NSP 二分类
- 微调阶段（§4.1 GLUE）：句级分类头同样使用标准 softmax 交叉熵，论文表述为 "a standard classification loss with C and W, i.e., log(softmax(CW^T))"
- HuggingFace `ForMaskedLMLoss` 实现（已验证源码）：logits 先上转 FP32，展平为 [B·S, V] 与 [B·S]，再调用 `F.cross_entropy(..., ignore_index=-100)`——通过 ignore_index 屏蔽非掩码位置，实现"仅预测被掩码词"

#### 参考信息

| 描述 | 链接 | 来源类型 |
|:-----|:-----|:-----|
| BERT 论文（BERTBASE L=12/H=768/110M，BERTLARGE L=24/H=1024/340M，11 项 NLP 任务 SOTA） | https://arxiv.org/abs/1810.04805 | arxiv |
| HuggingFace 统一损失实现（ForMaskedLMLoss / fixed_cross_entropy） | https://raw.githubusercontent.com/huggingface/transformers/main/src/transformers/loss/loss_utils.py | github |

### LLaMA（Decoder-only LM Head 训练损失）

#### 模型结构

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

#### 算子输入输出

| 参数 | 类型 | 形状 | 描述 |
|:-----|:-----|:-----|:-----|
| scores | Tensor | [B, S, V] | lm_head 输出 logits，V 为 SentencePiece 词表大小（典型数万量级；同代大规模模型如 PaLM 达 256k），S 可达数千 token |
| labels | Tensor | [B, S] | 右移一位的 token id（第 t 位预测第 t+1 个 token），padding 位填 ignore_index（HuggingFace 实现取 -100） |
| loss | Tensor | 标量 | 逐 token 交叉熵均值 |
| log_prob | Tensor | [B, S, V] | log_softmax 结果（可选输出，训练监控/蒸馏用） |

#### 计算逻辑

- lm_head 将最终隐状态投影到词表维度：HuggingFace 源码（已验证）`self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)`，且 `_tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}`（输入输出嵌入权重绑定）
- 标签右移（已验证源码）：`labels = nn.functional.pad(labels, (0, 1), value=ignore_index)`，`shift_labels = labels[..., 1:]`，实现"tokens < n 预测 n"
- 损失计算（已验证源码 `ForCausalLMLoss`）：先 `logits.float()` 上转精度避免精度问题，展平为 [B·S, V] 后调用 `F.cross_entropy(logits, shift_labels, ignore_index=-100)`
- 梯度累积场景：HuggingFace `fixed_cross_entropy` 采用 reduction='sum' 后除以有效 token 数 `num_items_in_batch`，而非简单 mean——保证多卡/多步累积下归约语义精确
- LLaMA 论文（摘要已验证）：7B–65B 基座模型在数万亿 token 上以标准语言建模目标训练

#### 参考信息

| 描述 | 链接 | 来源类型 |
|:-----|:-----|:-----|
| LLaMA 论文（LLaMA: Open and Efficient Foundation Language Models，7B–65B） | https://arxiv.org/abs/2302.13971 | arxiv |
| HuggingFace LlamaForCausalLM 实现（lm_head / loss_function 调用链） | https://github.com/huggingface/transformers/blob/main/src/transformers/models/llama/modeling_llama.py | github |
| HuggingFace CausalLM 损失实现（ForCausalLMLoss：FP32 上转 + 标签右移 + ignore_index=-100） | https://raw.githubusercontent.com/huggingface/transformers/main/src/transformers/loss/loss_utils.py | github |

---

## 社区演进分析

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

## 调用方式建议

面向算子开发决策，模型侧给出的调用画像如下：

- **场景定位**：纯训练算子（预训练 + 微调），推理图不含。性能与精度验收应以训练脚本（PyTorch Eager + autograd、NPU 混合精度训练）为主场景，反向传播与前向同等重要
- **调用模式**：主流为 PyTorch Eager 模式（HuggingFace Trainer / Megatron 训练框架直接调用 `F.cross_entropy` 或等价融合实现）；图模式下 ONNX 将其定义为 function 型算子（可分解为基础算子组合），CANN 侧保持整算子注册可同时服务两类调用
- **典型 dtype**：scores 以 FP16/BF16 为主（混合精度训练），FP32 为数值基准；labels 以 INT64 为主（PyTorch/HuggingFace），INT32 需兼容（ONNX/TF 均支持）；**内部计算建议 FP32**（HuggingFace 与 Megatron 均显式上转，log-sum-exp 对精度敏感）
- **典型 shape**：两大类——2D [N, C]（视觉分类，C≈1000 量级，N 为 batch）与 3D [B, S, V]（语言模型，V 数万~数十万，B·S 展平后可达百万级行）；高维 (N, C, D1..Dk)（分割逐像素分类）为可选扩展。大 V 场景的性能瓶颈在 C/V 维归约带宽与 logits 显存
- **属性语义**：`reduction='mean'` 为默认高频路径，且 mean 的分母必须是"非 ignore 的有效元素数"（PyTorch 语义已验证）；`ignore_index` 高频使用但各框架默认值不一（CANN 0 / PyTorch -100 / HF 分割 255），属性必须支持显式传任意值；`weights` 类别加权为低频可选（长尾分类）
- **输出设计**：loss 主输出必须；`log_prob` 第二输出对齐 ONNX 规范，服务训练监控 / 知识蒸馏场景
- **数值与实现要点**：max 减法 + log-sum-exp 必须内建；反向梯度 $$(p - \text{onehot}) \cdot d_{loss}$$ 与前向同访存量级，需与前向一体优化；社区融合变体（vocab 并行、z-loss）发生在算子外围的分布式训练框架层，单算子语义保持不变
