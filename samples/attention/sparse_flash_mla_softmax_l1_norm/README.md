# Sparse Flash MLA Softmax L1 Norm

从主 Attention 的 Q/K 和每 head LSE 恢复注意力概率，沿 query head group 取平均。稀疏 gather、Cube 点积和 Vector 归约在同一个 kernel 内完成。使用实际的 LSE 保留概率质量，例如压缩项的概率质量可以小于 1。参考为 `cann/ops-transformer@888e30e8e8816e0a92b388cecdde0d44d286cd9f` 的 Ascend 950 `aclnnSparseFlashMlaSoftmaxL1Norm`。

```python
from samples.attention.sparse_flash_mla_softmax_l1_norm.sparse_flash_mla_softmax_l1_norm import (
    sparse_flash_mla_softmax_l1_norm,
    sparse_flash_mla_softmax_l1_norm_metadata,
)

meta = sparse_flash_mla_softmax_l1_norm_metadata(q, k, mask_mode=3)
p = sparse_flash_mla_softmax_l1_norm(
    q, k, main_attention_lse, metadata=meta, mask_mode=3, softmax_scale=q.shape[-1] ** -0.5,
)
```

Q/K 采用同 dtype 的 FP16 或 BF16，Ascend 950 要求 D 为 512。Q 支持 1–128 个 head，K 为 1 个 head。主 Attention LSE 为 FP32 的 `[B,1,S1,H]`（BSND）或 `[1,T1,H]`（TND）。BSND 输出为 `[B,S1,1,width]`，TND 为 `[T1,1,width]`。稠密宽度采用 BSND 的 `S2` 或 TND 的 `max_seqlen_k`。稀疏宽度由 `sparse_indices` 决定，概率按索引顺序输出。`mask_mode=0` 的稀疏路径要求 `topk_length`。无效行和列填零。

TND 要求 `cu_seqlens_q/k`。可传 `seqused_q/k` 限制有效长度。`mask_mode=3` 使用压缩后 causal 前缀，计算前缀所需的 `cmp_residual_k` 在压缩比大于 1 时必传。metadata 入口返回连续的 INT32 64 元素张量，采用 950 strided 调度头。

稠密输出可接入 Dense Indexer 梯度的目标分布输入，前提是 MLA 和 Indexer 使用相同的 Key 顺序及有效区。稀疏结果按 Top-K 位置排列，接入 dense 消费端需要恢复到稠密 Key 坐标并确认该组合的目标分布语义。

10090 使用 Ascend950PR_9599、36 Cube 和 72 Vector 核。稠密与稀疏 D512 BSND FP16 的 DSL 最大绝对误差分别为 `2.79e-9` 和 `1.49e-8`。固定参考与 DSL 在稠密 `B=2,S1=9,S2=73,H=8` 用例均通过逐元素精度检查。

CANN `9.3.0~weekly.20261028.01` 和 cannbot-dsl 0.8.4 下，冷 L2 `msprof` 交错采样每端 50 次。每次调用产生一个 `MIX_AIC` 计算任务，`Task Duration` 中位数为参考 `5.136 µs`、DSL `4.236 µs`。测试入口见 [TTK](../../../test/attention/sparse_flash_mla_softmax_l1_norm/ttk/README.md)。
