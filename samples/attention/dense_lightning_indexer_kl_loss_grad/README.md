# Dense Lightning Indexer KL Loss Grad

计算 `y = exp(indexer_logits - softmax_lse)`，有效 Key 内对 logits 的导数为 `y × sum(p) - p`，其中 `p = attn_softmax_l1_norm`。Vector 计算 logits、概率和 ReLU 梯度，Cube 计算 dQ 和 dK，矩阵输入的 ReLU 导数沿用参考的低精度转换。参考为 `cann/ops-transformer@888e30e8e8816e0a92b388cecdde0d44d286cd9f` 的 Ascend 950 `aclnnDenseLightningIndexerKLLossGrad`。

```python
from samples.attention.dense_lightning_indexer_kl_loss_grad.dense_lightning_indexer_kl_loss_grad import (
    dense_lightning_indexer_kl_loss_grad,
    dense_lightning_indexer_kl_loss_grad_metadata,
)

attrs = dict(layout_q="BSND", layout_k="BSND")
meta = dense_lightning_indexer_kl_loss_grad_metadata(q, k, **attrs)
dq, dk, dw, softmax_out = dense_lightning_indexer_kl_loss_grad(
    q, k, w, p, indexer_lse, metadata=meta, **attrs,
)
```

Q/K 为同 dtype 的 FP16 或 BF16，D 固定 128，K 的 head 数为 1。W 为 FP32，shape 为 Q 去掉 D。目标分布为 FP32 的 `[B,S1,1,S2]` 或 `[T1,1,MAX_SEQ_K]`。Indexer LSE 为 FP32 的 `[B,1,S1]` 或 `[1,T1]`。返回顺序为 `dq, dk, dw, softmax_out`，对应 Q、K、W 和目标分布的 shape。无效区填零。

TND 传入 `cu_seqlens_q/k`，可通过 `seqused_q/k` 限制各序列长度。右下对齐 causal mask 与压缩余量应和生产端一致。metadata 为 INT32 64 元素连续张量，头部采用 950 的行调度字段。主入口根据设备核数及实际 Q 行数校验 metadata。

使用 dense L1 Norm 输出的目标概率、LSE V2 输出的 Indexer LSE 即可构造兼容链路。主 Attention 的 per-head LSE 由 MLA 生产端消费。联测覆盖目标分布质量为 0.5 的情况。

在 10090 Ascend950PR_9599 上，固定参考和候选在 BSND FP16 `B=2,S1=9,S2=73,H=8` 用例均通过四项输出精度检查。使用生产端真实输出的链路中，dQ、dK、dW 和 softmax 的最大绝对误差分别为 `1.91e-6`、`9.54e-7`、`1.14e-8` 和 `9.31e-9`。

CANN `9.3.0~weekly.20261028.01` 和 cannbot-dsl 0.8.4 下，冷 L2 `msprof` 交错采样每端 50 次。`Task Duration` 中位数为参考主 kernel `17.793 µs`，DSL 的 QK Cube `2.355 µs`、行反传 Vector `7.476 µs`、dQ Cube `1.448 µs`、dK Cube `1.643 µs`。DSL 的四次 Pad 和四次 Slice 每次调用合计中位数为 `22.039 µs`，参考 AICPU metadata 为 `27.823 µs`。首末设备任务跨度中位数为参考 `364.483 µs`、DSL `2543.857 µs`，完整路径性能仍有差距。测试入口见 [TTK](../../../test/attention/dense_lightning_indexer_kl_loss_grad/ttk/README.md)。
