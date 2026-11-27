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

融合路径在一个 `MIX_AIC` 任务内执行 QK、目标概率质量求和、dW、dQ 和 dK。BSND 与 TND 共用这条路径。dQ/dK 复用按批保存的低精度打分梯度，通过设备侧同步等待工作区写完。打分梯度工作区超过 64 MiB 时保留原有的分块路径。

CANN `9.3.0~weekly.20261028.01` 和 cannbot-dsl 0.8.4 下，冷 L2 `msprof` 交错采样每端 50 次。参考单个计算 kernel 的 `Task Duration` 中位数为 `17.134 µs`，DSL 为 `15.636 µs`。测试入口见 [TTK](../../../test/attention/dense_lightning_indexer_kl_loss_grad/ttk/README.md)。
