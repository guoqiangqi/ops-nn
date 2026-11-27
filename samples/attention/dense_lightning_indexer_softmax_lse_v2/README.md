# Dense Lightning Indexer Softmax LSE V2

计算 Indexer logits `Σ_h w[h] × ReLU(q[h] · k)` 在有效 Key 区间的 log-sum-exp。Cube 复用 BatchMatmul 计算 FP32 打分，Vector 使用分块最大值和指数和做稳定归约。参考为 `cann/ops-transformer@888e30e8e8816e0a92b388cecdde0d44d286cd9f` 的 Ascend 950 `aclnnDenseLightningIndexerSoftmaxLseV2`。

```python
from samples.attention.dense_lightning_indexer_softmax_lse_v2.dense_lightning_indexer_softmax_lse_v2 import (
    dense_lightning_indexer_softmax_lse_v2,
    dense_lightning_indexer_softmax_lse_v2_metadata,
)

meta = dense_lightning_indexer_softmax_lse_v2_metadata(q, k)
lse = dense_lightning_indexer_softmax_lse_v2(q, k, w, metadata=meta)
```

| 输入 | BSND（默认） | TND |
| --- | --- | --- |
| `q`、`k`，同 dtype 的 FP16 或 BF16 | `[B,S1,H,128]`、`[B,S2,1,128]` | `[T1,H,128]`、`[T2,1,128]` |
| `w`，FP32 | `[B,S1,H]` | `[T1,H]` |
| 返回值，FP32 | `[B,1,S1]` | `[1,T1]` |

Q/K layout 一致，query heads 为 1–128。TND 传入 `cu_seq_lens_q/k`，可用 `seq_used_q/k` 限制各 batch 的实际长度。`mask_mode=0` 使用整段有效 Key。`mask_mode=3` 使用右下对齐的 causal 前缀，压缩比范围为 1–128，压缩 causal 传入逐 batch 的 `cmp_residual_k`。当前 DSL 空行使用 FP32 最小有限值。读取方按相同有效区跳过空行。

`metadata` 为 NPU 上连续的 INT32 张量。以 Q 的逻辑行容量 `Qcap` 计算长度 `136 + 8 × min(Qcap, 65536)`，空容量时为 64。前四个数为常规核数、尾核数、常规核行数和尾核行数。DSL metadata 入口从实际 Q/K 和长度参数推导调度，主入口校验头字段并据此限制 Vector 核数。

当 Q/K/W、长度、mask 和压缩参数相同时，结果可直接作为 `dense_lightning_indexer_kl_loss_grad` 的 `softmax_lse`。

在 10090 `Ascend950PR_9599` device 0 上，以 BSND FP16 `B=2,S1=9,S2=73,H=8` 验证，DSL 对 CPU FP64 golden 的最大绝对误差为 `4.77e-7`。

CANN `9.3.0~weekly.20261028.01` 和 cannbot-dsl 0.8.4 下，冷 L2 `msprof` 交错采样每端 50 次。`Task Duration` 中位数为 DSL 的 QK Cube `2.010 µs`、LSE Vector `5.363 µs`、Slice `2.634 µs`。固定参考主 kernel 为 `6.438 µs`，该用例输出 17 个无穷值，另外三组对齐长度补测均输出无穷值，同卡性能验收待可用精度基线。测试入口见 [TTK](../../../test/attention/dense_lightning_indexer_softmax_lse_v2/ttk/README.md)。
