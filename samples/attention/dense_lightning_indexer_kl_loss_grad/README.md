# Dense Lightning Indexer KL Loss Grad

以 MLA 目标分布和 Indexer LSE 计算 Indexer 梯度，并返回有效 Key 上的 Indexer 概率。

## 算子介绍

对每个 Query 行，令 $p$ 为 MLA 的目标概率，$z$ 为 Indexer logits，$\ell$ 为 Indexer LSE。有效区内的计算为

$$
y_j = \exp(z_j-\ell),\qquad
\frac{\partial L}{\partial z_j} = y_j\sum_{k\in\mathcal V}p_k - p_j.
$$

梯度对同一行的 $p$ 求和，保留它的实际概率质量。即使 $\sum p < 1$，也可将 MLA 的结果直接作为目标分布。

| 特性 | 支持范围 |
| --- | --- |
| 布局 | BSND、TND，Q 和 K 使用相同布局 |
| 数据类型 | Q/K/dQ/dK 同为 FP16 或 BF16，W、LSE、P、dW、softmax 为 FP32 |
| Head | Q 为 1–128 个 head，K 为 1 个 head，D=128 |
| Mask | `0` 使用全部有效 Key，`3` 使用右下对齐的 causal 前缀 |
| 目标分布 | 按稠密 Key 坐标排列，允许有效区概率和小于 1 |
| 设备 | Ascend 950 系列，已在 Ascend950PR_9599 验证 |

`dense_lightning_indexer_kl_loss_grad.py` 提供 metadata 和计算入口。融合路径在一个 kernel 内完成 QK、行归约、dW、dQ 和 dK。对齐且使用完整 Key 的长序列可将两个 Query 合成一次 Cube 打分，分别送给两个 Vector 子核。高 Head 路径可按 Key 列拆分 128 Key 的打分 tile，再汇总 dW。导数按 Key tile 连续存放时，两个梯度投影可读取连续面板。打分梯度工作区超过 64 MiB 时使用分块路径。 [Transformer 源码](https://gitcode.com/cann/ops-transformer/tree/888e30e8e8816e0a92b388cecdde0d44d286cd9f/attention/dense_lightning_indexer_kl_loss_grad)

## 快速开始

加载 CANN 环境，在仓库根目录运行。下例使用两项生产端的真实输出，目标分布的概率和约为 0.5。

```bash
source /path/to/CANN/set_env.sh
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
```

```python
import math

import torch
import torch_npu

from samples.attention.dense_lightning_indexer_kl_loss_grad.dense_lightning_indexer_kl_loss_grad import (
    dense_lightning_indexer_kl_loss_grad,
    dense_lightning_indexer_kl_loss_grad_metadata,
)
from samples.attention.dense_lightning_indexer_softmax_lse_v2.dense_lightning_indexer_softmax_lse_v2 import (
    dense_lightning_indexer_softmax_lse_v2,
    dense_lightning_indexer_softmax_lse_v2_metadata,
)
from samples.attention.sparse_flash_mla_softmax_l1_norm.sparse_flash_mla_softmax_l1_norm import (
    sparse_flash_mla_softmax_l1_norm,
    sparse_flash_mla_softmax_l1_norm_metadata,
)

b, s1, s2, heads = 2, 9, 73, 8
q = (0.1 * torch.randn(b, s1, heads, 128)).half().npu()
k = (0.1 * torch.randn(b, s2, 1, 128)).half().npu()
w = torch.randn(b, s1, heads, dtype=torch.float32).npu()
mla_q = (0.1 * torch.randn(b, s1, heads, 512)).half()
mla_k = (0.1 * torch.randn(b, s2, 1, 512)).half()
scale = 1 / math.sqrt(512)
mla_scores = torch.einsum("bqhd,bkd->bqhk", mla_q.float(), mla_k[:, :, 0].float()) * scale
mla_lse = (mla_scores.logsumexp(-1) + math.log(2)).unsqueeze(1).npu()
mla_q, mla_k = mla_q.npu(), mla_k.npu()
attrs = dict(layout_q="BSND", layout_k="BSND")

p_metadata = sparse_flash_mla_softmax_l1_norm_metadata(mla_q, mla_k, **attrs)
p = sparse_flash_mla_softmax_l1_norm(
    mla_q, mla_k, mla_lse, metadata=p_metadata, softmax_scale=scale, **attrs,
)
lse_metadata = dense_lightning_indexer_softmax_lse_v2_metadata(q, k, **attrs)
lse = dense_lightning_indexer_softmax_lse_v2(q, k, w, metadata=lse_metadata, **attrs)
metadata = dense_lightning_indexer_kl_loss_grad_metadata(q, k, **attrs)
dq, dk, dw, softmax = dense_lightning_indexer_kl_loss_grad(q, k, w, p, lse, metadata=metadata, **attrs)
assert (dq.shape, dk.shape, dw.shape, softmax.shape) == (q.shape, k.shape, w.shape, p.shape)
```

## 接口说明

### `dense_lightning_indexer_kl_loss_grad_metadata()`

接收 Q、K 和主入口共用的布局、序列长度、mask 与压缩参数。返回设备上的连续 `int32[64]` 调度张量，与本次 Q 行范围和设备核数对应。

### `dense_lightning_indexer_kl_loss_grad()`

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `q` | 必传 | BSND `[B,S1,N1,128]` 或 TND `[T1,N1,128]` |
| `k` | 必传 | BSND `[B,S2,1,128]` 或 TND `[T2,1,128]` |
| `w` | 必传 | FP32，BSND `[B,S1,N1]` 或 TND `[T1,N1]` |
| `attn_softmax_l1_norm` | 必传 | FP32，BSND `[B,S1,1,S2]` 或 TND `[T1,1,max_seqlen_k]` |
| `softmax_lse` | 必传 | FP32，BSND `[B,1,S1]` 或 TND `[1,T1]` |
| `metadata` | None | metadata 入口的返回值，参数须与本次调用一致 |
| `layout_q / layout_k` | TND | 支持 BSND 和 TND |
| `cu_seqlens_q / cu_seqlens_k` | None | TND 必传，设备 INT32，物理长度前缀和，首元素为 0，共 `B+1` 个元素 |
| `seqused_q / seqused_k` | None | 设备 INT32，逐 batch 有效长度，默认使用物理长度 |
| `mask_mode` | 0 | 0 为全部有效 Key，3 为右下对齐 causal 前缀 |
| `cmp_ratio / cmp_residual_k` | 1 / None | 压缩比 1–128。压缩 causal 传逐 batch 余量，余量在 `[0, cmp_ratio)` |
| 返回值 `(dq, dk, dw, softmax_out)` | — | 四项 shape 分别同 Q、K、W、目标分布，定义明确的无效区域填零 |

[稠密 L1 Norm](../sparse_flash_mla_softmax_l1_norm/README.md) 和 [LSE V2](../dense_lightning_indexer_softmax_lse_v2/README.md) 可直接接入。Q/K/W 对应的行、Key 顺序、有效区和 LSE V2 的 mask 参数须与梯度一致。

## 精度测试

TTK 对照 CPU FP64 golden，检查 dQ、dK、dW、softmax，覆盖实际生产端输出、目标概率质量 0.5、causal 空行和非法输入。另在 TND 上联测两项生产端及梯度，检验未使用的 Q/K 槽填 `NaN` 时的有效区。

在仓库根目录执行，`TTK_ROOT` 指向 ops-test-kit `be8a90e372738a9c785fdcb9d4bfc2c89e6f23a1` 的检出。

```bash
export TTK_ROOT=/path/to/ops-test-kit
test_dir="$PWD/test/attention/dense_lightning_indexer_kl_loss_grad"
export PYTHONPATH="$PWD:$test_dir:$TTK_ROOT:${PYTHONPATH:-}"
cd "$test_dir/ttk"
for suite in stc invalid generalized profiling; do
    python -m ttk e2e -i "ttk_cases_$suite.csv" --plugin ../dsl_lig_cases.py --validate
done
for suite in stc invalid generalized; do
    python -m ttk e2e -i "ttk_cases_$suite.csv" --plugin ../dsl_lig_cases.py \
        --pc 1 --device-whitelist 0 --run 1 --warmup false --task-prof=false
done
```

## 性能对比

在 10090 Ascend950PR_9599 device 0 测量，环境为 CANN `9.3.0~weekly.20261028.01` 和 cannbot-dsl 0.8.4。Transformer 使用 `cann/ops-transformer@888e30e8e8816e0a92b388cecdde0d44d286cd9f` 的 Ascend 950 Release。两版 DSL 与 Transformer 同卡冷 L2 交错采样，每端预热 10 次、采样 50 次。表中耗时为单个计算 kernel 的 `msprof Task Duration` 中位数，单位 µs。

DSL 的 20/20 个场景通过 CPU FP64 golden。Transformer 通过 20 个场景，DSL 在其中 20 个场景的中位数更低。参考精度失败的耗时用于诊断。

| 场景 | 布局 | Q/K 物理长度 | Head / dtype | 前版 DSL | 当前 DSL | Transformer | Transformer 精度 | DSL MFU（%） |
| --- | --- | --- | --- | ---: | ---: | ---: | --- | ---: |
| 单 Query | BSND | `1/1/128` | 8 / FP16 | 8.389 | 8.135 | 16.427 | 通过 | 0.0182 |
| 双 batch 尾块 | BSND | `2/9/73` | 8 / FP16 | 10.259 | 10.193 | 16.677 | 通过 | 0.1492 |
| 对齐 | BSND | `1/32/256` | 8 / FP16 | 8.127 | 8.040 | 21.164 | 通过 | 1.1792 |
| 四 batch | BSND | `4/16/512` | 16 / BF16 | 17.108 | 17.154 | 26.225 | 通过 | 4.4217 |
| Prefill | BSND | `1/64/1024` | 16 / FP16 | 21.232 | 21.116 | 32.925 | 通过 | 7.1845 |
| 多 Head | BSND | `1/32/512` | 64 / BF16 | 19.988 | 19.319 | 23.122 | 通过 | 7.8526 |
| 长 KV | BSND | `1/1/4096` | 16 / FP16 | 16.703 | 16.932 | 46.965 | 通过 | 0.5600 |
| 双 batch 长 KV | BSND | `2/1/1152` | 16 / BF16 | 13.037 | 12.738 | 25.529 | 通过 | 0.4187 |
| 长 KV 尾块 | BSND | `1/1/1057` | 16 / FP16 | 17.332 | 17.192 | 24.724 | 通过 | 0.1423 |
| 7 Head | BSND | `1/17/255` | 7 / BF16 | 9.653 | 9.546 | 20.051 | 通过 | 0.4599 |
| 128 Head | BSND | `1/4/256` | 128 / BF16 | 22.625 | 14.838 | 20.229 | 通过 | 1.2780 |
| 不均衡投影 | BSND | `1/36/320` | 64 / BF16 | 17.862 | 17.485 | 22.985 | 通过 | 6.1006 |
| 长序列训练 | BSND | `1/128/2048` | 32 / BF16 | 99.430 | 70.922 | 78.129 | 通过 | 17.1121 |
| 双 batch 长序列 | BSND | `2/48/1536` | 32 / BF16 | 56.602 | 44.447 | 54.508 | 通过 | 15.3591 |
| 96 Head | BSND | `1/6/320` | 96 / FP16 | 13.063 | 11.557 | 20.523 | 通过 | 2.3074 |
| Causal 尾块 | BSND | `1/32/211` | 8 / BF16 | 9.653 | 9.512 | 19.398 | 通过 | 0.7612 |
| Causal 压缩 | BSND | `2/9/129` | 8 / FP16 | 11.135 | 11.085 | 17.538 | 通过 | 0.2387 |
| 变长 | TND | `[3,9] / [65,131]` | 8 / FP16 | 12.738 | 12.683 | 18.372 | 通过 | 0.1254 |
| 变长 Causal 压缩 | TND | `[5,12] / [33,130]` | 8 / BF16 | 12.566 | 12.476 | 18.141 | 通过 | 0.1172 |
| 变长 Causal 压缩长 KV | TND | `[2,5] / [1024,1001]` | 8 / BF16 | 16.938 | 17.078 | 25.756 | 通过 | 0.2723 |

BSND 的长度列为 `B/S1/S2`。TND 的长度列为各 batch 的 Q/K 列表。压缩比为 2，余量为 `[1,0]`。

所有梯度场景的目标概率质量为 0.5。

MFU 按 QK、dQ 和 dK 的有效矩阵乘 FLOPs 计算，全卡 FP16/BF16 稠密峰值均为 530.8416 TFLOP/s。有效 Key 按 mask、变长和稀疏槽位计数，一个乘加计 2 FLOPs。
