# Dense Lightning Indexer Softmax LSE V2

计算稠密 Lightning Indexer 的逐 Query 行归一化分母。结果可作为 Dense KL Loss Grad 的 `softmax_lse` 输入。

## 算子介绍

令 $\mathcal V_i$ 为 Query 行 $i$ 的有效 Key 区间。

$$
z_{i,j} = \sum_{h=0}^{N_1-1} w_{i,h}\,\mathrm{ReLU}(Q_{i,h}\cdot K_{j,0}),
\qquad
\mathrm{LSE}_i = \log\sum_{j\in\mathcal V_i}\exp(z_{i,j})
$$

| 特性 | 支持范围 |
| --- | --- |
| 布局 | BSND、TND，Q 和 K 使用相同布局 |
| 数据类型 | Q/K 同为 FP16 或 BF16，权重和返回值为 FP32 |
| Head | Q 为 1–128 个 head，K 为 1 个 head，D=128 |
| Mask | `0` 使用全部有效 Key，`3` 使用右下对齐的 causal 前缀 |
| 变长 | TND 物理前缀和，BSND/TND 可指定逐 batch 有效长度 |
| 设备 | Ascend 950 系列，已在 Ascend950PR_9599 验证 |

`dense_lightning_indexer_softmax_lse_v2.py` 提供 metadata 和计算入口。Cube 以低精度输入做 FP32 累加，经片上 RingBuffer 传给同一 kernel 内的 Vector。Vector 在寄存器中累加各 head 的加权 ReLU，并做稳定 log-sum-exp。Query 行较少且 Key tile 较多时，空闲核组分片计算 LSE 并在同一 kernel 内合并。长序列且 Query 对共享完整 Key 时，Cube 将两行的打分分别送给两个 Vector 子核。 [Transformer 源码](https://gitcode.com/cann/ops-transformer/tree/888e30e8e8816e0a92b388cecdde0d44d286cd9f/attention/dense_lightning_indexer_softmax_lse_v2)

## 快速开始

安装项目兼容的 `cannbotdsl`、`torch` 和 `torch_npu`。加载 CANN 环境，在仓库根目录运行。

```bash
source /path/to/CANN/set_env.sh
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
```

```python
import torch
import torch_npu

from samples.attention.dense_lightning_indexer_softmax_lse_v2.dense_lightning_indexer_softmax_lse_v2 import (
    dense_lightning_indexer_softmax_lse_v2,
    dense_lightning_indexer_softmax_lse_v2_metadata,
)

b, s1, s2, heads, dim = 2, 9, 73, 8, 128
q = (0.1 * torch.randn(b, s1, heads, dim)).half().npu()
k = (0.1 * torch.randn(b, s2, 1, dim)).half().npu()
w = torch.randn(b, s1, heads, dtype=torch.float32).npu()
metadata = dense_lightning_indexer_softmax_lse_v2_metadata(q, k)
lse = dense_lightning_indexer_softmax_lse_v2(q, k, w, metadata=metadata)
assert lse.shape == (b, 1, s1)
```

## 接口说明

### `dense_lightning_indexer_softmax_lse_v2_metadata()`

接收 `query_index`、`key_index` 和主入口共用的布局、序列长度、mask 与压缩参数。返回连续 INT32 设备张量，前四项为常规核数、尾核数、常规核行数、尾核行数。DSL 按 `Qcap` 分配长度 `136 + 8 × min(Qcap, 65536)`，其中 BSND 的 `Qcap=B×S1`，TND 的 `Qcap=T1`，空容量使用 64。

### `dense_lightning_indexer_softmax_lse_v2()`

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `query_index` | 必传 | BSND `[B,S1,N1,128]` 或 TND `[T1,N1,128]` |
| `key_index` | 必传 | BSND `[B,S2,1,128]` 或 TND `[T2,1,128]` |
| `weight` | 必传 | FP32，BSND `[B,S1,N1]` 或 TND `[T1,N1]` |
| `metadata` | None | metadata 入口的返回值，参数须与本次调用一致 |
| `layout_q / layout_k` | BSND | 支持 BSND 和 TND |
| `cu_seq_lens_q / cu_seq_lens_k` | None | TND 必传，设备 INT32，物理长度前缀和，首元素为 0，共 `B+1` 个元素 |
| `seq_used_q / seq_used_k` | None | 设备 INT32，逐 batch 有效长度，默认使用物理长度 |
| `mask_mode` | 0 | 0 为全部有效 Key，3 为右下对齐 causal 前缀 |
| `cmp_ratio / cmp_residual_k` | 1 / None | 压缩比 1–128。压缩 causal 传逐 batch 余量，余量在 `[0, cmp_ratio)` |
| 返回值 `lse` | — | FP32，BSND `[B,1,S1]` 或 TND `[1,T1]`。无有效 Key 的行采用 FP32 最小有限值 |

调用 [Dense KL Loss Grad](../dense_lightning_indexer_kl_loss_grad/README.md) 时，直接传入返回值。两端使用相同的 Q/K/W、布局、长度、mask、压缩比与余量。消费者按相同的有效区跳过空行。

## 精度测试

TTK 对照 CPU FP64 golden，覆盖 BSND/TND、尾块、压缩余量、causal 空行和非法输入。兼容链路测试验证 LSE 能直接用于梯度计算。

在仓库根目录执行，`TTK_ROOT` 指向 ops-test-kit `be8a90e372738a9c785fdcb9d4bfc2c89e6f23a1` 的检出。

```bash
export TTK_ROOT=/path/to/ops-test-kit
test_dir="$PWD/test/attention/dense_lightning_indexer_softmax_lse_v2"
export PYTHONPATH="$PWD:$test_dir:$TTK_ROOT:${PYTHONPATH:-}"
cd "$test_dir/ttk"
for suite in stc invalid generalized profiling; do
    python -m ttk e2e -i "ttk_cases_$suite.csv" --plugin ../dsl_lse_cases.py --validate
done
for suite in stc invalid generalized; do
    python -m ttk e2e -i "ttk_cases_$suite.csv" --plugin ../dsl_lse_cases.py \
        --pc 1 --device-whitelist 0 --run 1 --warmup false --task-prof=false
done
```

## 性能对比

在 10090 Ascend950PR_9599 device 0 测量，环境为 CANN `9.3.0~weekly.20261028.01` 和 cannbot-dsl 0.8.4。Transformer 使用 `cann/ops-transformer@888e30e8e8816e0a92b388cecdde0d44d286cd9f` 的 Ascend 950 Release。两版 DSL 与 Transformer 同卡冷 L2 交错采样，每端预热 10 次、采样 50 次。表中耗时为单个计算 kernel 的 `msprof Task Duration` 中位数，单位 µs。

DSL 的 20/20 个场景通过 CPU FP64 golden。Transformer 的 20 个场景均采集到单计算 task 耗时，精度逐行标为失败。仅比较实测中位数，DSL 在 19/20 个场景更低，128 Head 场景为 4.947 对 4.729 µs。这组耗时用于性能诊断。

| 场景 | 布局 | Q/K 物理长度 | Head / dtype | 前版 DSL | 当前 DSL | Transformer | Transformer 精度 | DSL MFU（%） |
| --- | --- | --- | --- | ---: | ---: | ---: | --- | ---: |
| 单 Query | BSND | `1/1/128` | 8 / FP16 | 1.970 | 1.948 | 3.776 | 失败 | 0.0254 |
| 双 batch 尾块 | BSND | `2/9/73` | 8 / FP16 | 3.966 | 3.934 | 5.904 | 失败 | 0.1289 |
| 对齐 | BSND | `1/32/256` | 8 / FP16 | 6.274 | 6.188 | 9.164 | 失败 | 0.5107 |
| 四 batch | BSND | `4/16/512` | 16 / BF16 | 9.662 | 9.636 | 11.337 | 失败 | 2.6240 |
| Prefill | BSND | `1/64/1024` | 16 / FP16 | 14.251 | 13.854 | 14.066 | 失败 | 3.6502 |
| 多 Head | BSND | `1/32/512` | 64 / BF16 | 8.258 | 8.128 | 10.463 | 失败 | 6.2214 |
| 长 KV | BSND | `1/1/4096` | 16 / FP16 | 6.574 | 6.725 | 15.051 | 失败 | 0.4700 |
| 双 batch 长 KV | BSND | `2/1/1152` | 16 / BF16 | 6.334 | 6.552 | 7.010 | 失败 | 0.2713 |
| 长 KV 尾块 | BSND | `1/1/1057` | 16 / FP16 | 4.502 | 4.567 | 6.228 | 失败 | 0.1786 |
| 7 Head | BSND | `1/17/255` | 7 / BF16 | 4.571 | 4.414 | 6.481 | 失败 | 0.3315 |
| 128 Head | BSND | `1/4/256` | 128 / BF16 | 4.978 | 4.947 | 4.729 | 失败 | 1.2777 |
| 不均衡投影 | BSND | `1/36/320` | 64 / BF16 | 7.234 | 7.274 | 9.893 | 失败 | 4.8880 |
| 长序列训练 | BSND | `1/128/2048` | 32 / BF16 | 41.684 | 23.780 | 29.155 | 失败 | 17.0119 |
| 双 batch 长序列 | BSND | `2/48/1536` | 32 / BF16 | 24.640 | 18.977 | 20.413 | 失败 | 11.9914 |
| 96 Head | BSND | `1/6/320` | 96 / FP16 | 4.481 | 4.434 | 5.268 | 失败 | 2.0045 |
| Causal 尾块 | BSND | `1/32/211` | 8 / BF16 | 6.108 | 6.024 | 8.889 | 失败 | 0.4007 |
| Causal 压缩 | BSND | `2/9/129` | 8 / FP16 | 4.039 | 4.037 | 6.119 | 失败 | 0.2184 |
| 变长 | TND | `[3,9] / [65,131]` | 8 / FP16 | 3.496 | 3.465 | 5.678 | 失败 | 0.1530 |
| 变长 Causal 压缩 | TND | `[5,12] / [33,130]` | 8 / BF16 | 3.599 | 3.418 | 5.806 | 失败 | 0.1425 |
| 变长 Causal 压缩长 KV | TND | `[2,5] / [1024,1001]` | 8 / BF16 | 5.954 | 5.840 | 6.605 | 失败 | 0.2655 |

BSND 的长度列为 `B/S1/S2`。TND 的长度列为各 batch 的 Q/K 列表。压缩比为 2，余量为 `[1,0]`。

MFU 按 QK 的有效矩阵乘 FLOPs 计算，全卡 FP16/BF16 稠密峰值均为 530.8416 TFLOP/s。有效 Key 按 mask、变长和稀疏槽位计数，一个乘加计 2 FLOPs。
