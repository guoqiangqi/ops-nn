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

`dense_lightning_indexer_softmax_lse_v2.py` 提供 metadata 和计算入口。Cube 以低精度输入做 FP32 累加，经片上 RingBuffer 传给同一 kernel 内的 Vector。Vector 按 Key 分块做 ReLU、权重归约和稳定 log-sum-exp。 [Transformer 源码](https://gitcode.com/cann/ops-transformer/tree/888e30e8e8816e0a92b388cecdde0d44d286cd9f/attention/dense_lightning_indexer_softmax_lse_v2)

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

在 10090 Ascend950PR_9599 device 0 测量，使用 CANN `9.3.0~weekly.20261028.01`、cannbot-dsl 0.8.4 和 `cann/ops-transformer@888e30e8e8816e0a92b388cecdde0d44d286cd9f` 的 Ascend 950 Release 基线。每个场景预热 10 次，冷 L2 同卡交错采集两端各 50 次。表中为单个主计算 kernel 的 `msprof Task Duration` 中位数。

DSL 的每个场景均通过 CPU FP64 golden。Transformer 的精度状态逐行注明。

| 场景 | 布局 | 物理长度 | Q head 数 | Q/K dtype | Transformer（µs） | DSL（µs） | Transformer 精度 |
| --- | --- | --- | ---: | --- | ---: | ---: | ---: |
| 单 Query | BSND | `1/1/128` | 8 | FP16 | 3.823 | 2.474 | 失败 |
| 双 batch 尾块 | BSND | `2/9/73` | 8 | FP16 | 6.388 | 4.202 | 失败 |
| 对齐长度 | BSND | `1/32/256` | 8 | FP16 | 8.909 | 7.261 | 失败 |
| 四 batch | BSND | `4/16/512` | 16 | BF16 | 11.169 | 13.246 | 失败 |
| 较长 Query | BSND | `1/64/1024` | 16 | FP16 | 13.368 | 20.098 | 失败 |
| 多 head | BSND | `1/32/512` | 64 | BF16 | 10.409 | 16.052 | 失败 |
| 长 KV | BSND | `1/1/4096` | 16 | FP16 | 15.402 | 36.070 | 失败 |
| Causal 尾块 | BSND | `1/32/211` | 8 | BF16 | 8.697 | 6.934 | 失败 |
| Causal 压缩，比率 2 | BSND | `2/9/129` | 8 | FP16 | 6.961 | 4.509 | 失败 |
| 变长序列 | TND | `[3,9] / [65,131]` | 8 | FP16 | 5.682 | 3.740 | 失败 |
| 变长 Causal 压缩，比率 2 | TND | `[5,12] / [33,130]` | 8 | BF16 | 5.664 | 3.452 | 失败 |

BSND 的物理长度按 `B/S1/S2` 表示，TND 按各 batch 的 Q/K 长度列表表示。压缩场景的余量为 `[1,0]`。变长 Causal 压缩用例的有效 Q/K 长度分别为 `[4,9]` 和 `[31,129]`。

固定 Transformer 基线在 11 个场景均未达到精度门槛。10 个场景出现非有限值，单 Query 场景的有限输出也与 golden 不一致。表中参考耗时用于诊断，同卡性能验收待数值正确的基线。
