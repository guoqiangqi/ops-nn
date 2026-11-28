# Sparse Flash MLA Softmax L1 Norm

用主 Attention 的逐 head LSE 恢复选定 Key 的注意力概率，再沿 Query 的 head group 取平均。用于给 Lightning Indexer 梯度提供目标概率。

## 算子介绍

对 Query 行 $i$、head $h$ 和有效输出槽位 $t$，令 $j(i,t)$ 为对应的 Key 坐标，$\alpha$ 为 softmax scale。

$$
p_{i,t} = \frac{1}{N_1}\sum_{h=0}^{N_1-1}
\exp\bigl(\alpha (Q_{i,h} \cdot K_{j(i,t),0}) - \mathrm{LSE}_{i,h}\bigr)
$$

| 特性 | 支持范围 |
| --- | --- |
| 布局 | BSND、TND，Q 和 K 使用相同布局 |
| 数据类型 | Q/K 同为 FP16 或 BF16，LSE 和输出为 FP32 |
| Head | Q 为 1–128 个 head，K 为 1 个 head，D=512 |
| Key 选择 | 稠密 Key 顺序或 `sparse_indices` 的 Top-K 槽位顺序 |
| Mask | `0` 使用全部有效 Key，`3` 使用右下对齐的 causal 前缀 |
| 设备 | Ascend 950 系列，已在 Ascend950PR_9599 验证 |

`sparse_flash_mla_softmax_l1_norm.py` 提供 metadata 和计算入口。稀疏 gather、Cube 点积和 Vector 概率归约在同一个 kernel 内完成。Query 行较少且 Key tile 较多时，空闲核组按 Key 区间并行写回。长序列的稠密路径可让相邻 Query 共享 Key tile，并分给两个 Vector 子核归约。每个 tile 的 head exp 累加在一个 VF 中完成。算子直接使用输入 LSE，因此选定 Key 上的概率和可以小于 1。 [Transformer 源码](https://gitcode.com/cann/ops-transformer/tree/888e30e8e8816e0a92b388cecdde0d44d286cd9f/attention/sparse_flash_mla_softmax_l1_norm)

## 快速开始

在已安装 `cannbotdsl`、`torch` 和 `torch_npu` 的环境中加载 CANN 环境，在仓库根目录运行。业务调用直接传主 Attention 输出的 LSE，下面在 CPU 上构造示例 LSE。

```bash
source /path/to/CANN/set_env.sh
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
```

```python
import math

import torch
import torch_npu

from samples.attention.sparse_flash_mla_softmax_l1_norm.sparse_flash_mla_softmax_l1_norm import (
    sparse_flash_mla_softmax_l1_norm,
    sparse_flash_mla_softmax_l1_norm_metadata,
)

b, s1, s2, heads, dim = 2, 9, 73, 8, 512
q_cpu = (0.1 * torch.randn(b, s1, heads, dim)).half()
k_cpu = (0.1 * torch.randn(b, s2, 1, dim)).half()
scale = 1 / math.sqrt(dim)
scores = torch.einsum("bqhd,bkd->bqhk", q_cpu.float(), k_cpu[:, :, 0].float()) * scale
main_lse = (scores.logsumexp(-1) + math.log(2)).unsqueeze(1).npu()
q, k = q_cpu.npu(), k_cpu.npu()
metadata = sparse_flash_mla_softmax_l1_norm_metadata(q, k)
p = sparse_flash_mla_softmax_l1_norm(q, k, main_lse, metadata=metadata, softmax_scale=scale)
assert p.shape == (b, s1, 1, s2)
```

## 接口说明

### `sparse_flash_mla_softmax_l1_norm_metadata()`

接收 Q、K 和主入口共用的 `layout_q/k`、`cu_seqlens_q/k`、`seqused_q/k`、`mask_mode`、`cmp_ratio`、`cmp_residual_k`。返回设备上的连续 `int32[64]` 调度张量。

### `sparse_flash_mla_softmax_l1_norm()`

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `q` | 必传 | BSND `[B,S1,N1,512]` 或 TND `[T1,N1,512]` |
| `k` | 必传 | BSND `[B,S2,1,512]` 或 TND `[T2,1,512]` |
| `softmax_lse` | 必传 | 主 Attention 的 FP32 归约结果，BSND `[B,1,S1,N1]` 或 TND `[1,T1,N1]` |
| `metadata` | None | metadata 入口的返回值，参数须与本次调用一致 |
| `layout_q / layout_k` | BSND | 支持 BSND 和 TND |
| `cu_seqlens_q / cu_seqlens_k` | None | TND 必传，设备 INT32，物理长度前缀和，首元素为 0，共 `B+1` 个元素 |
| `seqused_q / seqused_k` | None | 设备 INT32，逐 batch 有效长度，默认使用物理长度 |
| `mask_mode` | 0 | 0 为稠密有效区，3 为右下对齐 causal 前缀 |
| `cmp_ratio / cmp_residual_k` | 1 / None | 压缩比 1–128。压缩 causal 传逐 batch 余量，余量在 `[0, cmp_ratio)` |
| `sparse_indices` | None | 设备 INT32，与输出同 shape。有效槽位中索引相对当前 batch，第一个负值或越界索引截断该行 |
| `topk_length` | None | 与 `sparse_indices` 配合，设备 INT32，shape 为 `[B,S1,1]` 或 `[T1,1]`。稀疏 `mask_mode=0` 必传 |
| `softmax_scale` | 1.0 | 有限标量，须与生成主 Attention LSE 时的缩放一致 |
| `max_seqlen_k` | 0 | 稠密 TND 必传，须覆盖各 batch 最大有效 K 长度 |
| 返回值 `p` | — | FP32，BSND `[B,S1,1,width]` 或 TND `[T1,1,width]`，无效区填零 |

稠密 BSND 的 `width=S2`，稠密 TND 的 `width=max_seqlen_k`，稀疏路径使用 Top-K 槽位数。与 [Dense KL Loss Grad](../dense_lightning_indexer_kl_loss_grad/README.md) 联用时，稠密输出可以直接传入，前提是 Key 坐标和有效区一致。稀疏输出须先恢复为稠密 Key 坐标。

## 精度测试

TTK 使用独立 CPU FP64 golden，覆盖 D512 稠密和稀疏路径、FP16/BF16、causal 和非法 mask。TND 联测另覆盖压缩余量、截断索引和填充槽。

在仓库根目录执行，`TTK_ROOT` 指向 ops-test-kit `be8a90e372738a9c785fdcb9d4bfc2c89e6f23a1` 的检出。

```bash
export TTK_ROOT=/path/to/ops-test-kit
test_dir="$PWD/test/attention/sparse_flash_mla_softmax_l1_norm"
export PYTHONPATH="$PWD:$test_dir:$TTK_ROOT:${PYTHONPATH:-}"
cd "$test_dir/ttk"
for suite in stc invalid generalized profiling; do
    python -m ttk e2e -i "ttk_cases_$suite.csv" --plugin ../dsl_l1_cases.py --validate
done
for suite in stc invalid generalized; do
    python -m ttk e2e -i "ttk_cases_$suite.csv" --plugin ../dsl_l1_cases.py \
        --pc 1 --device-whitelist 0 --run 1 --warmup false --task-prof=false
done
```

## 性能对比

在 10090 Ascend950PR_9599 device 0 测量，环境为 CANN `9.3.0~weekly.20261028.01` 和 cannbot-dsl 0.8.4。Transformer 使用 `cann/ops-transformer@888e30e8e8816e0a92b388cecdde0d44d286cd9f` 的 Ascend 950 Release。两版 DSL 与 Transformer 同卡冷 L2 交错采样，每端预热 10 次、采样 50 次。表中耗时为单个计算 kernel 的 `msprof Task Duration` 中位数，单位 µs。

DSL 的 24/24 个场景通过 CPU FP64 golden。Transformer 通过 23 个场景，DSL 在其中 23 个场景的中位数更低。参考精度失败的耗时用于诊断。

| 场景 | 布局 | Q/K 物理长度 | Head / dtype | 前版 DSL | 当前 DSL | Transformer | Transformer 精度 | DSL MFU（%） |
| --- | --- | --- | --- | ---: | ---: | ---: | --- | ---: |
| 单 Query | BSND | `1/1/128` | 8 / FP16 | 2.723 | 2.724 | 5.038 | 通过 | 0.0725 |
| 双 batch 尾块 | BSND | `2/9/73` | 8 / FP16 | 3.278 | 3.349 | 5.184 | 通过 | 0.6055 |
| 对齐 | BSND | `1/32/256` | 8 / FP16 | 5.110 | 5.205 | 6.424 | 通过 | 2.4286 |
| 四 batch | BSND | `4/16/512` | 16 / BF16 | 13.541 | 13.630 | 16.446 | 通过 | 7.4204 |
| Prefill | BSND | `1/64/1024` | 16 / FP16 | 22.745 | 22.795 | 24.598 | 通过 | 8.8735 |
| 多 Head | BSND | `1/32/512` | 64 / BF16 | 10.787 | 10.834 | 12.156 | 通过 | 18.6709 |
| 长 KV | BSND | `1/1/4096` | 16 / FP16 | 8.120 | 8.062 | 52.353 | 通过 | 1.5681 |
| 双 batch 长 KV | BSND | `2/1/1152` | 16 / BF16 | 5.737 | 5.743 | 17.826 | 通过 | 1.2382 |
| 长 KV 尾块 | BSND | `1/1/1057` | 16 / FP16 | 3.853 | 3.832 | 16.724 | 通过 | 0.8513 |
| 7 Head | BSND | `1/17/255` | 7 / BF16 | 3.797 | 3.838 | 6.420 | 通过 | 1.5252 |
| 128 Head | BSND | `1/4/256` | 128 / BF16 | 5.681 | 5.681 | 7.772 | 通过 | 4.4506 |
| 不均衡投影 | BSND | `1/36/320` | 64 / BF16 | 9.159 | 9.204 | 10.168 | 通过 | 15.4514 |
| 长序列训练 | BSND | `1/128/2048` | 32 / BF16 | 79.297 | 50.227 | 78.656 | 通过 | 32.2175 |
| 双 batch 长序列 | BSND | `2/48/1536` | 32 / BF16 | 50.385 | 39.221 | 55.529 | 通过 | 23.2072 |
| 96 Head | BSND | `1/6/320` | 96 / FP16 | 5.466 | 5.406 | 8.591 | 通过 | 6.5771 |
| Causal 尾块 | BSND | `1/32/211` | 8 / BF16 | 5.000 | 5.048 | 6.109 | 通过 | 1.9123 |
| Causal 压缩 | BSND | `2/9/129` | 8 / FP16 | 3.662 | 3.678 | 5.503 | 通过 | 0.9593 |
| 变长 | TND | `[3,9] / [65,131]` | 8 / FP16 | 3.591 | 3.635 | 5.715 | 通过 | 0.5833 |
| 变长 Causal 压缩 | TND | `[5,12] / [33,130]` | 8 / BF16 | 4.169 | 4.112 | 6.186 | 通过 | 0.4741 |
| 变长 Causal 压缩长 KV | TND | `[2,5] / [1024,1001]` | 8 / BF16 | 6.093 | 6.136 | 17.063 | 通过 | 1.0106 |
| Top-K=64 定步长 | BSND | `2/9/256` | 8 / FP16 | 3.810 | 3.824 | 7.561 | 通过 | 0.4650 |
| Top-K=256 定步长 | BSND | `1/16/2048` | 16 / BF16 | 7.402 | 7.465 | 10.179 | 通过 | 1.6934 |
| Top-K=193 乱序重复 | TND | `[4,3] / [1024,769]` | 16 / BF16 | 9.595 | 9.733 | 10.171 | 通过 | 0.4284 |
| Top-K=256 哨兵 | BSND | `1/3/384` | 8 / FP16 | 9.037 | 9.072 | — | 未测 | 0.0325 |

BSND 的长度列为 `B/S1/S2`。TND 的长度列为各 batch 的 Q/K 列表。压缩比为 2，余量为 `[1,0]`。

定步长稀疏从 Key 0 起每隔 2 个槽取一个。乱序稀疏允许重复索引。哨兵仅做两版 DSL 和 golden 的对照。

MFU 按 QK 的有效矩阵乘 FLOPs 计算，全卡 FP16/BF16 稠密峰值均为 530.8416 TFLOP/s。有效 Key 按 mask、变长和稀疏槽位计数，一个乘加计 2 FLOPs。
