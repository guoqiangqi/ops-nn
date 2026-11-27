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

`sparse_flash_mla_softmax_l1_norm.py` 提供 metadata 和计算入口。稀疏 gather、Cube 点积和 Vector 概率归约在同一个 kernel 内完成。算子直接使用输入 LSE，因此选定 Key 上的概率和可以小于 1。参考实现为固定版本的 Ascend 950 ACLNN 入口。 [Transformer 源码](https://gitcode.com/cann/ops-transformer/tree/888e30e8e8816e0a92b388cecdde0d44d286cd9f/attention/sparse_flash_mla_softmax_l1_norm)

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

在 10090 Ascend950PR_9599 device 0 测量，使用 CANN `9.3.0~weekly.20261028.01`、cannbot-dsl 0.8.4 和 `cann/ops-transformer@888e30e8e8816e0a92b388cecdde0d44d286cd9f` 的 Ascend 950 Release 基线。每个场景预热 10 次，冷 L2 同卡交错采集两端各 50 次。表中为单个主计算 kernel 的 `msprof Task Duration` 中位数。

两端在以下全部场景通过独立 CPU FP64 golden。倍率为 Transformer 耗时除以 DSL 耗时。

| 场景 | 布局 | 物理长度 | Q head 数 | Q/K dtype | Transformer（µs） | DSL（µs） | Transformer / DSL |
| --- | --- | --- | ---: | --- | ---: | ---: | ---: |
| 单 Query | BSND | `1/1/128` | 8 | FP16 | 5.386 | 3.936 | 1.37× |
| 双 batch 尾块 | BSND | `2/9/73` | 8 | FP16 | 5.210 | 4.178 | 1.25× |
| 对齐长度 | BSND | `1/32/256` | 8 | FP16 | 6.754 | 7.813 | 0.86× |
| 四 batch | BSND | `4/16/512` | 16 | BF16 | 16.543 | 24.489 | 0.68× |
| 较长 Query | BSND | `1/64/1024` | 16 | FP16 | 24.474 | 45.212 | 0.54× |
| 多 head | BSND | `1/32/512` | 64 | BF16 | 12.079 | 21.534 | 0.56× |
| 长 KV | BSND | `1/1/4096` | 16 | FP16 | 52.893 | 85.233 | 0.62× |
| Causal 尾块 | BSND | `1/32/211` | 8 | BF16 | 6.107 | 7.413 | 0.82× |
| Causal 压缩，比率 2 | BSND | `2/9/129` | 8 | FP16 | 5.604 | 5.461 | 1.03× |
| 变长序列 | TND | `[3,9] / [65,131]` | 8 | FP16 | 5.718 | 5.439 | 1.05× |
| 变长 Causal 压缩，比率 2 | TND | `[5,12] / [33,130]` | 8 | BF16 | 6.705 | 5.945 | 1.13× |
| 稀疏 Top-K=64 | BSND | `2/9/256` | 8 | FP16 | 7.976 | 10.260 | 0.78× |
| 长 KV Top-K=256 | BSND | `1/16/2048` | 16 | BF16 | 10.758 | 32.499 | 0.33× |

BSND 的物理长度按 `B/S1/S2` 表示，TND 按各 batch 的 Q/K 长度列表表示。压缩场景的余量为 `[1,0]`。变长 Causal 压缩用例的有效 Q/K 长度分别为 `[4,9]` 和 `[31,129]`。稀疏用例选择从 0 起步长为 2 的 Key 索引。

DSL 在 5/13 个场景更快。长 KV 的 Top-K=256 场景差距最大，DSL 为 32.500 µs，Transformer 为 10.758 µs。
