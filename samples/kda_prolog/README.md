# KDA Prolog

面向 Prefill 的投影与向量计算融合算子。输入 hidden states、投影权重和 Conv cache，输出可直接供 prepared FlashKDA 使用的 Q/K/V、gate 前缀和 beta，并更新 Conv cache。

## 计算过程

实现与 Recipe 的 QKV → causal Conv1D → SiLU、Fa → Fb 及 beta 投影保持相同的 BF16 结果边界，随后执行 FlashKDA 的 FP32 归一化和激活：

$$
[Q_0,K_0,V_0]=XW_{qkv}^{\top},\qquad F_a=XW_a^{\top},\quad F_b=F_aW_b^{\top},\quad B_0=XW_\beta^{\top}.
$$

QKV 投影结果先转为 BF16，再使用 4 个 tap 做 causal Conv1D 和 SiLU。Conv/SiLU 输出转为 BF16；Q/K 在完整的 128 维上计算 $x/\sqrt{\sum x^2+10^{-6}}$，结果为 BF16，V 保持 BF16。

$$
g_t=\operatorname{lower\_bound}\cdot\operatorname{sigmoid}\!\left(\exp(A_{\log})\odot(F_{b,t}+dt\_bias)\right),\qquad
\beta_t=\operatorname{sigmoid}(B_{0,t}).
$$

gate 和 beta 采用 FP32。gate 沿 token 维求前缀和，在每条序列的每个 64-token chunk 起点重新从零累计，避免长序列全局累计。Query scale 由后续 FlashKDA 应用一次。

Cube 沿 M 轴切为 128 行，每次投影两个完整 head。配对 AIV 分别处理一个 head 的 Conv、归一化或激活；后续投影与前一结果的向量计算流水执行。Fa 每个 M 块只计算一次。独立 metadata 描述序列长度、M 段和 cache 索引，不增加正常路径的 Host 回读或同步。

## 函数原型

```python
kda_prolog_metadata(
    hidden_states,
    qkv_projection_weight,
    conv_state,
    cu_seqlens=None,
    cache_indices=None,
    has_initial_state=None,
)

kda_prolog(
    hidden_states,
    qkv_projection_weight,
    decay_projection_a_weight,
    decay_projection_b_weight,
    beta_projection_weight,
    conv1d_weight,
    conv_state,
    A_log,
    dt_bias,
    lower_bound,
    metadata,
    cu_seqlens=None,
)
```

`H` 为 hidden size，`N` 为 head 数，`D=128`，Fa 的低秩维度为 128。

| 参数 | 形状 | 类型 | 说明 |
|:---|:---|:---|:---|
| `hidden_states` | `[B,S,H]` 或 packed `[T,H]` | BF16 | 连续的输入；H 为 256 的正整数倍。 |
| `qkv_projection_weight` | `[3*N*D,H]` | BF16 | 按 Q、K、V 顺序排列输出通道。 |
| `decay_projection_a_weight` | `[128,H]` | BF16 | Fa 权重。 |
| `decay_projection_b_weight` | `[N*D,128]` | BF16 | Fb 权重。 |
| `beta_projection_weight` | `[N,H]` | BF16 | beta 权重。 |
| `conv1d_weight` | `[4,3*N*D]` | BF16 | 从最早历史到当前 token 的 4 个 tap。 |
| `conv_state` | `[pool,L,3*N*D]`，`L>=3` | BF16 | 原地更新的 Conv cache。读取前 3 行作为历史；按 Native Prefill 语义更新可用的缓存后缀。 |
| `A_log` | `[N]` | FP32 | 每 head 的 log 时间尺度。 |
| `dt_bias` | `[N,D]` | FP32 | gate 偏置。 |
| `lower_bound` | 标量 | float | 有限值，范围 `[-5,0]`。 |
| `cu_seqlens` | `[B+1]` | int32 | packed 输入必传，metadata 与计算调用传入同一张量。 |
| `cache_indices` | `[B]` | int32 | 可选，默认为 `0..B-1`；每个非空序列使用独立有效槽位。 |
| `has_initial_state` | `[B]` | int32 | 可选，默认全零；1 表示读取已有历史，0 表示从零历史开始。 |
| `metadata` | `[M]` | int32 | 同版本配套函数生成的调度张量。 |

支持 `1<=N<=128`、奇数 head、非整块序列和 packed 空序列。所有张量连续且位于同一 NPU。修改形状、有效长度、cache 索引、初始状态标志或 stream 核配额后，应重新生成 metadata；不缓存输入 Tensor。

返回 `(q, k, v, g_cumsum, beta, conv_state)`：BSH 输入对应 Q/K/V/g 的 BSND 形状 `[B,S,N,D]`，packed 输入对应 TND `[T,N,D]`；beta 分别为 `[B,S,N]` 和 `[T,N]`。最后一项与传入的 Conv cache 为同一张量。

## 与 FlashKDA 串接

```python
from kda_prolog.kda_prolog import kda_prolog
from kda_prolog.kda_prolog_metadata import kda_prolog_metadata
from flash_kda.flash_kda_prepared import (
    flash_kda_prepared,
    flash_kda_prepared_metadata,
)

metadata = kda_prolog_metadata(x, wqkv, conv_state, cache_indices=indices,
                              has_initial_state=has_initial)
q, k, v, g_cumsum, beta, conv_state = kda_prolog(
    x, wqkv, wa, wb, wbeta, conv_weight, conv_state, A_log, dt_bias,
    lower_bound, metadata,
)
attention_metadata = flash_kda_prepared_metadata(q, v, initial_state, "BSND")
out, final_state = flash_kda_prepared(
    q, k, v, g_cumsum, beta, 128**-0.5, initial_state, "BSND", attention_metadata,
)
```

prepared 入口使用 staged FlashKDA，跳过已经完成的 Q/K 归一化、gate 激活/cumsum 和 beta sigmoid。原始 `flash_kda` 接口仍接收未处理的 BF16 输入；Prolog 的输出应配合上述 prepared 入口，避免重复处理。

## 精度验证

```bash
pytest -q test/kda_prolog/test_kda_prolog.py
```

独立参考保留 Recipe 的 BF16 投影/Conv 边界，以 FP32 计算卷积、归一化、激活和分块前缀和；使用 FlashKDA 相同的 `atol=rtol=5e-3`。验证覆盖非零历史、长 Conv cache、M 尾块、奇数 head、packed 空序列，以及串接 FlashKDA 后的输出和末态。

## 性能

Ascend 950，36 AIC / 72 AIV，DSL 0.8.0。输入和权重为连续 ND BF16，表中 B 为实际输入 batch。H 同时测量 4096 和 7168；B/S/N/H 均由同一个 AOT 二进制处理。

| H | B | S | N | D | 小算子链路（ms） | Prolog（ms） | 延迟下降 | 加速比 | 独立投影（ms） |
|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 4096 | 1 | 16384 | 96 | 128 | 31.617 | 14.411 | 54.42% | 2.19x | 10.690 |
| 4096 | 8 | 16384 | 12 | 128 | 34.098 | 13.766 | 59.63% | 2.48x | 12.024 |
| 7168 | 1 | 16384 | 96 | 128 | 39.413 | 26.263 | 33.37% | 1.50x | 18.469 |
| 7168 | 8 | 16384 | 12 | 128 | 42.777 | 23.649 | 44.72% | 1.81x | 20.659 |

小算子链路按 Recipe 的运算顺序执行 BF16 Linear、原生 causal Conv1D/SiLU，再补充 Q/K L2Norm、gate 激活/C64 cumsum、beta sigmoid，生成相同的连续输出并更新相同的 cache。原生 Conv1D 的单次通道上限为 16384；N96 的 QKV 共 36864 通道，基线按 Q/K/V 三段调用，包含连续化和 cache 回填费用。N12 使用一次原生 Conv 调用。

使用 NPU Event 测量完整调用区间，包括链路下发形成的设备空隙；编译、metadata 生成及 L2 驱逐在区间之外。每次校验、预热和采样前均完成 1 GiB 软件 L2 驱逐并同步，调用内部保留自然缓存复用。两轮 AB/BA 对照，每组预热 3 次、采样 9 次，表中取组中位数的中位数。

独立投影列只执行相同输入上的 QKV、Fa、Fb 和 beta 四个原生 GEMM，用于观察与投影链路的差距。N12 两组 Prolog 比该参考多约 14.5%；N96 仍有约 35%～42% 的差距，其在 Cube 调度、搬运和 Vector 中的分摊需要进一步测量。

四个完整场景的六项输出均满足原精度阈值：Q/K 最大绝对误差不超过 0.00390625，gate 前缀不超过 2.29e-5，V、beta 与 Conv cache 与本轮小算子基线逐元素一致。25 个 NPU 精度用例及 3 个原 FlashKDA staged 回归用例通过。
