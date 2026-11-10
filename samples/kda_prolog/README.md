# KDA Prolog

面向 Prefill 的投影与向量计算融合算子。输入 hidden states、投影权重和 Conv cache，输出Q/K/V、gate 前缀和 beta，并更新 Conv cache。

## 计算过程

实现与 Recipe 的 QKV → causal Conv1D → SiLU、Fa → Fb 及 beta 投影保持相同的 BF16 结果边界，随后执行 FlashKDA 的 FP32 归一化和激活：

$$
[Q_0,K_0,V_0]=XW_{qkv},\qquad F_a=XW_a,\quad F_b=F_aW_b,\quad B_0=XW_\beta.
$$

QKV 投影结果先转为 BF16，再使用 4 个 tap 做 causal Conv1D 和 SiLU。Conv/SiLU 输出转为 BF16；Q/K 在完整的 128 维上计算 $x/\sqrt{\sum x^2+10^{-6}}$，Q 在归一化后乘以 `scale`，默认 $1/\sqrt{128}$；Q/K 结果为 BF16，V 保持 BF16。

$$
g_t=\operatorname{lower\_bound}\cdot\operatorname{sigmoid}\!\left(\exp(A_{\log})\odot(F_{b,t}+dt\_bias)\right),\qquad
\beta_t=\operatorname{sigmoid}(B_{0,t}).
$$

gate 和 beta 采用 FP32。gate 沿 token 维求前缀和，在每条序列的每个 `chunk_size` 起点重新从零累计；支持 32、64，默认 32。下游 ChunkKDA 直接使用已缩放的 Q。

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
    chunk_size=32,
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
    scale=None,
    chunk_size=32,
)
```

`H` 为 hidden size，`N` 为 head 数，`D=128`，Fa 的低秩维度为 128，当前固定 `H=7168`。

| 参数 | 形状 | 类型 | 说明 |
|:---|:---|:---|:---|
| `hidden_states` | `[B,S,H]` 或 packed `[T,H]` | BF16 | 连续的输入；H 固定为 7168。 |
| `qkv_projection_weight` | `[H,3*N*D]` | BF16/NZ | 按 Q、K、V 顺序排列输出通道。 |
| `decay_projection_a_weight` | `[H,128]` | BF16/NZ | Fa 权重。 |
| `decay_projection_b_weight` | `[128,N*D]` | BF16/NZ | Fb 权重。 |
| `beta_projection_weight` | `[H,N]` | BF16/NZ | beta 权重。 |
| `conv1d_weight` | `[4,3*N*D]` | BF16 | 从最早历史到当前 token 的 4 个 tap。 |
| `conv_state` | `[pool,L,3*N*D]`，`L>=3` | BF16 | 原地更新的 Conv cache。读取前 3 行作为历史；按 Native Prefill 语义更新可用的缓存后缀。 |
| `A_log` | `[N]` | FP32 | 每 head 的 log 时间尺度。 |
| `dt_bias` | `[N,D]` | FP32 | gate 偏置。 |
| `scale` | 标量 | float 或 None | Q 的缩放，默认 `128**-0.5`；K 不缩放。 |
| `chunk_size` | 标量 | int | 32 或 64，默认 32；metadata 与计算调用使用相同值。 |
| `lower_bound` | 标量 | float | 有限值，范围 `[-5,0]`。 |
| `cu_seqlens` | `[B+1]` | int32 | packed 输入必传，metadata 与计算调用传入同一张量。 |
| `cache_indices` | `[B]` | int32 | 可选，默认为 `0..B-1`；每个非空序列使用独立有效槽位。 |
| `has_initial_state` | `[B]` | int32 | 可选，默认全零；1 表示读取已有历史，0 表示从零历史开始。 |
| `metadata` | `[M]` | int32 | 同版本配套函数生成的调度张量。 |

支持 `1<=N<=128`、奇数 head、非整块序列和 packed 空序列。所有张量连续且位于同一 NPU。修改形状、有效长度、cache 索引、初始状态标志或 stream 核配额后，应重新生成 metadata；不缓存输入 Tensor。

四个投影权重仅接受原生 NZ（format 29），逻辑形状为上表中的 `[in,out]`。使用完整 Tensor，不传入四维物理存储形状或带偏移子视图。模型加载时完成 NZ 准备，算子内不转换权重。编译缓存按模型 head 数建立；T、序列长度和实际核配额由运行时输入及 metadata 决定。


返回 `(q, k, v, g_cumsum, beta, conv_state)`：BSH 输入对应 Q/K/V/g 的 BSND 形状 `[B,S,N,D]`，packed 输入对应 TND `[T,N,D]`；beta 分别为 `[B,S,N]` 和 `[T,N]`。最后一项与传入的 Conv cache 为同一张量。

## 精度验证

```bash
pytest -q test/kda_prolog/test_kda_prolog.py
```

独立参考保留 Recipe 的 BF16 投影/Conv 边界，以 FP32 计算卷积、归一化、Q 缩放、激活和分块前缀和；使用 FlashKDA 相同的 `atol=rtol=5e-3`。验证覆盖两种 chunk 长度、默认及显式 Q scale、NZ 权重、非零历史、长 Conv cache、M 尾块、奇数 head 和 packed 空序列。

## Gate 输出边界

`g_cumsum` 保持 BSND `[B,S,N,D]` 或 TND `[T,N,D]`，相对每条序列起点，每隔 `chunk_size` 个 token 重置。metadata 记录实际的 32 或 64，计算入口校验该字段和 ABI，避免错误解释前缀坐标。

该周期定义输出前缀的数值坐标。Prolog 独立输出中间结果，下游 ChunkKDA 采用相同 `chunk_size` 解释 gate，直接消费已缩放的 Q，不再重复归一化、激活或 Q 缩放。
