# KDA Prolog

融合 Prefill 的 QKV 投影、causal Conv1D/SiLU、Q/K L2Norm、Fa/Fb 投影、gate 激活与分块前缀和、beta 投影与 sigmoid。输出用于消费预处理结果的 ChunkKDA。

## 函数原型

```python
kda_prolog(
    hidden_states,
    qkv_weight,
    conv_weight,
    f_a_weight,
    f_b_weight,
    b_weight,
    conv_state,
    A_log,
    dt_bias,
    cache_indices,
    cu_seqlens,
    initial_state_mode=None,
    conv_prefix_hidden=None,
    *,
    scale=None,
    lower_bound=-5.0,
    rms_eps=1e-6,
    chunk_size=32,
    layout="TND",
    metadata=None,
)
```

设 `H=7168`、`D=128`、`P=N*D`、`K=4`。`B` 为本次活动请求数，`T=cu_seqlens[-1]`。

| 参数 | Shape | dtype | 方向 | 说明 |
|:---|:---|:---|:---|:---|
| hidden_states | `[T,H]` | BF16 | in | TND packed，连续输入。 |
| qkv_weight | `[H,3P]` | BF16/NZ | in | 本地 TP 分片，通道按 Q/K/V 排列。 |
| conv_weight | `[3P,1,K]` 或 `[K,3P]` | BF16/ND | in | 无 bias 的 depthwise 权重；当前执行使用整网已准备的 `[4,3P]`；原始 `[3P,1,4]` 布局已预留，尚未实现。 |
| f_a_weight | `[H,D]` | BF16/NZ | in | Replicated，低秩维度 128。 |
| f_b_weight | `[D,P]` | BF16/NZ | in | 本地 TP 分片。 |
| b_weight | `[H,N]` | BF16/NZ | in | 本地 beta 投影；NZ 存储包含所需的物理 padding。 |
| conv_state | `[pool,K-1+next_n,3P]` | BF16 | in/out | 请求池通常为全局 batch 容量加 1，可大于本次活动 B；slot 0 为 null。Prefill 只更新前 3 行，后续 next_n 行保持不变。 |
| A_log | `[N]` | FP32 | in | 逐 head 的 log 衰减参数。 |
| dt_bias | `[N,D]` | FP32 | in | 逐 head、逐 key channel 偏置。 |
| cache_indices | `[B]` | int32 | in | 请求在 Conv cache 中的槽位；0 不读取或写入 cache，多个请求可以使用 null slot。 |
| cu_seqlens | `[B+1]` | int32 | in | 从 0 开始的累计长度，末项为 T；对应整网 query_start_loc。 |
| initial_state_mode | `[B]` | int32 | in，可选 | 默认全零；1 读取已有 Conv 历史，0 使用零历史；独立于 ChunkKDA 的 FP32 递推初态。 |
| conv_prefix_hidden | `[B,K-1,H]` | BF16 | in，可选 | 接口已预留；目标语义为右对齐、前补零的 prefix hidden，优先于 Conv 历史。当前非 None 明确报不支持。 |
| scale | scalar | float | attr | Q 缩放，默认 `1/sqrt(D)`。 |
| lower_bound | scalar | float | attr | 默认 -5.0，范围 `[-5,0]`。 |
| rms_eps | scalar | float | attr | L2Norm eps，默认 1e-6；当前只实现该默认值，其他值明确报不支持。 |
| chunk_size | scalar | int | attr | gate 前缀周期，支持 32/64，默认 32。 |
| layout | enum | str | attr | 当前仅支持 `"TND"`。 |
| metadata | `[M]` | int32 | in，可选 | 配套 metadata；省略时在当前流异步生成，不增加 Host 回读。 |

四个投影权重仅接受完整的原生 NZ（format 29）Tensor，使用上表的二维 `[in,out]` 逻辑形状；加载模型时完成准备，不在算子调用中转换。N 按模型规格建立编译缓存，T、请求长度和核配额由运行时输入决定。

返回 `(q,k,v,g_cumsum,beta,conv_state)`：Q/K/V 为 BF16 `[T,N,D]`，gate 前缀为 FP32 `[T,N,D]`，beta 为 FP32 `[T,N]`，最后一项与传入的 Conv cache 是同一张量。Q 已乘 scale，K 不缩放；ChunkKDA 直接消费 Q，避免重复缩放。

## Metadata

```python
metadata = kda_prolog_metadata(
    hidden_states,
    qkv_weight,
    conv_state,
    cache_indices,
    cu_seqlens,
    initial_state_mode=None,
    chunk_size=32,
    layout="TND",
)
```

可在调用 Prolog 时显式传入该 metadata。更新算子版本或修改请求长度、cache 索引、Conv 初态标志、chunk_size、核配额后重新生成。设备端的非法长度、索引或重复非 null 槽位会设置 metadata 状态并阻止计算写回；正常路径不回读状态。

## 计算与验证

保留 BF16 投影和 Conv/SiLU 结果边界，在 FP32 中完成 L2Norm、Q 缩放、激活和前缀和。gate 在每条序列的每个 chunk_size 起点从零累计，不能按 packed 存储的全局位置划分。

主投影采用 M256×N256×K64 基本块，AIV 每次消费 128 行。投影按行块交给配对 AIV，Cube 继续后续矩阵乘。实际 Q/K/V 投影的尾行用于下一行块的 Conv 历史，通过设备端就绪通知保证读取顺序；Fa 保留在 L1，供对应行块的 Fb 投影复用。

当前 prefix hidden、原始 Conv 权重布局以及非默认 eps 路径均通过 `NotImplementedError` 明确告知，不能作为已实现功能调用。

```bash
pytest -q test/kda_prolog/test_kda_prolog.py
```

参考使用 Recipe 原生 BF16 GEMM 交接，其余向量计算使用独立 CPU 实现；阈值保持 `atol=rtol=5e-3`。

## 性能

TND `[8192,7168]` 输入，本地 N=12、D=128，固定 32 AIC / 64 AIV。
使用 NZ 投影权重、Conv 权重 `[4,4608]`、Conv cache `[9,10,4608]`，chunk_size=32。

| T | H | N | D | 最小耗时（μs） | 平均耗时（μs） | 中位耗时（μs） | 最大耗时（μs） | aic_mac_ratio |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8192 | 7168 | 12 | 128 | 1435.355 | 1436.383 | 1436.222 | 1437.689 | 93.2% |

采用设备 kernel Task Duration，预热后取 10 个有效样本。
每次预热和采样前均完成 1 GiB 软件 L2 驱逐并同步，驱逐不计时。
计时包含投影、Conv/SiLU、Q/K 归一化、Q 缩放、gate 激活及分 chunk 前缀和、beta sigmoid 与 Conv cache 更新；metadata、Host 分配、通信、Z 投影和后续 KDA 在计时范围之外。
