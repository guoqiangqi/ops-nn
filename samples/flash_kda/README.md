# FlashKDA

依赖版本：CANNBot-DSL 0.8.0。

基于 CANNBot-DSL 的 Kimi Delta Attention prefill 融合算子，面向 Ascend 950。实现位于 [`flash_kda.py`](flash_kda.py)，配套的 AICPU 调度实现在同目录的 [`flash_kda_metadata.py`](flash_kda_metadata.py)。先生成可复用的 metadata，再由 FlashKDA 消费它并计算序列输出和最终状态。

## 功能说明

算子融合原始 gate 和 beta 的激活、Q/K 行级 L2 normalize，以及完整的 Chunk KDA 计算。令 $\gamma_t=\exp(\sum_{i\le t}g_i)$，每个 64-token chunk 内计算

$$
\tilde K=\gamma\odot K,\quad \bar K=\gamma^{-1}\odot K,\quad
\tilde Q=\operatorname{scale}\cdot(\gamma\odot Q),
$$

$$
T=\operatorname{stril}\!\left(\operatorname{diag}(\beta)\tilde K\bar K^\top\right),\quad
A^{-1}=(I+T)^{-1},\quad
U=A^{-1}\operatorname{diag}(\beta)V,\quad
W=A^{-1}\operatorname{diag}(\beta)\tilde K.
$$

以 $S_0=$ `initial_state`，chunk 间递推状态并生成输出。输入序列不必按 64 对齐，尾块由内核处理。

`flash_kda_metadata(q, v, initial_state, layout_qkv, cu_seqlens=None)` 根据形状、布局、有效长度和当前 stream 的设备核数生成一维 int32 调度张量。它不读取 Q/V/state 的数值，也不计算 attention 输出。调度配置相同时，可在层间复用 metadata；`flash_kda` 只消费该张量，不启动 AICPU。

metadata 生成异步提交，须在生成它的同一 NPU stream 上消费。跨 stream 复用时，应先显式建立 stream 依赖；配置相同并不替代同步。

实现按调度方式分为三个模板，公开入口和 metadata 接口保持一致：

- [`flash_kda_staged.py`](flash_kda_staged.py)：以 chunk group 为单位分阶段计算，阶段间通过 workspace 交换数据。
- [`flash_kda_persistent.py`](flash_kda_persistent.py)：一个核连续处理同一序列头的 chunk，使递推状态驻留。
- [flash_kda_warped.py](flash_kda_warped.py)：固定 producer/consumer 核分工，使 Stage1 供数与 Stage2 消费按 chunk group 重叠。

metadata 的 template="auto" 自动选择模板；template="staged"、template="persistent" 和 template="warped" 可分别请求对应模板。未传 cu_seqlens 时，warped 面向等长 BNSD/BSND；传入 cu_seqlens 时，只有 B=1 且有效长度等于存储长度才可能使用 warped。不可规划时回退 staged，实际路径以 decode_metadata 的结果为准。metadata 必须由同版本的配套模块生成；输入布局、形状、有效长度或设备有效核数改变时应重新生成。

## 快速开始

在仓库根目录设置 `export PYTHONPATH="$PWD/samples:$PYTHONPATH"` 后运行以下示例。`metadata` 是必传参数；`out` 和 `final_state` 是返回值，由算子内部自动分配，不需要显式传入。若使用 TND 布局，还须给 metadata 函数传入 `cu_seqlens`。

```python
import math
import torch
import torch_npu

from flash_kda.flash_kda import flash_kda
from flash_kda.flash_kda_metadata import flash_kda_metadata

B, Nqk, Nv, S, D = 1, 3, 3, 8192, 128
q = torch.randn(B, Nqk, S, D, device="npu", dtype=torch.bfloat16)
k = torch.randn_like(q)
v = torch.randn(B, Nv, S, D, device="npu", dtype=torch.bfloat16)
g = torch.randn_like(v)
beta = torch.randn(B, Nv, S, device="npu", dtype=torch.bfloat16)
initial_state = torch.zeros(B, Nv, D, D, device="npu", dtype=torch.float32)
A_log = torch.randn(Nv, device="npu", dtype=torch.float32)
dt_bias = torch.randn(Nv, D, device="npu", dtype=torch.float32)

metadata = flash_kda_metadata(q, v, initial_state, "BNSD")
out, final_state = flash_kda(
    q, k, v, g, beta, 1 / math.sqrt(D), initial_state,
    A_log, dt_bias, -5.0, "BNSD", metadata,
)
```

## 参数说明

`B` 是 batch 数，`Nqk` 和 `Nv` 分别是 Query/Key 与 Value 头数，`S` 是每条序列的存储长度，`T` 是 packed token 总数，`D=128`。

| 参数 | BNSD shape | 类型 | 说明 |
|:---|:---|:---|:---|
| `q`, `k` | `[B, Nqk, S, D]` | BF16 | 原始 Query/Key；算子内完成 L2 normalize。 |
| `v`, `g` | `[B, Nv, S, D]` | BF16 | Value 与原始 gate；gate 由 `A_log`、`dt_bias`、`lower_bound` 激活。 |
| `beta` | `[B, Nv, S]` | BF16 | 原始写入 logits；算子内执行 sigmoid。 |
| `scale` | 标量 | float | Query/Key 缩放值，常用 `D ** -0.5`。 |
| `initial_state` | `[B, Nv, D, D]` | FP32 | 初始递归状态，最后两维依次为 Dv、Dk。 |
| `A_log` | `[Nv]` | FP32 | 每个 Value 头的 log 时间尺度。 |
| `dt_bias` | `[Nv, D]` | FP32 | gate 偏置。 |
| `lower_bound` | 标量 | float | gate 下界，范围 `[-5, 0]`。 |
| `layout_qkv` | 标量 | string | `"BNSD"`、`"BSND"` 或 `"TND"`。 |
| `metadata` | `[M]` | int32 | 同目录 `flash_kda_metadata` 返回的调度张量，必选。 |

BSND 的 `q/k` 为 `[B,S,Nqk,D]`、`v/g` 为 `[B,S,Nv,D]`、`beta` 为 `[B,S,Nv]`。TND 分别为 `[T,Nqk,D]`、`[T,Nv,D]`、`[T,Nv]`。

metadata 函数接收与主算子相同的 `q`、`v`、`initial_state` 和 `layout_qkv`，另有可选的 `cu_seqlens`。TND 必须传 `cu_seqlens`；BNSD/BSND 可传它指定每条序列的有效长度，不传时每条长度均为 `S`。主算子从 `metadata` 获取序列边界，无需再传 `cu_seqlens`。

## 返回值说明

`flash_kda` 在内部新建输出张量并返回 `(out, final_state)`；metadata 函数返回一维 int32 调度张量。

| 返回值 | Shape | 类型 | 说明 |
|:---|:---|:---|:---|
| `out` | 与 `v` 相同 | BF16 | 序列输出，布局与 `v` 相同；仅 metadata 指定的有效行有定义。 |
| `final_state` | `[B,Nv,D,D]` | FP32 | 最终递归状态；新建张量，不原地修改 `initial_state`。 |

输出内部按 64 个 token 对齐存储，再裁剪为逻辑 shape；非对齐长度下，`out` 可能是非连续视图。

## 约束说明

- 支持 Ascend 950，`Dk = Dv = 128`，`B >= 1`，序列存储长度大于 0；支持 BNSD、BSND 和 packed TND。
- 支持 GQA，要求 `1 <= Nqk <= Nv <= 96`、`Nv % Nqk == 0`。
- Q/K/V/g/beta 为 BF16，`initial_state`、`A_log`、`dt_bias` 为 FP32；`lower_bound` 必须在 `[-5, 0]`。
- 所有公开输入张量必须连续且位于同一设备；`metadata` 必须是一维 int32 张量。BNSD/BSND 的物理 batch 数必须与 `initial_state` 一致。
- TND 的 `cu_seqlens` 必须是同设备、连续的 int32 `[B+1]` 前缀和：首项为 0、末项为 `T`，并严格递增。BNSD/BSND 传入 `cu_seqlens` 时，每条有效长度须在 `[1,S]` 内。

## 精度测试

在仓库根目录运行：

```bash
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python -m pytest -q test/flash_kda/test_flash_kda.py
```

默认容差为 `atol=rtol=5e-3`。

## 文件组织与验证

- flash_kda.py：统一公开入口、AUTO 分派及同文件内的通用、Row32、Pipeline1 和尾块入口。
- flash_kda_metadata.py：三个模板共用的调度与 workspace 规划。
- flash_kda_persistent.py、flash_kda_staged.py、flash_kda_warped.py：三个独立设备模板，尾块处理保留在各自实现中。

标准 AOT 出口保留 flash_kda、staged_flash_kda、persistent_flash_kda；Row32、Pipeline1 与尾块另有同名后缀出口，均保留在对应模板或统一入口文件中。

本目录从当前 master 的 flash_kda_dev 统一整理，计算、精度检查点、buffer、同步和模板选择规则保持原样。相对该实现仅归一文件导入、Torch 注册和 profiler 名称。研究中的候选不包含在本目录。

本版本已完成 AUTO、persistent、staged、warped 的原 184 条验收：108 条动态条件和 4 条独立 Row32 条件通过原双参考 0.005 检查，72 条弱边界无新增失败。整理前后 184 条条件的有效逻辑输出和完整 state 均逐位相同；另有 7 个典型场景的 28 次 workspace 毒化补核通过。实际二进制与栈诊断对象匹配，所有 VF 均在原 6144 B 限制内。

### 32 核性能

2026-11-11，CANNBot-DSL 0.8.0、32 AIC / 64 AIV。比较对象为 master 原正式目录实现与本目录实现。以下为内核 TaskDuration 的中位数：每版 5 次 warmup、7 对随机成对计时，每次目标调用前执行 1 GiB L2 清理，清理耗时不计入内核耗时。Host 分配及 metadata 时间另计。

| B | Nqk=Nv | S | 实际模板 | 原正式版本 (μs) | 本版本 (μs) | 降时 |
|---:|---:|---:|:---|---:|---:|---:|
| 1 | 12 | 64 | AUTO / persistent | 14.370 | 14.115 | +1.77% |
| 1 | 12 | 8192 | staged | 355.621 | 334.094 | +6.05% |
| 1 | 6 | 16384 | warped | 390.703 | 375.845 | +3.80% |
| 1 | 12 | 32768 | AUTO / warped | 1120.978 | 994.130 | +11.32% |
| 1 | 12 | 32769 | AUTO / warped | 1130.453 | 1015.463 | +10.17% |
| 1 | 96 | 2048 | AUTO / persistent | 323.235 | 314.442 | +2.72% |
| 1 | 32 | 2048 | AUTO / persistent | 125.818 | 128.139 | -1.84% |

无 BN 的 B1/N32/S2048 场景存在已确认回归：独立 21 对确认的中位数为 126.567 → 128.747 μs（慢 1.72%），三组各 7 对均偏慢。以上结果只对应所列形状；不能据此声称所有场景均加速。
