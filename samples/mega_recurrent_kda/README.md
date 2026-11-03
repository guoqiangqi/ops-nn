# mega_recurrent_kda

## 产品支持情况

- Ascend 950。
- TP4、TP8、TP16，对应 `N=24/12/6`；`H=7168`、`D=128`、`P=N*D`。
- 支持 8、16、24、28、32 AIC 配额，AIV 配额至少为 AIC 的两倍。
- 输入支持 BSH 和 TH；每段序列长度为任意正整数，`B<=max_batch`，默认 `max_batch=512`。

## 功能说明

`mega_recurrent_kda` 完成 QKV、decay、beta、output-gate 投影、causal Conv1D + SiLU、Q/K 归一化、recurrent KDA、RMSNorm、output gating 和输出投影，并保存供 Commit 使用的 U、K、decay 记录。实现位于 [`mega_recurrent_kda.py`](mega_recurrent_kda.py)。

算子通过 `state_indices` 读取 PA 状态池。`checkpoint_state` 只读，`conv_state` 和三个记录缓冲区原地更新。接受候选前缀后，由独立的 [`commit_recurrent_kda`](../commit_recurrent_kda/README.md) 更新 checkpoint。

### 输入布局与 TP

| TP | N | P |
|---:|---:|---:|
| 4 | 24 | 3072 |
| 8 | 12 | 1536 |
| 16 | 6 | 768 |

- BSH：`hidden_states=[B,S,H]`，`cu_seqlens=None`。
- TH：`hidden_states=[T,H]`，必须提供 `cu_seqlens=[B+1]`；第 b 段长度为相邻前缀和之差，`T` 为总 token 数。
- 公开接口不要求 B 是 TP 的倍数，S 也不限于 8。
- 等长 S8、`B=model_batch*TP` 且 `model_batch` 为 1～32 时使用原优化调度；其他合法形状使用设备端动态长度路径。

## 实现结构

Mega 与 Commit 各自在算子文件内通过 `InputValidation` 校验输入和保护原位缓冲区；两者共享进程内的调用锁及完成事件，无需额外的校验文件。变长路径按 `SequenceProjectionStage`、`SequenceConvStage` 和 `SequenceRecurrentStage` 组织缓冲区及计算方法，由 `VariableLengthKDAKernel` 负责内核入口和阶段调度。

## 函数原型

```python
def mega_recurrent_kda(
    hidden_states: torch.Tensor,
    qkv_projection_weight: torch.Tensor,
    decay_projection_a_weight: torch.Tensor,
    decay_projection_b_weight: torch.Tensor,
    beta_projection_weight: torch.Tensor,
    output_gate_projection_weight: torch.Tensor,
    output_norm_weight: torch.Tensor,
    output_projection_weight: torch.Tensor,
    conv1d_weight: torch.Tensor,
    conv_state: torch.Tensor,
    checkpoint_state: torch.Tensor,
    replay_u: torch.Tensor,
    replay_k: torch.Tensor,
    replay_decay: torch.Tensor,
    state_indices: torch.Tensor,
    conv_num_accepted_tokens: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    scale: float,
    lower_bound: float,
    rms_norm_eps: float = 1e-5,
    cu_seqlens: torch.Tensor | None = None,
    max_batch: int = 512,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    ...
```

模块路径为 `mega_recurrent_kda.mega_recurrent_kda`。核配额由输入设备当前 stream 决定，不增加 `core_num` 参数。

## 参数说明

C 表示两个 PA 池共同的块数量，L 表示 Conv 缓存行数，R 表示记录的 token 容量；它们均与计算核数无关。R 至少覆盖本轮最长序列。

| 参数名 | 可选/必选 | 描述 | 数据类型/存储 | 维度(shape) |
|:---|:---|:---|:---|:---|
| `hidden_states` | 必选 | BSH 或 TH 输入。 | BF16 / ND | `[B,S,H]` 或 `[T,H]` |
| `qkv_projection_weight` | 必选 | Q/K/V 投影，通道顺序为 Q、K、V。 | BF16 / NZ | `[3*P,H]` |
| `decay_projection_a_weight` | 必选 | decay 第一级投影。 | BF16 / NZ | `[D,H]` |
| `decay_projection_b_weight` | 必选 | decay 第二级投影。 | BF16 / NZ | `[P,D]` |
| `beta_projection_weight` | 必选 | 每个 head 的 beta 投影。 | BF16 / NZ | `[N,H]` |
| `output_gate_projection_weight` | 必选 | output-gate 投影。 | BF16 / NZ | `[P,H]` |
| `output_norm_weight` | 必选 | 各 head 共享的 RMSNorm 权重。 | FP32 / ND | `[D]` |
| `output_projection_weight` | 必选 | 将 gated 输出映射回隐藏维度。 | BF16 / NZ | `[H,P]` |
| `conv1d_weight` | 必选 | Q/K/V 的 K=4 Conv 权重。 | BF16 / ND | `[4,3*P]`、`[3,N,4,D]` 或 `[3,4,D]` |
| `conv_state` | 必选 | PA Conv 状态池，输入并原地输出。 | BF16 / ND | `[C,L,3*P]` |
| `checkpoint_state` | 必选 | PA checkpoint 状态池，只读。 | FP32 / ND | `[C,N,D,D]` |
| `replay_u` | 必选 | 保存递推更新量 U，原地输出。 | FP32 / ND | `[max_batch,N,R,D]` |
| `replay_k` | 必选 | 保存归一化 key，原地输出。 | FP16 / ND | `[max_batch,N,R,D]` |
| `replay_decay` | 必选 | 保存递推衰减因子，原地输出。 | FP32 / ND | `[max_batch,N,R,D]` |
| `state_indices` | 必选 | 每个逻辑 batch 在两个 PA 池中的槽号。 | int32 / ND | `[B]` |
| `conv_num_accepted_tokens` | 必选 | 选择已有 Conv 历史窗口。 | int32 / ND | `[B]` |
| `A_log` | 必选 | 每个 head 的 log decay 参数。 | FP32 / ND | `[N]` |
| `dt_bias` | 必选 | 每个 head、通道的 decay bias。 | FP32 / ND | `[N,D]` |
| `scale` | 必选 | 有限的 query scale，常用 `128**-0.5`。 | float，运行时 FP32 | - |
| `lower_bound` | 必选 | decay gate 下界，范围 `[-5,0]`。 | float，运行时 FP32 | - |
| `rms_norm_eps` | 可选 | 输出 RMSNorm epsilon，默认 `1e-5`。 | float，运行时 FP32 | - |
| `cu_seqlens` | 条件必选 | TH 的严格递增序列长度前缀和；BSH 必须为 None。 | int32 或 int64 / ND | `[B+1]` |
| `max_batch` | 可选 | 记录缓冲区 batch 容量，默认 512。 | 正整数 | - |

## 返回值说明

显式返回 `(out, conv_state, replay_u, replay_k, replay_decay)`：

- `out` 为连续 BF16 Tensor，与 `hidden_states` 的 shape 相同，位于同一 NPU。
- 后四项分别与同名输入共享存储，为原位输出。
- `checkpoint_state` 不在输出中，调用前后保持不变。

## 约束说明

- 所有 Tensor 必须位于同一 NPU，参数类型必须为普通 `torch.Tensor`；Parameter 输入先 `.detach()`。
- 六个投影权重使用 `FRACTAL_NZ`；其余 Tensor 使用 ND。除两个 PA 池外，Tensor 必须连续。
- PA 池仅允许第 0 轴非连续，其余轴连续。第 0 轴 stride 不得导致块重叠；两个池的实际 `stride(0)` 分别传入 kernel，可以不同。
- `state_indices` 范围为 `[0,C)`，同一次调用互不重复。槽 0 是普通有效槽。
- TH 的前缀和首项为 0、末项为 T，严格递增；每段长度为正，总 token 数小于 `2**31`。BSH 不得传入非 None 的前缀和。
- `L>=最长序列长度+2`，`R>=最长序列长度`；`max_batch` 为正整数且不小于 B。
- `scale`、`lower_bound`、`rms_norm_eps` 必须可表示为有限 FP32；epsilon 转为 FP32 后须为正的正规数，至少为 `2**-126`。Q/K 归一化固定使用 `1e-6`。
- 可写状态和记录缓冲区不得与其他输入重叠，也不得设置 `requires_grad=True`。
- 接口用于推理；不支持 NPU graph capture。

### 状态池和记录语义

每个 batch 通过同一个 `state_indices[b]` 访问 Conv 和 checkpoint 池。Conv 历史起点为 `max(conv_num_accepted_tokens[b]-1,0)`，读取 3 行；计数范围为 `[0,L-2]`。算子将所选历史的最后两行写回 `[0:2]`，本轮 raw QKV 的 BF16 值写入 `[2:length+2]`。

三个 replay 缓冲区按逻辑 batch 寻址，只写 `[b,:,0:length[b],:]`，不按 PA 槽号寻址。未选状态槽、PA 间隙、未使用 batch 和记录尾部保持原值。记录必须在下一轮覆盖前交给 Commit 使用。

## 调用示例

从仓库根目录导入时设置 `PYTHONPATH=samples`。以下变量按参数表准备，六个投影权重预先转换为 NZ：

```python
import torch
import torch_npu
from mega_recurrent_kda.mega_recurrent_kda import mega_recurrent_kda


def to_nz(weight):
    value = weight.detach().to(device="npu", dtype=torch.bfloat16).contiguous()
    return torch_npu.npu_format_cast(value, torch_npu.Format.FRACTAL_NZ)


out, conv_state, replay_u, replay_k, replay_decay = mega_recurrent_kda(
    hidden_states=hidden_states,
    qkv_projection_weight=to_nz(qkv_weight),
    decay_projection_a_weight=to_nz(decay_a_weight),
    decay_projection_b_weight=to_nz(decay_b_weight),
    beta_projection_weight=to_nz(beta_weight),
    output_gate_projection_weight=to_nz(output_gate_weight),
    output_norm_weight=output_norm_weight,
    output_projection_weight=to_nz(output_weight),
    conv1d_weight=conv1d_weight,
    conv_state=conv_state,
    checkpoint_state=checkpoint_state,
    replay_u=replay_u,
    replay_k=replay_k,
    replay_decay=replay_decay,
    state_indices=state_indices,
    conv_num_accepted_tokens=conv_num_accepted_tokens,
    A_log=A_log,
    dt_bias=dt_bias,
    scale=128**-0.5,
    lower_bound=-5.0,
    cu_seqlens=None,  # BSH；TH 输入时传对应的 [B+1] 前缀和
    max_batch=max_batch,
)
```

权重转换应在初始化时完成并复用。需要指定有效核配额时，由调用方通过 `torch.npu.set_stream_limit` 设置当前 stream；输入就绪及结果读取前应正确同步 stream。

## 编译与精度测试

需要可用的 CANN、CANNBot-DSL、PyTorch 和 torch_npu 环境。在仓库根目录运行：

```bash
PYTHONPATH=samples python -c 'from mega_recurrent_kda.mega_recurrent_kda import export_mega_recurrent_kda; export_mega_recurrent_kda()'
python -B -m pytest -q test/mega_recurrent_kda/test_mega_recurrent_kda.py
```

Native 导出名为 `mega_recurrent_kda`、`mega_recurrent_kda_tp8`、`mega_recurrent_kda_tp4`，分别对应 TP16、TP8、TP4。应用使用 checked Python 入口；原生导出的工作区参数属于内部 ABI。

测试覆盖 BSH/TH、不同正序列长度、TP4/8/16、PA 第 0 轴步长、原位输出别名、checkpoint 只读和非法参数拒绝。文件保留独立 CPU FP32/FP64 参考；当前 NPU pytest 使用 FP32 参考。一般容差为 `atol=rtol=0.005`，模型 batch 为 1 的 S8 输出使用 `atol=5e-5, rtol=0.005`；不可变区域使用零容差。使用 `-m functional` 或 `-m interception` 分别选择功能和拦截用例。

## 确定性计算

精度测试按数值容差校验，不承诺与 CPU 逐位一致。

## 调度优化与历史性能

本实现迁移了目标分支 `a84938c` 的 TP8 checkpoint 双缓冲、head 流水、辅助投影分块选择和输出投影尾块均衡。checkpoint 预取通过 `state_indices` 与实际第 0 轴步长寻址；Replay 保持 `[max_batch,N,R,D]` 布局和 FP32 U。投影已恢复上游普通 FP32 硬件累加，移除了此前新增的补偿部分和与补偿缓冲区。其他序列长度和 TH 输入继续使用现有动态路径。

以下数据和验证结论来自目标分支旧 ReplaySSM 接口，仅作为历史记录。该接口使用固定 S=8、连续 recurrent_state 和 FP16 U；这些结果不代表当前 PA / FP32 U 接口的实测性能或精度，本次合并未重新采集性能。

### 目标分支历史记录


测试设备为 Ascend 950DT（32 AIC / 64 AIV），CANNBot-DSL 0.8.0 发布包，
PyTorch 2.12.0 / torch_npu 2.12.0，Python 3.12。

32 AIC 覆盖 TP4/8/16 × 模型 batch 1～32 的全部 96 个 shape；另测模型 batch 1/8/16/32 的
8/16/24/28 AIC 配额，共 144 个性能点。每点使用相同输入交错采集两版各 20 次样本；每次先恢复状态，
再驱逐 224 MiB L2。仅统计 Verify mixed kernel，状态恢复、清 L2、编译、采集导出及后续 Replay Commit 不计入。
表中核数为 AIC 数，AIV 配额为其两倍。

32 AIC 下，TP8 的辅助投影按任务数选择 N64/N128 和 M64/M128 基本块，保证并行 Beta/Fa 阶段每核最多执行一个任务。
辅助权重使用普通 L2 缓存；常规后端使用 M64/N256、K256 的 OProj，大行块后端使用 M256/N224，
将 7168 个输出通道均分给 32 个 AIC。KDA 递推算术和公开接口保持不变，所有支持的 TP、batch 和核数配额
复用一个 Native provider，无逐 shape 的导出配置。

代表点设备耗时均值如下，单位 μs：

| TP | 模型 batch | 算子 batch | 8 AIC avg μs | 16 AIC avg μs | 24 AIC avg μs | 28 AIC avg μs | 32 AIC avg μs |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 1 | 4 | 257.187 | 165.754 | 171.825 | 169.551 | 124.587 |
| 4 | 8 | 32 | 1051.250 | 563.626 | 451.493 | 405.395 | 324.925 |
| 4 | 16 | 64 | 2037.477 | 1046.215 | 800.180 | 647.782 | 504.429 |
| 4 | 32 | 128 | 4011.590 | 2032.752 | 1483.157 | 1215.638 | 950.677 |
| 8 | 1 | 8 | 192.379 | 128.476 | 122.226 | 118.618 | 92.331 |
| 8 | 8 | 64 | 1046.555 | 561.511 | 421.086 | 388.520 | 267.268 |
| 8 | 16 | 128 | 2028.991 | 1056.574 | 768.682 | 649.981 | 481.050 |
| 8 | 32 | 256 | 4031.232 | 2049.517 | 1420.064 | 1224.691 | 905.412 |
| 16 | 1 | 16 | 160.270 | 115.154 | 82.129 | 77.974 | 70.806 |
| 16 | 8 | 128 | 979.297 | 487.581 | 361.235 | 312.858 | 275.269 |
| 16 | 16 | 256 | 1934.681 | 937.788 | 665.825 | 575.239 | 498.517 |
| 16 | 32 | 512 | 3845.752 | 1849.745 | 1267.552 | 1106.225 | 938.110 |

TP16 模型 batch 1 / 24 AIC 额外执行两轮各 80 次、互换起始次序的复测；上表该点合并全部 180 次样本。
其均值约比同轮基线慢 0.835 μs（1.03%）；其余点最大变慢低于 0.8%。32 AIC 的全部 96 点最大变慢为 0.74%。

同环境基线 `aa86b5f` 与目标分支原实现的 TP8 目标点对照：

| TP | 模型 batch | 基线 μs | 当前 μs | 耗时降低 |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 8 | 278.330 | 267.268 | 3.97% |
| 8 | 16 | 492.659 | 481.050 | 2.36% |

验证完成 480 个 shape/配额组合的独立 CPU golden 检查，以及 24 项 NPU pytest，均无失败或跳过。
144 个性能点的两版输出、Conv 和 U/K/decay 记录逐位一致。Native require 模式的运行缓存未产生 JIT 二进制，
ReplaySSM 仅有一个 Native variant。完整统一编译用时 522.112 秒（8 分 42 秒）。
