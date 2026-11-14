# mega_recurrent_kda

`mega_recurrent_kda` 融合投影、causal Conv1D/SiLU、KDA 递推、RMSNorm、输出门控及输出投影。
它读取 PA checkpoint，原地更新 Conv 池和三个 replay 池；接受候选前缀后，由 Commit 更新 checkpoint。

## 维度定义

| 符号 | 含义 |
|---|---|
| `B` | 本次调用的逻辑 batch 数，由输入或 `state_indices` 长度确定。 |
| `block_num` | PA 池的块数量，由张量第 0 轴确定；不是函数入参，也不是计算核数。 |
| `N` | 当前 TP 的 head 数。 |
| `D` | head 维度，当前实现固定为 `D=128`。 |
| `H` | hidden 维度，当前实现固定为 `H=7168`。 |
| `P` | 投影通道数，`P=N*D`。 |
| `seq_len` | BSH 输入本轮的实际序列长度。 |
| `total_tokens` | TH 输入的总 token 数。 |
| `S` | replay 池每个块的 token 容量，至少覆盖本次最长序列；可大于 `seq_len`。 |
| `L` | Conv 池每个块的缓存行数，至少覆盖本次最长序列长度加 2。 |

| TP | N |
|---:|---:|
| 4 | 24 |
| 8 | 12 |
| 16 | 6 |

[mega_recurrent_kda.py](mega_recurrent_kda.py) 管理公开接口、输入校验、TP 调度、
主投影分块几何、内核下发、工作区和编译缓存。
[mega_recurrent_kda_frontend.py](mega_recurrent_kda_frontend.py) 实现 MX QKV 权重准备、主投影、卷积和辅助投影阶段。
[mega_recurrent_kda_backend.py](mega_recurrent_kda_backend.py) 实现递推计算、任务映射、记录发布、
门控和输出投影。
[mega_recurrent_kda_common.py](mega_recurrent_kda_common.py) 提供 PA 池视图和寻址、
逻辑 batch 切片、物理存储展平以及通用投影原语。
核数配额、任务数、预取 token 和同步标志采用各自的语义常量，彼此不混用。
等长 8 或 4、且 `B=TP*model_batch`、`model_batch` 在 1～32 内时，选择对应优化路径；
其他合法形状使用变长路径。支持的有效计算核配额为 8、16、24、28、32 AIC，AIV 至少为 AIC 的两倍。

## 流水协议与 TP 几何

模型 batch 为 `b` 时，算子 batch `B=b*TP`，head 数 `N=96/TP`，投影行数
`R=B*seq_len`，投影宽度 `P=N*D`。递推的 `B*N=96*b` 不随 TP 变化，
而投影形状、权重大小和可驻留数据量随 TP 变化。核数配额还决定每波任务数和同步参与者。

| 层次 | 协议 | 当前实现 |
|---|---|---|
| 前端 | 分阶段任务池 | 通用 S4 先执行 QKV/Z 与 Conv，再执行辅助投影。`_S4StagedPipeline` 管理阶段间同步，投影和辅助阶段的资源由各 TP 提供。 |
| 前端 | 主辅投影分核 | TP8 `S4ParallelSchedule` 在一个行块内划分 QKV/Z 与 Beta、Fa/Fb 任务。 |
| 前端 | 窗口流水与 Z 后移 | TP4 `_DelayedProjectionSchedule`、TP8 `_HeadStreamSchedule`、TP16 `_ResidentDelayedZSchedule` 在各自窗口内重叠 Z 与递推。 |
| 后端 | 完整行块发布 | 通用 S4 `S4BackendSchedule` 按完整行块发布；TP16 的 S4 输出阶段可驻留权重。 |
| 后端 | head 分组发布 | TP4/TP8 `_HeadPanelBackend` 和 TP8 `_HeadStreamSchedule` 分组交付结果，输出投影跨组保留累加器。 |

后端的递推算术包含 Q/K 归一化、衰减与 Beta 激活、delta 计算和状态更新。
S4 顶层阶段编排由统一入口文件维护，各 TP 沿用原有的分块、配额和特殊路径。

TP8 S4 在 32 AIC、模型 batch 1～16 下使用同一 Native provider。模型 batch 1、2
保留原有 N128 主辅并行 device 路径；模型 batch 3～8 在每 32 个实际 batch 的窗口内
按 head 对发布结果，OProj 以 N224 分配 32 个输出列块，并保留 FP32 累加器；模型
batch 9～16 按 R128/R256 发布输出，并使用双槽 checkpoint 预取。前端分块与辅助
任务轮转由运行时整数参数选择。BF16 路径每次调用只启动一个 mixed kernel；MX 路径在同一个编译入口中先启动 AIV 权重准备核，再启动该 mixed kernel。

TP8 S4 的 profiling 显式声明全部输入及返回张量，并省略内部工作区。hidden/out
显示 `[B,4,7168]`；Conv、checkpoint、U/K/decay 显示原始 PA 池逻辑维度，Native
参数规格保留各池实际 stride 和 dtype。Conv 权重使用公开接口支持的规范化
`[3,N,4,128]` 布局。使用 PyTorch profiler 时启用 `record_shapes=True` 采集形状。

新增的 `mega_recurrent_kda_s4.py` 只组织任务、搬运和发布协议；PA 公共访问器同时
接受逻辑池视图与原有展平视图。递推、Q/K 归一化、RMSNorm/gating 继续复用现有定义。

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
    mx_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    ...
```

`A_log` 是规定的接口参数名，作为命名规范的例外，在 Python 原型、Torch schema 和调用中保持原样。

接口不接收 `block_num` 或 `max_batch`。计算核配额自动读取当前 stream；需要限核时，由调用方设置 stream limit。

## 参数与存储布局

| 参数 | 类型/格式 | shape | 语义 |
|---|---|---|---|
| `hidden_states` | BF16 / ND | `[B,seq_len,H]` 或 `[total_tokens,H]` | BSH 或 TH 输入。 |
| `qkv_projection_weight` | BF16 / NZ 或 E4M3、E5M2 / ND | `[3*P,H]` | BF16 权重直接计算；两种 FP8 权重必须同时传入 `mx_scale`。 |
| `mx_scale` | E8M0/uint8 / ND 或 None | `[3*P,H/32]` 或 `[3*P,H/64,2]` | E8M0 指数字节，每 32 个输入通道共享一个 scale；BF16 路径必须为 None。 |
| `decay_projection_a_weight` | BF16 / NZ | `[D,H]` | 第一级 decay 投影。 |
| `decay_projection_b_weight` | BF16 / NZ | `[P,D]` | 第二级 decay 投影。 |
| `beta_projection_weight` | BF16 / NZ | `[N,H]` | beta 投影。 |
| `output_gate_projection_weight` | BF16 / NZ | `[P,H]` | 输出门控投影。 |
| `output_norm_weight` | FP32 / ND | `[D]` | 输出 RMSNorm 权重。 |
| `output_projection_weight` | BF16 / NZ | `[H,P]` | 输出投影。 |
| `conv1d_weight` | BF16 / ND | `[4,3*P]`、`[3,N,4,D]` 或 `[3,4,D]` | Conv 权重，卷积核长度为 4。 |
| `conv_state` | BF16 / ND | `[block_num,L,3*P]` | PA Conv 池，原地更新。 |
| `checkpoint_state` | FP32 / ND | `[block_num,N,D,D]` | PA checkpoint 池，只读。 |
| `replay_u` | FP32 / ND | `[block_num,N,S,D]` | PA U 记录池，原地更新。 |
| `replay_k` | FP16 / ND | `[block_num,N,S,D]` | PA 归一化 K 记录池，原地更新。 |
| `replay_decay` | FP32 / ND | `[block_num,N,S,D]` | PA decay 记录池，原地更新。 |
| `state_indices` | int32 / ND | `[B]` | 每个逻辑 batch 在五个池中共用的块号。 |
| `conv_num_accepted_tokens` | int32 / ND | `[B]` | 选择 Conv 历史窗口的计数。 |
| `A_log` | FP32 / ND | `[N]` | log decay 参数。 |
| `dt_bias` | FP32 / ND | `[N,D]` | decay bias。 |
| `scale` | FP32 scalar | — | 有限 query scale，常用 `D**-0.5`。 |
| `lower_bound` | FP32 scalar | — | decay gate 下界，在 `[-5,0]` 内。 |
| `rms_norm_eps` | FP32 scalar | — | 输出 RMSNorm epsilon，默认 `1e-5`。 |
| `cu_seqlens` | int32/int64 / ND | `[B+1]` 或 None | TH 的序列前缀和；BSH 必须为 None。 |

## PA 寻址与原位语义

五个池的块数一致，三个 replay 池的完整 shape 一致。
五个池均允许第 0 轴非连续，其余轴必须连续；每个池的 `stride(0)` 分别读取和传递，彼此可以不同。
第 0 轴步长必须不小于单个块的元素数，不允许块之间重叠。

逻辑 batch `b` 访问 `slot=state_indices[b]`。Conv、checkpoint 和 U/K/decay 都使用此块号，
不是用 `b` 直接访问 replay 池。块号在 `[0,block_num)` 内，同一次调用互不重复，块 0 是普通有效块。

记录池中的元素偏移以各自 dtype 的元素为单位：

```text
slot * replay.stride(0) + (head * S + token) * D + channel
```

Mega 只写所选记录块的有效 token 前缀。未选块、PA 间隙、有效序列以外的记录尾部保持不变。
checkpoint 始终只读。Conv 历史起点为 `max(conv_num_accepted_tokens[b]-1,0)`，读取 3 行；
计数必须在 `[0,L-2]` 内。所选历史的最后两行写回 Conv 块的前两行，本轮 raw QKV 写入随后各行。

## 输入约束

- 所有 Tensor 在同一 NPU，使用普通 Tensor；Parameter 应先 `.detach()`。
- 六个投影权重预先转换为 NZ；其余输入使用 ND。五个 PA 池以外的 Tensor 必须连续。
- TH 前缀和首项为 0、末项为 `total_tokens`，严格递增；每段长度为正。
- `S` 覆盖本次最长序列，`L` 至少为本次最长序列长度加 2。
- writable 池不得与其他输入的有效存储区重叠，也不得设置 `requires_grad=True`。
- `scale`、`lower_bound`、`rms_norm_eps` 必须可表示为有限 FP32；epsilon 必须为正的正规 FP32 数。
- 接口用于推理；共享调用锁和完成事件保护工作区及池的复用。

## 图模式说明

本文的图捕获指 `torch_npu.npu.NPUGraph` / `torch_npu.npu.graph` 使用的 ACL Graph 流捕获机制。
Host 校验控制张量的形状、dtype 等元数据。调用方负责确保实际执行的块号在范围内且互不重复，accepted 值合法。
捕获期间可以用重复的 0 占位，重放前须写入合法块号。捕获期间跳过 TH 前缀值校验及包装层的事件等待和记录。
编译和工作区预热须在捕获前完成，
调用方负责图与共享工作区的生命周期和串行使用。TH 路径仍读取 `cu_seqlens` 到主机以选择执行路径，
本次调整未适配 TH 捕获，也未改变内核对索引的处理。

代码中的 `torch.library` 注册和 `substitute_in_graph` 用于 PyTorch 算子分发、Meta 推导以及
TorchDynamo 计算图中的函数替换；这些注册和捕获期间的校验跳过不代替实际硬件上的捕获与重放验收。

## 调用示例

下例展示各池不同的第 0 轴步长；投影权重和其他参数按上表准备。

```python
from mega_recurrent_kda.mega_recurrent_kda import mega_recurrent_kda

B, block_num, N, D = 2, 6, 12, 128
seq_len, S, L = 4, 8, 10
P = N * D
device = hidden_states.device

conv_state = torch.zeros(2*block_num, L, 3*P, dtype=torch.bfloat16, device=device)[::2]
checkpoint_state = torch.zeros(3*block_num, N, D, D, dtype=torch.float32, device=device)[::3]
replay_u = torch.zeros(2*block_num, N, S, D, dtype=torch.float32, device=device)[::2]
replay_k = torch.zeros(3*block_num, N, S, D, dtype=torch.float16, device=device)[::3]
replay_decay = torch.zeros(4*block_num, N, S, D, dtype=torch.float32, device=device)[::4]
state_indices = torch.tensor([5, 0], dtype=torch.int32, device=device)

out, conv_state, replay_u, replay_k, replay_decay = mega_recurrent_kda(
    hidden_states=hidden_states,
    qkv_projection_weight=qkv_projection_weight,
    decay_projection_a_weight=decay_projection_a_weight,
    decay_projection_b_weight=decay_projection_b_weight,
    beta_projection_weight=beta_projection_weight,
    output_gate_projection_weight=output_gate_projection_weight,
    output_norm_weight=output_norm_weight,
    output_projection_weight=output_projection_weight,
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
    scale=D**-0.5,
    lower_bound=-5.0,
)
# 第一个请求的记录写入块 5，第二个请求的记录写入块 0。
```

返回的后四项就是同名输入对象。Commit 应使用本轮生成的记录及相同 `state_indices`。
Native 仅保留统一导出入口 `mega_recurrent_kda`，按 TP16、TP8、TP4 顺序导出；
每个 TP 分别导出 BF16、E4M3、E5M2 三种权重路径的 S8、S4、变长变体，合计二十七个编译入口，每个仅导出一次。
打包时包含统一入口、三个 TP 文件以及公共辅助、递推基本块和流水编排模块，支持包内导入及平铺源码加载。各 TP 的 Kernel profile 标识保持不变。原生工作区、PA 步长等参数属于内部 ABI，不属于公开接口。

### 入口职责

`InputValidation` 负责参数和存储约束校验，`KDAExecutionGuard.serialized` 负责调用串行化、前次异步事件等待和对象引用保留。Mega 与 Commit 继续共享同一把锁和待完成事件状态。各 TP 文件保留自身的调度、缓冲区分配、工作区和编译缓存。

## MXFP8 / BF16 路径（E4M3 与 E5M2）

运行环境为 `wjf_dsl080` 中的 `cannbot-dsl==0.8.0`。新增参数 `mx_scale` 位于公开函数和 Torch schema 的末尾，默认 None，原 BF16 调用方式保持兼容。

```python
# bf16_arguments 包含原有 MegaKDA 参数，QKV 为 BF16 NZ。
result_b = mega_recurrent_kda(**bf16_arguments)  # mx_scale=None

# 只替换同源 QKV 权重，其他输入及其精度保持一致。
mx_arguments = dict(bf16_arguments, qkv_projection_weight=qkv_fp8_nd)  # E4M3 or E5M2
result_a = mega_recurrent_kda(**mx_arguments, mx_scale=scale_e8m0_nd)
```

权重准备时可使用 frontend 的 `quantize_qkv_mxfp8`：

```python
from mega_recurrent_kda.mega_recurrent_kda_frontend import quantize_qkv_mxfp8
qkv_fp8, mx_scale = quantize_qkv_mxfp8(qkv_bf16, dtype=torch.float8_e5m2)
# E5M2 defaults to scale_alg=1; E4M3 keeps scale_alg=0.
result = mega_recurrent_kda(**dict(bf16_arguments, qkv_projection_weight=qkv_fp8), mx_scale=mx_scale)
```

该准备函数在模型加载时运行，支持原 BF16 ND/NZ 权重。E5M2 使用向上选取的非溢出 E8M0 scale，
避免默认指数选择导致部分 group32 峰值饱和。需要兼容历史编码时可显式传 `scale_alg=0`。
必须从同一份原始 BF16 重新生成 **payload 和 scale 两者**；仅修改已量化权重的 scale 不等价。
推理入口、AIV 标准反量化和 BF16 后端保持不变。已有 E5M2/scale 输入不被自动重写，
原始量化误差预算仍需对实际权重/输入验收。

两条路径都经过 `InputValidation`、相同 TP/序列长度调度和 BF16 后端。MX 路径的
各 TP 的 S4/S8/变长 kernel 同时保留 BF16 `run` 与新增的 `run_mxfp8` 真实编译入口：
它们接收 FP8 QKV、`mx_scale`、内部 BF16 NZ workspace 及其地址，先调用 frontend 的
AIV 解码核，再在同一 Host 入口中直接下发相同的 BF16 device kernel。调用方无需先调用辅助函数或做格式转换。

AIV 按 16x256 个元素分块读取 ND QKV，并按 group32 读取 scale；计算
`BF16(decode_FP8(qkv[o,i]) * 2**(uint8(mx_scale[o,i//32])-127))`，按 NZ 的
`[H/16,(3*P)/16,16,16]` 物理顺序写入内部 BF16 allocation。scale 的 paired 布局
仅打包相邻两个 group32 指数字节，展平后语义相同。
`torch.float8_e4m3fn` 使用 4 位指数、3 位尾数、bias 7；`torch.float8_e5m2` 使用
5 位指数、2 位尾数、bias 15。格式从公开 QKV dtype 在编译时确定，不新增公开开关。
两种格式的正负零、subnormal、NaN，以及 E5M2 的正负 Inf、E8M0 字节 255
均在 AIV 上显式处理；不支持 E5M2FNUZ 或 E4M3FNUZ 的字节语义。

BF16、E4M3、E5M2 使用独立编译句柄缓存；两种 FP8 的 uint8 ABI 相同，但格式专用的解码程序不能混用。仅缓存句柄与 workspace 分配，不缓存反量化内容；
每次 MX 调用和图重放都读取当前 FP8 权重和 `mx_scale`，权重或 scale 原位更新会生效。
workspace 生命周期沿用原有串行化/事件保护；第一次调用先 warmup，再捕获图。
支持 TP4/8/16 及 S4、S8、变长路由，hidden states 和其余权重不量化。

`test/mega_recurrent_kda/test_mega_recurrent_kda.py` 统一包含参数拦截、Meta 路径、
两种格式各自全部 256 种编码的独立 CPU 解码参考、正式入口 MX/BF16 精确对比，以及捕获后更新 scale 的重放检查。
ReplaySSM 保留原接口。用户指定的 `megakda_qkv_mxfp8_accuracy_probe.py` 默认仍调用 ReplaySSM；
新增的 `--operator modern --mode eager --source-root <repo> --fp8-dtype e4m3/e5m2`
模式保留 A（CPU 解码 BF16）与 B（原始 BF16），增加 C（直接传入 FP8 与 `mx_scale`）。
C/A 的输出与全部状态要求精确一致，C/B 使用原脚本的量化诊断预算；TorchAir 暂缓。
测试区分两类结果：AIV 输出/正式 MX 入口相对独立 CPU 解码 BF16 控制组必须精确一致；
同源原始 BF16 到 FP8 的量化误差另行记录，不以第一类精确一致替代量化精度验收。
原始日志、编译证据和性能结果保存在仓库外。


## TP8 S4 batch=5 辅助投影调度优化

在 TP8、S4、算子 B=40（模型 batch=5）、32 AIC 时，将空闲 AIC 24~26 用于轮转执行 Beta 行组，AIC 27~31 各负责一个行组的 Fa/Fb 融合。Fa 中间值保留 BF16 L1 精度，再计算 Fb，减少 GM 中间结果读写；完成后全局同步，进入原有 head-pair 后端。其他形状保留原有辅助调度。

既有 BF16 C 组合的精度、图重放与历史性能复现覆盖 batch 1~8、S=4、TP=8。
本次 E5M2 适配只验证精度，不采集新性能。历史性能采样在每次被测执行前使用
512 MiB 缓冲区读写两遍并同步，以驱逐 L2；此方式不是硬件全局失效指令。
原始验证日志、历史性能数据和临时采集脚本保存在仓库外。
