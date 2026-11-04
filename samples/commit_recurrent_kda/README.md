# commit_recurrent_kda

## 产品支持情况

- Ascend 950。
- 支持 8、24、28、32 AIC 等效配额；内核实际启动不超过 `2*block_num` 个 AIV。
- B、N 和记录 token 容量 R 均为正数运行时维度，D 固定为 128。

## 功能说明

`commit_recurrent_kda` 将每个 batch 已接受的 replay 前缀按 token 顺序提交到 PA checkpoint 池。实现位于 [`commit_recurrent_kda.py`](commit_recurrent_kda.py)。

对 batch b、head h 的每个已接受 token，执行：

$$
S \leftarrow S \odot decay + U K^{\top}.
$$

decay 沿 state 的 key 列广播。算子只原地更新 `checkpoint_state`，U、K、decay 和控制张量均只读。与 [`mega_recurrent_kda`](../mega_recurrent_kda/README.md) 配合时，先用相同 checkpoint 生成记录，再提交接受前缀，最后开始下一轮生成。

## 函数原型

```python
def commit_recurrent_kda(
    checkpoint_state: torch.Tensor,
    replay_u: torch.Tensor,
    replay_k: torch.Tensor,
    replay_decay: torch.Tensor,
    num_accepted_tokens: torch.Tensor,
    state_indices: torch.Tensor,
    block_num: int | None = None,
    max_batch: int = 512,
) -> None:
    ...
```

模块路径为 `commit_recurrent_kda.commit_recurrent_kda`。原生导出名为 `commit_recurrent_kda`，Torch 注册入口为 `torch.ops.cannbotdsl_commit_recurrent_kda.commit_recurrent_kda`。

## 参数说明

C 是 PA 池的块数量，与计算核配额 `block_num` 无关。B 由 `state_indices` 的长度确定；N 为 head 数，R 为记录容量。

| 参数名 | 可选/必选 | 描述 | 数据类型/存储 | 维度(shape) |
|:---|:---|:---|:---|:---|
| `checkpoint_state` | 必选 | PA checkpoint 池，输入并原地更新。 | FP32 / ND | `[C,N,D,D]` |
| `replay_u` | 必选 | 每个 token 的更新量 U，只读。 | FP32 / ND | `[max_batch,N,R,D]` |
| `replay_k` | 必选 | 每个 token 的归一化 key，只读。 | FP16 / ND | `[max_batch,N,R,D]` |
| `replay_decay` | 必选 | 每个 token 的衰减因子，只读。 | FP32 / ND | `[max_batch,N,R,D]` |
| `num_accepted_tokens` | 必选 | 每个逻辑 batch 提交的 token 数。 | int32 / ND | `[B]` |
| `state_indices` | 必选 | 每个逻辑 batch 对应的 PA 槽号。 | int32 / ND | `[B]` |
| `block_num` | 可选 | AIC 等效配额，取 8、24、28、32；None 自动选择。 | int 或 None | - |
| `max_batch` | 可选 | replay batch 容量，默认 512，须不小于 B。 | 正整数 | - |

## 返回值说明

返回 `None`。结果写入 `checkpoint_state[state_indices[b]]`，不会分配新的 checkpoint 输出。

## 约束说明

- 所有输入必须是同一 NPU 上的普通 `torch.Tensor`；Parameter 输入先 `.detach()`，物理存储使用 ND。
- `checkpoint_state` 仅允许第 0 轴非连续，其余轴连续；第 0 轴 stride 不得使块重叠，实际 `stride(0)` 传入 kernel。
- 三个 replay 张量及两个控制张量必须连续，shape 和 dtype 与参数表一致。
- `state_indices` 位于 `[0,C)`，同一次调用互不重复，槽 0 是普通有效槽。
- `num_accepted_tokens[b]` 位于 `[0,R]`，并且不得超过该请求本轮实际生成的记录长度。后者由调用方保证。
- replay 必须来自当前 checkpoint 对应的同一轮生成，不能使用过期或尚未写入的记录。
- 只处理 `[0,num_accepted_tokens[b])`；计数为 0 时对应 checkpoint 完全不变。
- 未选槽、PA 间隙、所有 replay 和控制张量保持不变。可写 checkpoint 不得与其他输入重叠，也不得设置 `requires_grad=True`。
- `block_num=None` 选择不超过当前 stream 有效 AIC 配额的最大支持值；显式值也不得超过该配额。
- Commit 的 N 不限于 Mega 的 6/12/24；与 Mega 配合时须使用相同的 N、槽位映射和记录布局。
- 接口用于推理，不支持 NPU graph capture。

### 状态与调度语义

状态通过 PA 槽号寻址，记录通过逻辑 batch 寻址。内核根据 B×N 的工作量采用 32、64 或 128 行任务，并保留双状态缓冲、记录预取、成对处理及尾部拆分调度。每个状态的接受前缀始终按 token 顺序更新。

## 调用示例

从仓库根目录导入时设置 `PYTHONPATH=samples`：

```python
import torch
import torch_npu
from commit_recurrent_kda.commit_recurrent_kda import commit_recurrent_kda

B, C, N, R, D = 2, 4, 6, 8, 128
max_batch = 512
# 只在第 0 轴非连续的 PA checkpoint 池。
backing = torch.zeros(2*C, N, D, D, dtype=torch.float32, device="npu")
checkpoint_state = backing[::2]
replay_u = torch.randn(max_batch, N, R, D, dtype=torch.float32, device="npu")
replay_k = torch.randn(max_batch, N, R, D, dtype=torch.float16, device="npu")
replay_decay = torch.rand(max_batch, N, R, D, dtype=torch.float32, device="npu")
num_accepted_tokens = torch.tensor([4, 0], dtype=torch.int32, device="npu")
state_indices = torch.tensor([3, 0], dtype=torch.int32, device="npu")

commit_recurrent_kda(
    checkpoint_state, replay_u, replay_k, replay_decay,
    num_accepted_tokens, state_indices, max_batch=max_batch,
)
# 槽 3 提交 4 个 token；槽 0 接受数为 0，保持不变。
```

示例用随机记录展示调用形状；实际推理应使用 Mega 本轮输出的记录。

## 编译与精度测试

在仓库根目录运行：

```bash
PYTHONPATH=samples python -c 'from commit_recurrent_kda.commit_recurrent_kda import export_commit_recurrent_kda; export_commit_recurrent_kda()'
python -B -m pytest -q test/commit_recurrent_kda/test_commit_recurrent_kda.py
```

测试包含独立 CPU FP32 递推参考，覆盖零/部分/全部接受前缀、不同 head 数、长记录、PA 步长和未选槽保护，以及参数/控制值的原子拒绝。状态精度使用 `atol=rtol=1e-6`，只读记录及不应写入区域使用零容差。`-m functional` 选择典型精度用例，`-m interception` 选择拦截，`-m companion` 选择恢复的原独立回归；不支持的核配额由原硬件检查跳过。

## 确定性计算

精度测试按数值容差校验，不承诺与 CPU 逐位一致。
