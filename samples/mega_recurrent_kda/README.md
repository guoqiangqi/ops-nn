# Mega recurrent KDA — PA / BSH / TH

依赖：CANNBot-DSL 0.8.0 和 Ascend NPU 运行时。只保留 Replay/Verify，
独立 Commit 负责提交接受的前缀。旧源码与历史性能数据保存在仓库外备份；本轮不采集性能。

## 输入和输出

`mega_recurrent_kda` 的前18个 Tensor 顺序为：
`hidden_states, qkv_projection_weight, decay_projection_a_weight, decay_projection_b_weight,
beta_projection_weight, output_gate_projection_weight, output_norm_weight,
output_projection_weight, conv1d_weight, conv_state, checkpoint_state,
replay_u, replay_k, replay_decay, state_indices, conv_num_accepted_tokens, A_log, dt_bias`。
随后为 `scale, lower_bound, rms_norm_eps=1e-5, cu_seqlens=None, max_batch=512`。

* hidden_states：连续 BF16 `[B,S,7168]` 或 `[T,7168]`；BSH 必须不传 cu_seqlens/传 None；
  TH 必须提供连续 int32 或 int64 `[B+1]` 前缀和，首项0、末项T、严格递增。
  每段长度为任意正整数，允许大于8；BSH 的 S 也不限于8。
* TP4/8/16 对应 N=24/12/6，D=128，P=N*D。逻辑 B 在 `[1,max_batch]` 内，
  不要求 B 是 TP 的倍数。
* conv_state：BF16 `[block_num,L,3*P]` PA 池，输入并原位输出。
* checkpoint_state：FP32 `[block_num,N,D,D]` PA 池，Mega 中**仅输入、不会改写**。
  两个池的 block_num 相同，与计算核数无关。
* state_indices：连续 int32 `[B]`，同时选择两个 PA 池中的槽位；取值 `[0,block_num)`，
  槽0是普通有效槽。为避免写冲突，同次调用各 batch 的索引必须互异。
* 两个 PA 池仅允许0轴非连续，其余维连续；0轴stride不得导致块重叠。
  各自真实 `tensor.stride(0)`（元素数）分别传入 kernel，支持两个池步长不同。
* replay_u / replay_k / replay_decay：连续 `[max_batch,N,S_capacity,D]`，分别 FP32 / FP16 / FP32。
  S_capacity 至少覆盖最长输入序列；只写 `records[b,:,0:length[b],:]`，
  其他 batch、token 尾部保持原值。记录用逻辑 batch 寻址，不用 PA 槽号寻址。
* conv_num_accepted_tokens：保留 int32 `[B]`，选择已有缓存中的历史窗口。
  offset=max(count-1,0)，读取3行；要求 count 在 `[0,L-2]`，L 至少为本轮最长序列长度+2。
  写回所选历史的后2行至缓存 `[0:2]`，本轮 raw QKV 的 BF16 值至 `[2:length+2]`。
* 投影权重仍为 BF16 FRACTAL_NZ，其他 dtype、权重形状、标量安全边界保持。

显式返回 `(out, conv_state, replay_u, replay_k, replay_decay)`。out 与 hidden_states 同 shape；
后四项与相应输入共享存储，Torch schema 声明为原位别名输出。checkpoint 不在输出中。

## 执行与精度

可变长路径在 NPU DSL 内依次执行投影、Conv、递推/记录、RMS/gate 和输出投影；
不把长序列截断为8，也不使用 CPU 数学回退。仅为矩阵分块填充总 token 行尾，
不会给每段序列添加参与递推的伪 token。NZ 权重按 TP 分别编译缓存，batch、序列、
池跨度和记录容量为动态维度。本次是接口/正确性适配，尚无新性能结论。

Python 入口和 Meta/FakeTensor 检查静态契约，真实调用在编译/写回前检查全部整数控制值、
前缀和和可写缓冲区别名；非法输入必须原子拒绝。NPU graph capture 仍明确拒绝。
CPU FP64 golden 与 CPU FP32 peer 原递推公式保留，只按新要求将 U 存储边界改为 FP32，
并增加 PA/TH 布局适配；不放宽 TTK 原 cross_check/L2 阈值。

## Commit、原生接口与测试

使用独立 `commit_recurrent_kda(checkpoint_state,replay_u,replay_k,replay_decay,
num_accepted_tokens,state_indices,block_num=None,max_batch=512)`。Commit 使用相同 PA 寻址和
新记录布局，更新选定 checkpoint；接受0个 token、未选槽位、PA 空隙及记录必须保持不变。

原生导出 `mega_recurrent_kda` 为 TP16，`mega_recurrent_kda_tp8` 为 TP8，
`mega_recurrent_kda_tp4` 为 TP4。raw ABI 包含扁平物理跨度、独立 stride0、前缀和、
padding 与工作区；它是可信内部接口，应用应调用 checked Python/Torch 入口。
重新导出后生成的头文件不能继续使用旧 S8 raw ABI。导入旧 Torch schema 的进程必须重启。

本轮直接使用 pytest，见 `test/mega_recurrent_kda/test_mega_recurrent_kda.py`；不适配/运行 TTK。
Mega 与 Commit 各自使用独立的 `test_算子名.py`；原 79 项拦截、10 项典型功能及恢复的 Commit 回归均保留。启用所需 Python 与 NPU 运行时后，在仓库根目录运行：

```bash
run_dir=../validation_runs/mega_kda/$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$run_dir"
PYTHONDONTWRITEBYTECODE=1 python -m pytest \
  test/mega_recurrent_kda/test_mega_recurrent_kda.py \
  test/commit_recurrent_kda/test_commit_recurrent_kda.py \
  --junitxml="$run_dir/pytest.xml" -o "cache_dir=$run_dir/pytest_cache"
```

日志与 cache 写至仓库外；使用 `-m interception` 或 `-m functional` 选择原验证范围。

原投影、Conv融合、TP/核数调度和输出后端已恢复。均为8个token且batch符合原TP网格时，
直接使用原优化调度，并在kernel中使用PA索引和独立stride0。其他正长度和非等长TH使用
设备端动态扩展。编译或精度失败不会触发回退。


## Optimized mainline provenance

The large-batch delayed gate projection, overlapped recurrence, and resident output
weight schedules come from cannbot-arena commit
`9d2b4865847ea45d8d90c8a1c9ddc02689c3781d` and its subsequent scheduling refactors.
These implementations were already present in the restored mainline. Their PA
adaptation passes runtime checkpoint/Conv strides into the kernel, wraps the
physical pools with state_indices, and stores FP32 U in [max_batch,N,S,D].
The delayed schedules retain their original core-count eligibility.
No performance measurements are collected by the current pytest scope.
