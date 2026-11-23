# Latest-source B4 compact single-CCU adaptation

Base: _8/master 4d68a517. The independent common/frontend copy and Host selection
follow the current MegaKDA. Ordinary compact scheduling follows its updated
QKV/Conv and auxiliary overlap; staged execution retains its publication-aware
handoff. No import of the original operator is introduced.

B4/S8 uses a complete ordinary M256 producer, then one prepared-peer fanout112
CCU Data on the caller stream with the reader barrier inlined, as in 166aff97.
Each rank supplies the full 3.5 MiB source and receives 448 KiB. P64 is compact
plan metadata, not four actual producer-ready publications. Resource requests
and registration still fail on shortage; no communication engine fallback.

The original baseline is this same master snapshot. Timing remains five blocks,
per-call max of eight own-rank complete MIX+CCU spans, calls1..9 median, then
five-block median. Old e080 timings are separate. Formal build and eight-rank
original GPU parity/state/graph/skew and performance must be measured anew.

The following upstream documentation remains for the unchanged public interface.

# TP8 MegaKDA MC2 验证入口

计算实现复制自 `_8/master@df5295e583543d636f1cc1cad918f14d33fd4d40`，OProj 发布和 CCU 通信接在本目录的专用计算副本上。MC2 公开入口及紧凑 S8 路径均使用本算子自己的 Native 产物。

每卡 B8、S8 使用分块重叠。在 32 AIC 下，这组形状走最新 MegaKDA 的 64 行 OProj 发布块。当前 producer 在递推任务分发时把块内请求映射回原逻辑请求，按原坐标预取输入和 checkpoint、写入 PA 记录。门控直接写入按发布顺序排列的 BF16 工作区，64 行 OProj 连续读取并写入 CCU 源缓冲。全部 AIC 完成写出后，AIC0 发布就绪标志。B8/S8 新增门控工作区为 1.5 MiB/卡；不同版本的延迟按下文口径实测。

S8 融合调用沿用 32 AIC/64 AIV。B1/S8 用私有 head-panel 计算。B4/S8 候选在同一私有 Native 变体内走整窗 HeadStream，OProj 按目的 rank 连续写出。两种路径都在计算之后同流提交一个 CCU 数据任务和读完屏障，串行诊断与默认入口使用相同的通信链。B4/S8 数据任务使用 112 路并行，每路处理 4 KiB。一轮硬件循环覆盖每个目的 rank 的 448 KiB 分片。B3、B6、B7 沿用 B8 的 64 行 OProj 和 K 方向分块 256。每块写完后发布一个本地请求对应的所有目的 rank 数据，CCU 等待覆盖对应 RS 分片的 OProj 块。

B4/S8 在 eager 初始化时通过现有 Store 交换各 rank 注册源缓冲的地址与 `HcommCcuGetMemToken` 返回的 token。每个 rank 先申请 Store 原子递增的请求序号并生成 nonce，rank 0 用本次 nonce 发出挑战。全部当前参与者确认同一 epoch 后才发布元数据表，重试和进程重启均使用新的键。C++ 在注册前复核本 rank token、复制完整表，并将 epoch 加入预交换任务注册名。源 Tensor 与注册句柄由 binding 持有，图退出并同步后才释放计划。每次 Data 执行都重新加载 peer 地址与 token 常量，再向各 peer 发送一次就绪通知。后续 Finish 保留全部 peer 读完屏障。资源收据的 `peer_sources_prepared` 和 `peer_sources_epoch` 记录是否采用该路径及对应代号。

`samples/mega_recurrent_kda_mc2/mega_recurrent_kda_mc2.cpp` 的分块重叠路径按 `[本地请求, 目的rank, S, H]` 读取源缓冲，紧凑路径按 `[目的rank, 本地请求, S, H]` 读取。两条路径都按 `[本地请求, S, H]` 写本 rank 的 RS 输出。B4/S8 紧凑路径使用 112 路，其余 S8 路径为 28 路，S4 路径为 14 路。S4 沿用基线的小 batch 投影或 128/256 行投影块，每个 RS 段等待完整覆盖它的 OProj 块。计算模块和 tuner 源码均位于本目录。公开入口覆盖 **TP8 × 每卡 B1–16 × S4/S8** 的 BSH 路径。QKV 支持 BF16、MXFP8 E4M3FN 和 E5M2，S4、S8 分块路径和紧凑 S8 路径各导出三种 QKV 格式，共九个 Native 变体。

在具备匹配 SDK、个人 Toolkit 和编译器的环境，用标准入口 `net/native_package/run-build.sh --group megakda_tp8_mc2 --target dav-3510` 构建探针所需的 Commit、基线 MegaKDA 和 MC2。构建器生成独立通信清单，wheel 发布前校验 CCU 库、tuner 和 Native 清单。 `k3` 组也包含本算子。单独出包使用 `--operator mega_recurrent_kda_mc2 --target dav-3510`，全组性能对照使用上述三算子组。

打包门禁检查九个 Native 变体的 descriptor、`provider.so` 和 sidecar，以及它们在 SDK manifest 中的校验和。八卡探针使用 SDK 的 `CANNBOTDSL_NATIVE_BINARY_REPORT` 按 rank 保留实际查找记录，将 `installed_hit` 与安装包里的 MC2 binary key 匹配。BF16 用例应命中一种，MX 用例需要再命中当前 FP8 变体。探针和算子均沿用进程原有的二进制加载策略，无需全局设置 `CANNBOTDSL_NATIVE_BINARY_MODE=require`。

运行时传入 mode 5 的八卡 HCCL 组。接入方可先在该组执行一次原生 CCU-MS RS，使 HCCL 分配实例。图捕获前在所有 rank 调用 `prepare_mega_recurrent_kda_mc2(group, hidden_states)`，以实际设备和形状完成初始化，对将使用的每种 QKV 格式先做 eager warmup 并同步，再把返回的组名传给图内入口。每次返回新的本地 RS shard 和四个原地状态别名。同组调用共享 CCU 源缓冲和标志，调用与图重放须有流上串行依赖。所有图退出后先调用 `clear_mega_recurrent_kda_mc2_cache(group)`，再销毁该组。

CCU 发布等待超时会写入错误状态，并停止发布当前块及其后的就绪通知。归约侧本地等待失败时跳过数据搬运和写出。其他 rank 若仍在等待缺失通知，故障调用需由运行时或任务超时结束，再一起退役该组。设备端故障退出行为仍需验证。[CANN CCU NotifyWait 约束](https://www.hiascend.com/document/detail/en/CANNCommunityEdition/910/commlib/commopdev/docs/en/api_ref/comm_opdev/data_plan_api/ccu/synchronization/NotifyWait.md)

`probe_mega_recurrent_kda_mc2_tp8.py` 读取实际安装包，支持 `--local-batch 1…16` 和 `--sequence 4|8`，默认每卡 B8/S8。一次运行测量一个形状。

| 模式 | 测量范围 |
| --- | --- |
| `--rs-only` | 独立八卡 CCU-MS RS。区分源、目的和请求位置，做三次 NaN 覆写后的精确整数对照。B8/S8 每卡输入 7 MiB、输出 896 KiB。 |
| `--baseline-only` | 独立 RS 和新版 Commit + AG + MegaKDA + 整块 CCU-MS RS。 |
| `--accuracy-only` | 原版＋独立 RS、同源串行、重叠三路都对照 CPU FP64 参考，输出各 rank 正确性记录。 |
| 默认 | 对照 MegaKDA＋独立 CCU-MS RS、同一 MC2 producer 串行归约、MC2 重叠归约。后两条用相同的 CCU 任务，并要求输出与状态逐位一致。 |

在 10239 从实际仓库根目录运行。以下示例要求预先核对 16 GiB 主机门禁、自有任务为空及个人环境，设置 `MEGAKDA_SDK`、`MEGAKDA_INSTALL`、`MEGAKDA_PYTHON`、`MEGAKDA_PROBE_DIR` 和新目录 `MEGAKDA_RESULTS`。`MEGAKDA_INSTALL` 指向包含 `ops/` 的 wheel 安装目录。

```bash
set -o pipefail
source /home/c00947090/Ascend/ascend-toolkit/set_env.sh
export PYTHONPATH="$MEGAKDA_INSTALL:$MEGAKDA_SDK:$PWD/install${PYTHONPATH:+:$PYTHONPATH}"
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
export HCCL_USE_NEW_SELECTOR=1
export HCCL_TUNER_PLUGIN="$MEGAKDA_INSTALL/ops/_mc2/libmegakda_mc2_rs_tuner.so"
qrun-next run --num-cards 8 --name megakda-tp8-ccu-rs --timeout 300 -- \
  "$MEGAKDA_PYTHON" -m torch.distributed.run --standalone --nproc-per-node=8 \
  "$MEGAKDA_PROBE_DIR/probe_mega_recurrent_kda_mc2_tp8.py" \
  --require-visible-mapping --rs-only --output-dir "$MEGAKDA_RESULTS" 2>&1 | tee "$MEGAKDA_RESULTS.log"
```

按同样方式串行运行 `--baseline-only --mode npugraph_ex`，或安装新算子后去掉 `--baseline-only`。端到端 Event 和 wall 单列记录。设备 Task 验收按下文的十调用图与后九次口径。三条端到端路径按块轮换执行顺序，各自连续演化。基线和候选比较采用现有 `.005` 相对/绝对容差，独立 Commit 逐状态核对，覆盖块 0、打乱的 PA 索引、未选块、尾部和三次输出 NaN 覆写检查。

### 独立正确性检查

使用 `--accuracy-only --mode npugraph_ex`。每种形状对 eager 和 fullgraph 各跑四步，改变 Conv 和 Commit 的 accepted 输入。CPU 对照沿用固定提交的 FP64 算术，通过 CPU Gloo FP64 求和计算本 rank 的 RS 期望，随后写回 BF16。三条路径逐步比较输出、Conv、checkpoint 和三种 Replay 记录。同源串行与重叠路径逐位比较。另外逐位检查 PA 未选块、Replay 容量尾部、物理 stride-0 间隙，以及只执行 MegaKDA＋RS 时的 checkpoint。每个 rank 成功后写出 `accuracy_rank_<rank>.json`。

四步在两套同时存活的 NPU 输入缓冲之间按 0/1/0/1 切换，覆盖 local hidden、传给 MegaKDA 的 post-AG hidden、PA 索引、两种 accepted 和适用的 MX scale。每套输入保持相同的形状和 dtype，CPU 参考跟随当前内容及 PA 映射。首步后检查 Dynamo 的新图计数，切换地址触发重新编译会报错。实际设备图回放行为仍须通过 NPU 验收。[PyTorch Dynamo 新图计数](https://github.com/pytorch/pytorch/blob/main/torch/_dynamo/output_graph.py)

随后沿用同一份状态，在同一流上连续提交两次，切换输入后一次同步。MC2 的 eager 串行和重叠路径直接保留两次原始输出，检查地址不同且第一份结果在第二次完成后仍正确。基线的固定输出缓冲和图输出在流上分别复制后核对。两次输出均对照各自的 CPU RS 结果，并检查最终状态、未选块、容量尾部和物理间隙。结果写入 `queued_checks`。

将 BF16 精度运行的结果目录传给分析器的 `--accuracy-profiles` 参数。`task_summary.json` 中的 `accuracy_evidence` 列出已覆盖和缺失的形状，并核对每组八个 rank 的三条路径、四步 eager 和图回放、连续提交及 checkpoint 只读检查。精度汇总同时要求八卡 Native 命中、基线 RS 和候选组预热的严格 tuner 记录。可与设备 Task 目录一起传入。保留每个运行的退出码和日志，确认报告写完后的进程退出状态。

默认按 BF16 运行 32 组主矩阵。MXFP8 补充用例使用 `--qkv-format mx-e4m3` 或 `--qkv-format mx-e5m2`。用 `--paired-mx-scale` 覆盖三维 E8M0 指数字节布局。正确性模式在图捕获后交替更改当前 scale，用同一批 FP8 载荷和 CPU 反量化结果作逐步对照。

用户给出的 **37 μs** 是 TP8 每卡 B8/S8 的历史独立 RS 参考。`--rs-only` 将 eager Event 和 wall 结果写入 `result.json`。增加 `--task-profile --mode npugraph_ex` 会另外捕获仅含独立 RS 的图，按同样的 5 块口径统计设备工作 Task 跨度。分析器将结果写入 `standalone_rs.csv`，并核对实际 CCU Launch 和严格 MS tuner 记录。与历史 37 μs 比较时需要确认当时的计时边界。端到端对照另看同轮旧 MC2 的首次发布、计算跨度和通信尾部。

### 设备 Task 主指标

完整三路运行增加 `--task-profile --mode npugraph_ex` 后，探针另建只包含 MegaKDA 和完整 RS 的图，Commit 和 AllGather 留在 profile 图外。每条路径独立预热，每位 rank 保留 50 次计时的原始 trace。原来的整段 Event 与 wall 数字仍写入 `result.json`，计算＋RS 的辅助 Event 与 wall 数字和运行条件写入 `task_profile.json`。

```bash
python analyze_mega_kda_mc2_tasks.py "$MEGAKDA_RESULTS" --output-dir "$MEGAKDA_ANALYSIS"
```

分析器从 host 标记定位图提交并用 connection ID 匹配设备图开始与结束，核对同批 raw JSON 和 Task CSV。三条路径都要求一个 MIX 和真实 CCU Task。分块重叠路径检查 ready、各分块和 finish。紧凑 B1/S8 与 B4/S8 采集分别记录 `compact_b1_s8` 与 `compact_b4_s8_rank_major`，要求每次 MIX 结束后，同一通信流依次执行 data 与 finish。主跨度取同一 rank、同一次图中的首末设备工作 Task，内部搬运和同步计入，图开始到结束的跨度与 host 提交时长单列。解析器拒绝缺失的采样与 CCU 链。HCCL 基线的实际 MS 算法仍须通过同轮 HCCL 日志核对。

每次调用写进 `task_calls.csv`，同形状三路对照写进 `task_comparison.csv`。汇总多组形状时，把各次原始结果目录都作为位置参数传入，`task_summary.json` 会列出缺少的形状。加 `--task-ten-call-graph` 采集正式验收数据。五块各预热 10 次、计时 10 次，每次取八卡最大，再取每块后 9 次中位数和五块中位数。首调用保留供诊断。

精度和设备 Task 运行在采集前记录 Python、Torch、Torch NPU 和 DSL 版本，以及实际探针、CPU 参考、已加载的算子源码、CCU 库、tuner 和 Native 清单的 SHA256。八个 rank 在启动时核对一致。汇总拒绝拼接不同版本或文件内容的精度与三路 Task 结果，并核对 Task 的核配额、HCCL 组配置与 L2 策略。独立 RS 只记录它实际使用的探针、DSL 和 tuner。

三路在块内循环轮换位置，汇总时核对采集到的实际顺序。设备任务优先按图 Model ID 归属，另纳入由同一 connection ID 明确关联且完整落在图窗口内的任务。报告分别保留每张卡的首个 CCU Launch 相对 MIX 起点的位置和 MIX 结束后的 Launch 尾部。这些窗口可能含等待。主机侧仅在八张卡对应进程报告同一个 Linux boot ID 时，才用 `CLOCK_MONOTONIC_RAW` 计算每块首调用入口的时间差。该差值单独保留，用于诊断提交错位。

`task_summary.json` 同时保留每块主跨度最大的 rank（含并列）及该 rank 的 MIX、CCU Launch、图跨度和主机提交时长。三路对照另外计算同一块的八卡最大跨度之差，报告五个差值、中位数和提速、持平、回退的块数。主指标仍是各路径的五块中位数，设备阶段诊断均使用同一个 rank 的时钟。

测试中独立 RS、原版后接的 RS 和 MC2 使用同一个 RS 组。AG 默认另建组，`--share-ag-rs-group` 将 AG 也放到这个组中。计时前用任务本地 tuner 预热同规格的 BF16 `CcuMSReduceScatterSoleMesh`，核对输出、选择回调和实际算法日志，随后初始化 MC2。tuner 作用域保留到任务结束，登记该组的原生 RS。每个 rank 的 `baseline_rs_rank_<rank>.json` 保存选择回调计数，`candidate_group_warmup` 保存 MC2 初始化前的累计快照，分析器结合真实设备 `CCU_LAUNCH` 核对任务链。

### TP8/S8/BF16 调优记录

2026-11-18 的阶段优化以每卡 B1–B8 为首轮范围。每档在同一八卡预约中比较原版 MegaKDA＋完整 CCU-MS RS 与 MC2。每块独立预热 10 次、计时 10 次，逐调用取八卡最大，再取每块后九次中位数与五块中位数。主核与完整 RS 分项各自汇总，总跨度逐调用直接计算。单位 μs。

| 每卡 B | 原版主核 | 原版路径 RS | 原版＋RS 总跨度 | MC2 总跨度 |
|---:|---:|---:|---:|---:|
| 1 | 80.394 | 13.917 | 93.350 | 92.928 |
| 2 | 113.491 | 15.734 | 128.647 | 128.220 |
| 3 | 131.378 | 18.617 | 149.108 | 144.971 |
| 4 | 142.268 | 22.853 | 162.426 | 161.621 |
| 5 | 198.339 | 28.161 | 225.248 | 217.017 |
| 6 | 229.652 | 31.874 | 259.608 | 236.826 |
| 7 | 232.706 | 34.104 | 265.267 | 241.472 |
| 8 | 241.359 | 36.187 | 275.947 | 266.172 |

该表使用 `e213555` 阶段 wheel 和 `d4fd147` 原版基线，八档均通过配对 eager/图输出、状态与完整 Task 链核对。B4 确认轮为 161.810 对 160.970 μs，首次小幅领先发生反转，稳定性能仍在调优。B1、B4 保留原版专用计算入口，后接同流 CCU Data 和读完屏障。B8 沿用 M64/KC256 与 C1/fanout28 分块发布。

后续版本已合并 `master@a048d5a`，其 C8 QKV 预取及尾部任务分配同步到 MC2 自有 common/frontend。`91ad6ac` 在 B4 eager 准备阶段交换固定源地址/token，每次调用保留就绪通知与读完屏障。该版本与最新原版分别完成完整 Native/CCU/wheel 构建；B4 八卡预约 `f57073b074204532` 的原版＋RS 为 161.608 μs，MC2 为 161.151 μs，精度、图回放和实际资源核对通过。当前 B1–B8 是逐形状独立用例范围。
