# UnionSparseMeta A2/A3 正式后端验证报告

本报告随最终候选验收更新。分支为
`feature/union-sparse-meta-a2a3-simd`，没有修改 A5 PR #12461。
当前可复现的完整安装检查点为 `aa6b85cde`（release_v1）；后续候选的
精确 diff、源码快照和二进制 SHA256 均单独保存，不能把候选名当作版本依据。

## 规格与接入

保持现有公共接口及三个 int32 输出，A5 使用原 SIMT，A2/A3 使用 SIMD。
支持 blockY=8/16/128、unionSize=8/16/32，blockX=1、causal=true。
B、H、K、seqlen 不新增离散规格白名单，边界受现有 int32 长度、int64
地址及实际可分配内存约束。`maxKvBlockNum` 即输入每行容量 K；16/17、
128/129、512/513 是不同的合法输入容量，不是 union 的实际块数或 KV token 数。

`seqUsedQ/Kv` 是可小于 cuSqlen capacity 的有效长度，存储起点仍取自
cuSqlen。`G=sum ceil(effectiveQ/unionSize)`，分组不跨 request。
合法 ID 由对应 request 的有效 KV 过滤，输出升序去重；合法但 causal
后全零的块仍保留在 idx 中。完整 idx padding=-1，mask padding=0；
bit31 对应的负 int32 位模式合法。blockY=16/128 必须由上游生成对应粒度
的输入 ID，不把旧的 8-token 模型 dump 换算后当作真实模型验证。

构建、torch extension、Python wrapper 和 ACLNN 调用见
[build_install_and_call.md](build_install_and_call.md)；后端分工、UB、同步、
算法和接入说明见 [arch22_backend.md](arch22_backend.md)。A2 使用
`--soc=ascend910b`，A3 使用 `--soc=ascend910_93`。必须在新 shell 中绑定
唯一 vendor，记录实际加载的 kernel/tiling SHA256。

## 实测环境与证据范围

| 平台 | 实际环境 | 证据范围 |
|---|---|---|
| A2 | chenlinxin@179.166.1.3；Ascend910B3；aarch64；CANN9.2.0；venv `/home/chenlinxin/fzy/venv`；torch2.7.1+cpu、torch_npu2.7.1.post8 | 正式包/扩展/ACLNN、精度、性能、profiling、instrumented sanitizer |
| A3 | A2 主机上的 ascend910_93 目标编译 | 编译通过；没有 A3 实机精度、工具或性能结论 |
| A5 | bartonfang@179.223.2.2；Ascend950PR V100；物理4；CANN9.2.0-beta.2；`/home/bartonfang/GDN/venv/bin/python`3.12；torch2.12.0+cpu、torch_npu2.12.0 | 最新 aa6 源码的原有回归和真实 dump 六规格双窗口；不是 A2/A5 等配置横向性能对比 |

A2 批量测试使用物理1/3/4/5，边界和工具检查使用7，重复调用压力使用6。
采样记录物理/逻辑映射及前后占用。最终安静窗口会停止本任务的构建、
profiling 和其他并行性能任务；不停止其他用户进程。

A2 证据根目录：`/home/chenlinxin/fzy/union_sparse_meta_a2a3_results`。
A5 证据目录：
`/home/bartonfang/union_sparse_meta_a2a3_a5_regression_20261031/final_aa6b85cde`。
完整实验记录及无效结果说明见
[EXPERIMENT_LEDGER_A2A3.md](EXPERIMENT_LEDGER_A2A3.md)。

## 精度与工具检查：release_v1 检查点实测

| 检查 | 结果与范围 |
|---|---|
| 原有回归 | A2 287 passed，197.09s；A5 287 passed，95.18s |
| 独立参考 | 315 主矩阵 +42 边界，共357；Python wrapper 和正式 extension 均逐位比较三个完整输出 |
| 原生 ACLNN | A2 eager cust 示例输出 `Run test_aclnn_union_sparse_meta success` |
| 大地址实际执行 | 输出2164269640 bytes，exactMask 自身超过2^31 bytes；全部541067410个 int32 比较通过 |
| 重复调用 | 54形状×50 public×50 formal，共5400次，完整独立参考通过；不是官方 ATK DC50 认证 |
| 内存与同步 | 最终 instrumented binary：memcheck/synccheck/racecheck/initcheck×5针对性形状，20项通过；每项3次有效检查，无忽略工具、无错误或警告 |
| A3 | 完整包目标编译通过，仅编译结论 |

357 矩阵包含所有 Y/W、K16/17/128/129/512/513/1025、非整窗口尾、
行内及跨窗口重复、全重叠/不重叠、负数和越界过滤、独立有效长度、空
request、partial group、负 causalBase、KV 尾部、全屏蔽块、显式 U、
bit31、B4097、G0 及超过2^24的合法 ID。测试没有以只比较有效前缀替代
完整 padding 比较。后续237组性能输入同样先完成独立精度比较。

ATK 目录元数据实际为26.9.8，尚未证实与用户指定的26.9.24snapshot相同。
上述工具是 CANN mssanitizer26.2.0（ec8b9896111f569580115f7b435774f31cb3acff），
不把它混称为 ATK 验收。早期未 instrument 的工具忽略结果不计入通过项。

## 性能口径与当前检查点

全部候选使用相同输入、warmup5、repeat50、3组，正反顺序两个独立窗口。
formal event 包含正式 launcher 和输出分配；public wrapper event/wall 与
msprof 纯 kernel 时间分别保存。只有两个窗口的完整3组包络均改善超过5%
才判定收益；相邻规格稳定退化超过5%必须解释、回退或调整分派。

性能主集合87，邻近 K 守卫45，保留 seed/分布24，共156；补充 large-L
fallback81后为237。large-L 输入由合法 KV 长度生成，table 确实放不进 UB；
测试按输出大小选择 G 以控制基准资源，不限制算子公共支持范围。

release_v1 相对最初整数树：安静156集合138个稳定收益、1个稳定退化。
退化为 Y8/W8/K513 的空输入正式调用，不能声称全规格无退化。独立纯
kernel 空输入测量未观察到同方向退化，尚不据此推断正式调用退化的原因。
后续最终候选必须重新做安静窗口，不能删除该历史结果。

真实 dump SHA256：
`c45b24bc2c8ab3d868b63f849c902dbbffd0b326f29f2936c34895df9f3fa7ef`。
原始 `[16384,512]` int32 ID 未改写；仅 blockY=8，W8/16/32×K512/513。
K513 按已有 append-current-region 约定添加当前区域，并明确记录。
A2 六规格双窗口完整精度通过，formal 调用相对初始树约2.9–3.5倍提升；
这不是 GBSA attention 或端到端 TPS 提升。

A5 aa6 最新源码正式调用逆序窗口：W8 K512/513 为690.56/738.75us，
W16 为638.81/657.99us，W32 为726.91/730.63us；原始3组及另一窗口
保存于 real_forward/reverse.json。早期2.20ms测的是 public wrapper，
不能和这些 formal 时间相除声称 A5 kernel 加速。

## Profiling 与剩余成本：release_v1 检查点实测

代表性 GBSA 合成输入 G64，block dim=40 AIV：初始树 kernel1004.840us，
dispatch kernel323.360us。按各核时间加权的 scalar ratio 从97.735%降至
92.471%，vector 从0.0454%升至0.5948%；当前仍主要消耗在标量输入遍历、
过滤和 membership 更新，不能宣称 HBM 已饱和。每核最大/最小耗时约
2.06/2.01，G64分给40核产生一部分2组、一部分1组的工作差异。

BasicInfo、PipeUtilization、ArithmeticUtilization、Memory、MemoryUB、
L2Cache、ResourceConflictRatio 均有实际 CSV。PipeTimeline 返回不支持
该 metric 的错误，即使进程退出0也记为 unavailable。未从 Event interval
反推 pipe ratio。每次捕获有 timeout、独立目录和实际二进制校验。

该 G64 捕获的 Memory 计数总和：GM→UB 两者均1145KB；UB→GM
初始树4645.375KB、dispatch4711.5KB；主存读两者均1384KB。MemoryUB
逐核 vector 读带宽中位数0.105798→0.6499855GB/s、写0.1250395→
0.7101015GB/s；这些是工具计数或逐核值，不把各核带宽简单相加当作
全芯片带宽。ResourceConflictRatio 的 vector 总冲突比中位数约
0.000060→0.0001945，仍远低于 scalar 占比，暂不支持以 bank 冲突为
首要瓶颈的判断。不同 metric 分次捕获的统计不当作同一次运行的精确
字节账本；公共理论输出量仍按下式独立计算。

公共完整写出量始终为 `4*H*G*(U*(1+Y)+1)` bytes。实际 union 数、U、
padding 比例和写出量逐 case 保存，不能通过少写 padding 获得速度。

## 尚未完成或不能外推的事项

- 最终候选的237组安静窗口、最终工具复核及最终三轮收敛记录仍在进行；
  上述数字明确属于 release_v1 检查点。
- A3 缺实机。A2 配置和分派参数不代表 A3 性能通过。
- GBSA 端到端缺 consumer vendor 和完整 attention Q/K/V dump。仅有
  indexer-ID dump 不能运行可比的 attention/Wall/TPS p50/p90/p99。
- packed mask、dynamic U、consumer 融合会改变接口，未加入本阶段。
  当前性能结论不外推至未测硬件、所有动态 shape 或生产流量。
