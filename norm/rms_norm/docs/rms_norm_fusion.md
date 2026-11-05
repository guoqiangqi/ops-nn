# RMSNorm 小算子图融合

JD 推荐业务的 GE 图可将平方、均值、epsilon、归一化和 gamma 乘法组成的
RMSNorm 表达式替换为标准 `RmsNorm`。

## 实现路径

采用 GE 融合技能的实现路径 1：`pattern_base_pass`，具体基类为
`ge::fusion::PatternFusionPassV2`，要求 CANN 9.1 或更新版本。
`Patterns()`、`MeetRequirements()`、`Replacement()` 由框架调用，
注册阶段是 `kAfterInferShape`，没有覆盖 `Run()`。

类声明、实现、注册及对应 UT 都受 `GE_COMPILER_VERSION_NUM >= 90100000U`
编译门禁保护。CANN 9.0 兼容构建不编译、不注册此 pass，UT 明确跳过；
独立上板 runner 在配置阶段要求 GE compiler >= 9.1。

16 个固定尾部 pattern 覆盖 Mul 的输入交换、Div/RealDiv，以及归一化后
Cast 再乘 gamma 的形态。三个边界输入是计算用 X、RSTD/RMS 和 gamma。
守卫从统计量输入沿有限的白名单算子回溯，证明完整 RMSNorm 语义。
捕获的三个边界必须与证明结果逐一对应，避免交换输入后接错张量。

替换图保留同样的三个输入，其中统计量输入不再使用；后续 GE 死代码清理
删除原统计链。混合精度路径先证明计算用 X 来自同源 FP16/BF16 的精确
FP32 提升，再恢复低精度 X 交给 `RmsNorm`。这避免将共享 Cast 纳入 pattern
造成边界成环；后续 GE 消除精确的往返 Cast。

replacement 在提交前经过 `InferShapeUtil::InferShape` 和
`GeUtils::CheckNodeSupportOnAicore`，同时核对输出 shape/dtype/format。
checker 错误或不支持时保留原图。生产代码没有 SoC 白名单。
两个回调均从各自的 match result 推导并检查替换图，不保存跨回调成员状态。

基础 `RmsNorm` 的产品范围见[算子说明](../README.md)，但该列表不等同于本 pass 的实测范围。
本 pass 当前上板验证的平台为 Ascend950PR_9579、CANN 9.2；A2、A3、950DT 等其他
平台仍需对应的 GE 9.1+ 环境及精度回归，具体 dtype/shape 由目标 checker 决定。

## 支持范围

| 维度 | 默认支持 | 约束或拒绝条件 |
| --- | --- | --- |
| 平方 | Square、Mul(X,X)、Pow(X,2) | Mul 必须同源同端口；指数精确等于 2 |
| 均值 | ReduceMean；ReduceSum×1/N；ReduceSum/N | 轴非空、无重复、合法且连续至尾维；A2 要求静态 shape、精确 dtype 常量 |
| epsilon | Add/AddV2 双向、Adds 属性 | 标量/全 1 shape，有限、非负、可精确表示为 FP32；拒绝运行时 epsilon |
| 根与归一化 | Rsqrt、Sqrt→Reciprocal、1/Sqrt、Pow(-0.5)；X/Sqrt、X/Pow(0.5) | 常量不使用近似容差；拒绝反向除法 |
| gamma | 归一化后 Mul，双向输入 | 与连续尾维完全对应；允许等价单维广播并按需 Reshape；拒绝 batch 广播和 beta |
| keepdims | true；false 后 Reshape/Unsqueeze/UnsqueezeV2/ExpandDims；可证明的直接广播 | 恢复结果必须与 keepdims=true 一致，不能仅凭元素总数相同判断 |
| 精度 | FP32；T2/T4 的同源 FP32 提升；T3 的 FP32 归一化及 gamma、外部最终 Cast | T5 的 RSTD 提前降精度拒绝；FP64/整数拒绝 |
| 边界 | 多个独立/串行候选、共享输入及常量 | 统计中间值有外部消费者或存在控制边时拒绝 |
| rank | 1–8 | 与目标算子 tiling 的已知上限保持一致，不依赖 checker 代替完整 tiling 校验 |
| 输出残差 | T0/T3 后全 shape 的 Add/AddV2，支持输入交换及外部 Cast 链 | 仅放行静态 shape/dtype/format 与输出一致，且非归约前缀至少一维大于 1 的另一输入；Add 保留在 pattern 外；T2/T4 残差图保留原图 |

G0 的自动 gamma 注入和 G2/G3 的重结合未启用。全链路 FP16/BF16（T1）
因中间舍入与标准 RmsNorm 不同，当前一律保留原图，旧兼容开关也不放行。
动态 A1 只接受已知 rank、已知归约尾维且广播可证明的形态；动态 A2 拒绝。

逐通道 beta、一般广播 Add、动态残差及 rank-1/全 1 前缀等无法排除 beta 的形态
继续拒绝。检查覆盖输出的所有消费者及外部 Cast 链，不能因存在一个合法残差消费者
而忽略另一条 beta 分支。仓库 AddRmsNorm pass 匹配 `Add → RmsNorm`，
它不负责本 pass 输出后接 Add 的小算子图。

T2/T4 原图在归一化后、乘 gamma 前转换为 FP16/BF16，标准 RmsNorm 不保留这次
中间舍入。2026-11-05 上板发现，后续残差相消会将该差异放大至超出精度标准，
因此这两类残差图不能仅凭 shape 等价就放行，须保持原图。T0/T3 没有这次中间降精度。
这一限制也适用于输出经 Cast 链再接 Add 的情况。

设计要求仅非归约前缀轴可按 Elementwise 方式切分，归约尾轴不能这样切分。
这一框架切分配置仍未完成验证，不能由本 pass 的数学语义或 kernel tiling 推断为已支持。
2026-11-05 对 CANN 9.2 运行时 `GetInferAxisTypeInfoFunc` 的只读探针显示：
Add/LayerNorm 有注册，RmsNorm 无注册；这只证明该注册入口的现状。
对应头文件不在本机公共 SDK 中。本 pass 不引入 GE 私有头文件，也不添加未经确认的
切分属性；该设计项需要标准 RmsNorm/GE 侧补齐注册并完成图切分验证。

## 开关与构建

| GE option | 缺省 | 含义 |
| --- | --- | --- |
| `ge.rmsNormFusionEnable` | 开启 | 提供值时 `1`、`true`、`on` 开启，其余值关闭；区分大小写 |
| `ge.rmsNormFusionLowPrecision` | 不启用 | 历史开关不再放行 T1；任何取值均保留低精度中间计算链 |

源码由算子现有 `op_graph` CMake 自动收集到图插件中。UT 使用仓库入口：

```bash
export RMSNORM_TEST_SOC=Ascend950PR_9579 # 改为本机 CANN 支持的实际 SoC
bash build.sh -u --opgraph --ops=rms_norm -j8
```

UT 初始化真实 GE registry 和支持性 checker。仓库生成的 ES 仅包含部分 IR，
因此测试先加载当前 SDK 的完整 ES 库，以满足 GE 装载内置插件的符号依赖。
不需要修改全局 CANN 安装。

版本门禁及上板适配器的主机侧回归使用以下入口：

```bash
python3 -m unittest discover -s norm/rms_norm/tests/st/fusion_pass -p 'test_*support.py' -v
```

覆盖非二维输入拒绝、融合统计缺失/无效/未生效，以及旧版本无 V2 头文件时的
编译门禁。旧版本用例使用最小版本头文件探针，不等同于真实 CANN 9.0 全量构建。
矩阵适配器还检查输入 shape/dtype、标量存储，以及超时后清理自有 GE 编译进程组。
TTK 适配器从输入 tensor 获取逻辑 NPU 编号，并传给 GE 子进程。
TTK golden 使用 CPU tensor 时，沿用 worker 已初始化的 NPU 上下文。
CPU 输入且无 NPU 上下文，或直接运行 runner 时，可用 `RMSNORM_TEST_DEVICE` 指定设备，缺省为 0。
TTK 的 `--dev=1` 表示只使用一张卡，指定设备须使用其设备白名单参数。

## 上板复现

独立 runner 链接本次源码构建的 pass，使用 GE Session 编译和执行。
构建入口及 TTK 适配器位于 `tests/st/fusion_pass`。

```bash
cmake -S norm/rms_norm/tests/st/fusion_pass -B /path/to/task/fusion-build
cmake --build /path/to/task/fusion-build --parallel 8
export RMSNORM_TEST_RUNNER=/path/to/task/fusion-build/rms_norm_ge_runner
export RMSNORM_TEST_ARTIFACTS=/path/to/task/fusion-evidence
export RMSNORM_TEST_SOC=Ascend950PR_9579
export PYTHONPATH="$PWD/norm/rms_norm/tests/st/fusion_pass:/path/to/ops-test-kit:$PYTHONPATH"
python3 -m ttk e2e -i norm/rms_norm/tests/st/fusion_pass/cases.csv \
  --pc=1 --dev=1 --task-prof false --run 1 --warmup false \
  --compare stat_rel_err --seed 12345 --input-dist normal -o /path/to/task/results.csv
```

baseline 是关闭此 pass 后在 NPU 执行的小算子图，fused 是同一图启用 pass 后的结果。
两者输入来自同一 TTK 用例，保存输入哈希、命令、dump、输出和日志。
适配器检查官方 `fusion_result.json` 中本 pass 的 `effect_times > 0`，
统计缺失或未生效时直接报错，防止未融合的图蒙混通过。
生产 pass 通过 `OPS_LOG_D` 记录诊断，受 CANN 日志级别控制；验证不依赖 stdout 文本。
runner 的命令行契约为二维 `rows/columns`，适配器在写文件或启动进程前拒绝
标量、一维和三维及以上输入。新增命名矩阵 runner 支持多维和多输出，
用于多轴、动态前缀、多个候选及完整设计通路的上板回归，入口见通路测试说明。
已有 `tests/assets/golden.py` 是 FP64 数学 golden，本场景要求小算子与融合图
直接对比，因此没有使用或修改该 golden。

统计精度判据为 `rel=abs(fused-baseline)/(abs(baseline)+1e-7)`，要求均值
小于阈值且最大值小于 10 倍阈值；FP32/FP16/BF16 的阈值分别为
`2^-13`、`2^-10`、`2^-7`。当前 TTK 将该判据命名为 `stat_rel_err`；
NaN/Inf 位置或符号不一致判失败。

TTK 适配层的耗时包含子进程与数据搬运，不能作为算子性能。
设备性能应对相同 runner、输入和 SoC 分别采集 msprof，排除前 5 次预热，
比较后续相同次数的设备任务序列。优化图必须确认统计链已删除，T2/T4 中
冗余 Cast 已删除，不能仅凭 Replacement 日志宣称性能达标。

## 验证记录

更完整的通路矩阵与复现入口见[通路测试说明](../tests/st/fusion_pass/README.md)。
共享用例表将 Q/A/E/R 与交换输入全组合，并分别覆盖开关、dtype、广播、边界和拒绝路径。

2026-11-05 评审修复后的验证（Ascend950PR_9579、CANN 9.2）：

- 原生 GE UT：3,183/3,183；主机回归：24/24。
- TTK：662/662；应融合 441 例，应保留或关闭 221 例。
- 662 对图、1,324 次执行的输入哈希、设备编号、输出描述符、图结构和官方融合次数
  全部通过审计，21 个 GE 进程正常完成 GEFinalize。多轴已完成设备数值验证。
- 首次 640 例为 637 通过、3 失败：两例 T2 残差精度超差和一次 GE 请求超时。
  FP16/BF16 残差最大相对误差分别约 0.0270269 / 0.999949，各独立复现三次，
  各侧输出逐字节稳定。最终完整矩阵保留原 640 例的输入字节，增加 T4 残差和固定输入回归，
  不放宽阈值。T1、T2/T4 残差的通过表示保留原图，并非融合数值差异已消除。
- 非零逻辑设备的选择与切换通过主机模拟回归；本机只有一张卡，未做多卡实际切换验证。

本次未运行完整本地 CI，未重复采集设备性能。切分注册和 JD 整网等限制见前文。

2026-11-04 的广泛回归结果（同一 Ascend950PR_9579、CANN 9.2 环境）：

- GE 图合约 UT：2,996/2,996 通过；Q/A/E/R 与 16 种输入顺序组成 2,592 个组合。
- 主机回归：13/13 通过，包含标量 shape、动态子图审计和进程清理。
- TTK：588 例全部执行，584 通过、4 失败；对应 557 个独立图、28 个数值分布变体和 3 个固定输入复现。
- 默认 T0/T2/T3/T4 融合用例：424/424 通过；应拒绝或关闭的合法图：31/31 通过。
- 显式开启 T1：129/133 通过，4 个失败均为 FP16 小值输入，其中 3 个为同一固定输入的独立复现。
- 1,176 次 GE 图编译/执行的证据完整，588 对图的输出描述符、图结构和官方融合统计均通过审计。

本轮广泛测试发现 T1 的 FP16 数值边界失败。固定输入为 `[2,64]`、gamma `[64]`、
epsilon `0.125`，显式设置 `ge.rmsNormFusionLowPrecision=1`，分别关闭/开启融合后执行。
三次独立执行的输入及各侧输出逐字节相同，均未通过原精度判据。
最大相对误差约 `0.0508189`，超过 FP16 上限 `10 × 2^-10 = 0.009765625`。
最大 FP16 表示距离为 1，但不能据此豁免超差。

实际 NPU 中间输出与逐步 FP16 舍入一致，原图 scale 为 `2.828125`，
标准 RmsNorm 的 FP32 rstd 为 `2.82842684`。差异来自 T1 中间计算精度及舍入变化；
固定极小输出在最终转换为 FP16 时越过舍入边界。
上述为修复前记录，不能宣称 T1 数值边界通过验收。2026-11-05 修复后，T1 一律保留原图。
固定输入及三次复现继续保留在矩阵中，检查生效次数为 0、图结构保持及相同精度阈值，
不把“不执行融合”的回归通过表述为“T1 融合精度已修复”。

此前 2026-11-04 评审修复后的定向验证记录：

- 仓库 `op_graph` UT：123/123 通过，覆盖 Q/A/R 组合、交换输入、恢复维度、
  混合精度、多候选和拒绝路径，并检查重复执行幂等。
- 主机侧回归：5/5 通过，覆盖二维输入契约、融合统计检查和旧版本编译门禁。
- GE 9.0 最小版本头文件探针：生产库无 V2 依赖及 pass 注册，原生 UT 明确跳过，
  独立 runner 配置拒绝旧版本。尚未验证真实 CANN 9.0 全量构建。
- TTK：11/11 通过上述统计精度判据；包含 FP32、FP16/BF16 的 T2/T3/T4。
- 11 对图 dump 的外部输出 shape/dtype/format 一致，优化图均包含一个
  `RmsNorm`，统计链被移除，T2/T4 的冗余 Cast 被移除。
- 上板回归设置 `ASCEND_GLOBAL_LOG_LEVEL=3`、`ASCEND_SLOG_PRINT_TO_STDOUT=0`；
  22 次执行未出现原生产 pass 的 stdout 诊断，每张融合图的官方生效次数均为 1。

以下设备耗时采集于 2026-11-03，本次未重复采集性能。
取 `msprof op_summary` 中每次执行的 `Task Duration(us)` 之和；
两侧使用相同输入、runner 和 SoC，核对 15 次算子序列后剔除前 5 次预热，
对剩余 10 次求中位数。baseline 的 FP32 图每次包含 6 个计算任务，
T2 图包含 8 个计算任务；优化后均为一个 `RmsNorm` 任务。

| 输入 | 小算子图 / μs | RmsNorm / μs | 加速比 |
| --- | ---: | ---: | ---: |
| FP32 `[2,64]` | 6.923 | 1.761 | 3.93 |
| FP32 `[32,4096]` | 13.434 | 5.330 | 2.52 |
| FP16 T2 `[8,1024]` | 11.850 | 2.437 | 4.86 |
| BF16 T2 `[8,1024]` | 11.903 | 2.554 | 4.66 |

例如，复用 TTK 保存的 FP32 `[2,64]` 输入，在各自输出目录分别执行：

```bash
msprof --application="$RMSNORM_TEST_RUNNER 0 0 2 64 0 0 0 0 0 x.bin gamma.bin baseline.bin 10" \
  --output=profile_baseline --task-time=on --ai-core=on --aic-metrics=PipeUtilization --model-execution=on
msprof --application="$RMSNORM_TEST_RUNNER 1 0 2 64 0 0 0 0 0 x.bin gamma.bin fused.bin 10" \
  --output=profile_fused --task-time=on --ai-core=on --aic-metrics=PipeUtilization --model-execution=on
```

以上性能结论仅覆盖表中构造子图。未提供 JD 业务模型或 dump，尚未完成业务
整网验收；T1 当前不融合，切分配置仍需标准算子/GE 侧补齐，其他 SoC 尚需对应精度和性能回归。
