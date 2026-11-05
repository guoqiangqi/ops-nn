# RMSNorm 融合通路测试

`rms_norm_fusion_cases.h` 定义共享图矩阵。原有二维 runner 和适配器继续用于小规模复现；
`rms_norm_matrix_runner` 和 `ge_rms_norm_matrix` 使用命名用例，支持多维输入、多输出和拒绝用例。
所有用例都调用实际 GE Session 编译并在 NPU 执行，baseline 进程不加载本插件。

## 覆盖范围

| 设计通路 | 图合约测试 | 上板矩阵 |
| --- | --- | --- |
| Q1/Q2/Q3 × A1/A2a/A2b × E1/E2/E3 × R1–R6 | 与 16 种输入顺序组成 2,592 个组合 | 每个 Q/A/E/R 组合各一个，另测 RealDiv |
| 16 种尾部形态 | 全部覆盖 | 覆盖正反 Mul、Div/RealDiv、gamma 交换、归一化后 Cast；Cast 分别测 FP16/BF16 |
| T0/T2/T3/T4 | 全部覆盖 | FP32、FP16、BF16 与 A/R 组合 |
| T1 | 一律拒绝 | Q/A/R 组合均保持原图；固定超差输入继续执行 |
| T5 | 拒绝，图连接和描述符保持不变 | 合法的提前降精度图保持原图，仍比较执行结果 |
| G0/G2/G3、beta | 拒绝 | 检查本 pass 生效次数为 0，原图执行结果一致 |
| K0/K1/K2 | keepdims、四种恢复算子、在均值/根处恢复、可证明广播 | 多轴、rank 1/3、动态前缀、四种恢复算子 |
| 边界 | 轴、epsilon、gamma、形状、Cast、控制边、共享统计、多个候选、幂等 | 合法的拒绝图、多输出、共享常量、独立及串行候选 |
| 输出 Add | T0/T3 的全 shape 残差放行，T2/T4 残差、广播 beta 及歧义形状拒绝 | Add/AddV2、交换输入、FP32/FP16/BF16、T2/T3/T4、Cast 链、多轴、多个消费者 |
| rank/回调 | rank 8 接受，rank 9/64/65 拒绝；跨图调用无串用 | rank 8 上板；非法算子 rank 只用于图合约测试 |
| 数值 | 常量精确性检查 | 常规分布及零值、全一、小值、大值；不放宽精度阈值 |

非法 shape/IR 只用于 GE 合约测试；不将图编译失败算作 pass 正确拒绝。
当前矩阵生成 759 个上板用例，包含新增的 108 组 rank 1..8 / 连续尾轴 / 非对齐维度用例。
正式源码在三套 SDK 上均通过 3,292 个图合约测试。当前上板进展和限制见融合说明，
完整上板结果必须以本次 CSV 和审计报告为准，不得沿用旧版结果。
T1 会改变低精度中间舍入，当前不做融合；测试须同时证明未融合和输出保持一致。
矩阵包含常用 epsilon、非 2 次幂归约长度，以及固定 FP16 极小输入的三次独立执行。
固定输入保存在 `fixtures/fp16_t1_small.json`，读取时核验哈希；修复前的超差证据保留，
修复后的预期是原图执行，禁止通过放宽阈值或更换输入消除失败。
`fixtures/fp16_t2_residual.json` 和 `fixtures/bf16_t2_residual.json` 保留了残差相消
放大 T2 中间舍入差异的实际失败输入，包含 x、gamma、residual，分别独立执行三次。
T2/T4 残差用例须证明原图保留；不能将这种回退表述为融合后精度通过。

## 构建与执行

先加载目标 CANN 环境，使用 提供 FusionBasePass 和 GeUtils 基础接口的真实 SDK（已构建 8.5/9.0/9.2）。以下命令从 ops-nn 根目录运行，
并将占位路径替换为本次任务的独立目录：
Python 审计需要 `onnx` 和 `protobuf`，用于读取原始 shape 属性及递归检查动态子图。

```bash
export RMSNORM_TEST_SOC=Ascend950PR_9579
bash build.sh -u --opgraph --ops=rms_norm -j8
cmake -S norm/rms_norm/tests/st/fusion_pass -B /path/to/task/matrix-build -DRMSNORM_BUILD_UT=ON
cmake --build /path/to/task/matrix-build --parallel 8
python3 norm/rms_norm/tests/st/fusion_pass/generate_matrix.py \
  --runner /path/to/task/matrix-build/rms_norm_matrix_runner \
  --csv /path/to/task/cases.csv --catalog /path/to/task/catalog.json
export RMSNORM_MATRIX_RUNNER=/path/to/task/matrix-build/rms_norm_matrix_runner
export RMSNORM_MATRIX_ARTIFACTS=/path/to/task/matrix-artifacts
export RMSNORM_MATRIX_CASES=/path/to/task/cases.csv
export RMSNORM_MATRIX_TIMEOUT=600
export PYTHONPATH="$PWD/norm/rms_norm/tests/st/fusion_pass:/path/to/ops-test-kit:$PYTHONPATH"
export ASCEND_GLOBAL_LOG_LEVEL=3
export ASCEND_SLOG_PRINT_TO_STDOUT=0
python3 -m ttk e2e -i /path/to/task/cases.csv \
  --pc=1 --dev=1 --task-prof false --run 1 --warmup false \
  --compare stat_rel_err --seed 12345 --input-dist normal -o /path/to/task/results.csv
python3 norm/rms_norm/tests/st/fusion_pass/audit_matrix.py \
  --input /path/to/task/cases.csv --result /path/to/task/results.csv \
  --artifacts /path/to/task/matrix-artifacts \
  --skill-root /path/to/ge-fusion-pass-skill --report /path/to/task/report.json
```

TTK 使用一个 worker；GE 子进程顺序处理请求，编译并行度固定不超过 8。
适配器将输入 tensor 的逻辑设备编号传入子进程，设备变化时结束旧会话并新建进程。
TTK 的 CPU golden 沿用 worker 已初始化的 NPU 上下文，保证两侧同卡。
直接运行 runner 或 CPU 输入无 NPU 上下文时，设置 `RMSNORM_TEST_DEVICE=设备编号`，缺省为 0。
`--dev=1` 是设备数量；选择非零设备时使用 TTK 的 `--device-whitelist`。
每张图单独保存输入、输出元数据、dump 和日志。基线和优化侧使用各自独立的 GE 进程，
进程级 plugin.json 和 plugin.maps 记录实际加载状态；阶段图检查 RmsNorm 数量，
编译后图核对统计链清理及所有输出。基础接口不伪造 context 官方统计。
每完成 32 对图及最后一对图，适配器显式退出 GE 子进程并检查正常结束标记。
`RMSNORM_MATRIX_CASES` 必须指向实际执行的 CSV；运行子集时同时替换该变量和 `-i`。

复现已有输入时，可设置 `RMSNORM_MATRIX_REPLAY=/path/to/replay.json`。
该 JSON 将 `case_name + "\t" + values` 映射到原始 `request.json` 的绝对路径。
适配器逐项核验图合约、输入数量和每份 bin 的 SHA-256，不重新生成输入；缺失条目直接报错。
守卫修复可以改变 `expected_fusions`，其余图合约须与记录一致。首次失败记录应原样保留，
复测另存目录，并分别报告首次与复测结果。

审计同时检查请求与结果名称集合完全一致、输入哈希、实际 runner/pass 二进制哈希、
输出 shape/dtype/format、悬空边、统计链清理，以及拒绝图的算子清单。
标量 shape 必须由 dump 中明确的空维度属性证明；动态编译产生的子图也参与检查与计数。
只有精度、图结构和插件加载隔离均满足预期的用例才标为通过。

适配器耗时包含编译、通信和数据搬运，不是算子性能。平台范围及已有设备性能记录见
[融合说明](../../../docs/rms_norm_fusion.md)。

## 独立旧版构建与离线验证

独立 CMake 按实际 SDK 头文件检查 ES builder 是否齐全；缺失部分由当前 SDK 的 gen_esb
根据仓库 IR 声明生成。不替换真实 InferShape、支持性检查或 GE 编译实现，不修改 SDK。
生成器和 C++ 编译处于一个普通构建依赖图中，没有隐式递归 make 或超限并行。
构建图 UT 需要与客户端 ABI 匹配的 GTest。

`rms_norm_offline_runner case_name 0|1 model_prefix` 可在没有目标设备时编译 OM。
设置 RMSNORM_TEST_SOC 指定目标，DUMP_GE_GRAPH=1、DUMP_GRAPH_LEVEL=1 保存图。
每个模式单独进程和输出目录；必须核验 plugin.maps、阶段图和 OM 文件。
离线编译不提供数值或设备性能结论。
