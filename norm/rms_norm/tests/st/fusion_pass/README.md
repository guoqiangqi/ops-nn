# RMSNorm 融合通路测试

`rms_norm_fusion_cases.h` 定义共享图矩阵。原有二维 runner 和适配器继续用于小规模复现；
`rms_norm_matrix_runner` 和 `ge_rms_norm_matrix` 使用命名用例，支持多维输入、多输出和开关组合。
所有用例都调用实际 GE Session 编译并在 NPU 执行，baseline 显式关闭本 pass。

## 覆盖范围

| 设计通路 | 图合约测试 | 上板矩阵 |
| --- | --- | --- |
| Q1/Q2/Q3 × A1/A2a/A2b × E1/E2/E3 × R1–R6 | 与 16 种输入顺序组成 2,592 个组合 | 每个 Q/A/E/R 组合各一个，另测 RealDiv |
| 16 个尾部 pattern | 全部覆盖 | 覆盖正反 Mul、Div/RealDiv、gamma 交换、归一化后 Cast；Cast 分别测 FP16/BF16 |
| T0/T2/T3/T4 | 全部覆盖 | FP32、FP16、BF16 与 A/R 组合 |
| T1 | 缺省关闭 | 显式开启后覆盖 Q/A/R；另外检查缺省、0 和非法开关值保持原图 |
| T5 | 拒绝，图连接和描述符保持不变 | 合法的提前降精度图保持原图，仍比较执行结果 |
| G0/G2/G3、beta | 拒绝 | 检查本 pass 生效次数为 0，原图执行结果一致 |
| K0/K1/K2 | keepdims、四种恢复算子、在均值/根处恢复、可证明广播 | 多轴、rank 1/3、动态前缀、四种恢复算子 |
| 边界 | 轴、epsilon、gamma、形状、Cast、控制边、共享统计、多个候选、幂等 | 合法的拒绝图、多输出、共享常量、独立及串行候选 |
| 数值 | 常量精确性检查 | 常规分布及零值、全一、小值、大值；不放宽精度阈值 |

非法 shape/IR 只用于 GE 合约测试；不将图编译失败算作 pass 正确拒绝。
矩阵生成 588 个上板用例，结果以本次 CSV 和审计报告为准。
T1 会改变低精度中间舍入，尤其需要查看数值边界结果，不能仅凭成功融合判断可用。
矩阵包含常用 epsilon、非 2 次幂归约长度，以及固定 FP16 极小输入的三次独立执行。
固定输入保存在 `fixtures/fp16_t1_small.json`，读取时核验哈希；已知超差仍按失败记录。

## 构建与执行

先加载目标 CANN 环境，使用 GE compiler 9.1 或更新版本。以下命令从 ops-nn 根目录运行，
并将占位路径替换为本次任务的独立目录：
Python 审计需要 `onnx` 和 `protobuf`，用于读取原始 shape 属性及递归检查动态子图。

```bash
export RMSNORM_TEST_SOC=Ascend950PR_9579
bash build.sh -u --opgraph --ops=rms_norm -j8
cmake -S norm/rms_norm/tests/st/fusion_pass -B /path/to/task/matrix-build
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
每张图单独保存输入、输出元数据、dump 和日志。官方融合统计在 `GEFinalize` 后落盘，
审计按真实 session/graph ID 精确关联，验证启用/关闭两侧的预期生效次数。
每完成 32 对图及最后一对图，适配器显式退出 GE 子进程并检查正常结束标记。
`RMSNORM_MATRIX_CASES` 必须指向实际执行的 CSV；运行子集时同时替换该变量和 `-i`。

审计同时检查请求与结果名称集合完全一致、输入哈希、实际 runner/pass 二进制哈希、
输出 shape/dtype/format、悬空边、统计链清理，以及拒绝图的算子清单。
标量 shape 必须由 dump 中明确的空维度属性证明；动态编译产生的子图也参与检查与计数。
只有精度、图结构和官方统计均满足预期的用例才标为通过。

适配器耗时包含编译、通信和数据搬运，不是算子性能。平台范围及已有设备性能记录见
[融合说明](../../../docs/rms_norm_fusion.md)。
