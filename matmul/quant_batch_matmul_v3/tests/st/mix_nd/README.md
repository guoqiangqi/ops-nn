# ND Mix 迁移 TTK 验证

本目录服务于 QuantBatchMatmulV3 普通 ND Mix 迁移，使用独立 TTK plugin。范围只含 ND 的 S01～S07、S12～S19，不包含 NZ、pertile、pergroup/MX 或 INT4。低浮点 T-T 量化与矩阵 TT 转置是不同维度。

## 用例覆盖

| 分类 | 场景 | 完整展开 |
| --- | --- | --- |
| C1 | S01/S02，INT8 DEFAULT-C → BF16 | F32/BF16 scale；无 bias、I32、F32、BF16 bias；四种转置 |
| C2 | S03，INT8 DEFAULT-T → BF16 | F32/BF16 scalar scale；F32/BF16 bias；四种转置 |
| C3 | S14/S15/S18/S19，FP8/HIF8 T-C、T-T | FP8 四种输入配对、HIF8 同型；F16/BF16/F32 输出；合法 bias；四种转置 |
| C4 | S04～S07、S12/S13/S16/S17，K-T/K-C | INT8/FP8/HIF8 的合法输出、scale、bias；四种转置 |

先完整展开合法 dtype/scale/bias × NN/NT/TN/TT，再按场景补齐无前导 Batch、Batch=1、同 Batch、A/B 单侧广播、交叉广播、四维前导广播、一维共享 bias、三维 [batchC,1,N] bias。Shape 由本轮 seed 按 RG01～RG06 分层随机生成，显式加入 M/N=1 分类边界，以及两个 INT32 bias 消减回归用例。固定 K=2048 仅用于证明“整数 bias 必须在 FP32 转换前相加”的回归，不作为基础 Shape 池。

- `generate_cases.py`：生成 kernel / ACLNN 两层 CSV、逐例 manifest。缺省 seed 随机，生成器版本、seed 和实际参数均保存。
- `assets/mix_nd_golden.py`：独立参考和确定性输入 hook。INT8 用 INT64 累加、检查 INT32 范围；低浮点先用真实 dtype 量化的数据转 FP64 累加；随后按原顺序执行 FP32 scale 和浮点 bias。三维 bias 按输出 Batch 展开，不能把所有 Batch 都加到第一份 bias。
- `generate_boundaries.py`：单独生成 9 个 host 拒绝用例及 16 个 X02/X03 相邻 Cube 用例。
- `generate_repo_regressions.py`：从当前仓 CSV 提取两条 Llama2 标签的原始签名，记录源文件哈希与 case 名；单独回放，不代替模型端到端验证。
- `run_ttk.py`：执行 TTK、保存命令/耗时/退出码/日志；不将进程成功等同于精度或迁移通过。
- `check_coverage.py`：核对逐例精度和实际 API level/kernel type/batch mode，报告各场景 N0/N1/N2 缺口；缺失结果、旧路径回退均不通过。

示例 seed=20260909 产生每层 904 个正向用例，另有 9 个拒绝和 16 个相邻路由用例。条数是设计实例数，不是设备通过数。每轮追加 C1～C4 各 25 个随机泛化实例；不是所有维度未经约束的全笛卡尔积。

## 在指定容器执行

先检查容器实际芯片为 DAV_3510 / 兼容的 Ascend 950，冻结 nn/tensor 提交、CANN/驱动、NPU 编号和构建命令。编译并加载两个 PR 对应的产物；不能只测试容器中预装的旧算子包。保留迁移前基线产物，用同一批输入分别验证新旧版本。不要覆盖其他人的工作目录或正在执行的任务。

以下从 ops-nn 根目录执行，`/tmp/qbmm-mix-nd-<run-id>` 替换为本轮独立产物目录：

```bash
python3 -m ttk kernel --help
python3 -m ttk aclnn --help
python3 matmul/quant_batch_matmul_v3/tests/st/mix_nd/generate_cases.py /tmp/qbmm-mix-nd-<run-id>
python3 matmul/quant_batch_matmul_v3/tests/st/mix_nd/generate_boundaries.py /tmp/qbmm-mix-nd-<run-id> --seed <manifest中的master_seed>
python3 matmul/quant_batch_matmul_v3/tests/st/mix_nd/run_ttk.py /tmp/qbmm-mix-nd-<run-id> --mode kernel
python3 matmul/quant_batch_matmul_v3/tests/st/mix_nd/run_ttk.py /tmp/qbmm-mix-nd-<run-id> --mode aclnn
```

runner 开启 task profiler，保留默认内存检查。默认使用一张卡、关闭辅助 warmup，Kernel 层默认 JIT 在线编译；已有完整二进制包时可传 `--kernel-mode binary`。先以 `--filter` 小批冒烟再全量执行；带 filter 的报告不能作为全量完成。ACLNN 使用 aclnnQuantMatmulV4 入口，须安装包含本次新 tiling key 二进制的自定义包；仅 `--jit` 打包不能用于 ACLNN 验收。插件同时支持 TestSpec 与 TTK 3.0.0 函数注册。

ACLNN 只做功能验证时可加 `--task-prof false` 关闭逐例性能采集，输入、golden、精度比较和默认内存检查仍执行；此模式不能产生性能验收结论。Kernel 的越界/路由证据仍按开启 profiler 的实测结果单独验收。

相邻 Cube CSV 使用 `--plugin matmul/quant_batch_matmul_v3/tests/st/mix_nd/adjacent_cube_plugin.py`，该入口复用当前仓已有 Cube golden（包含双 scalar 合并 scale 后的 19-bit 截断）。Mix 使用 `--plugin matmul/quant_batch_matmul_v3/tests/st/mix_nd/assets/mix_nd_golden.py`，不要扫描整个 mix_nd 目录，以免两个 reference 互相覆盖。负向用例单独运行，必须在 host checker 日志中确认对应拒绝原因；Golden 异常、编译失败、缺库、设备故障不能冒充预期拒绝。

## 路由、网络与泛化闭环

N0：API level=2、kernel type=2、batch mode=1；N1：2/3/1；N2：2/2/0。N3 不在 host 准入范围。RG05 仅产生 AL1 候选，不能从 Shape 或用例名推定命中。实际未覆盖 N1 时应依据 tiling 参数继续补采，保留原失败/回退结果。

TTK 3.0.0 JIT 结果可通过 `extract_jit_evidence.py <result.csv> <kernel_meta目录> <evidence.json>` 提取实际编译命令的 tiling key，并在同次生成的 kernel.cpp 中匹配模板实参。缺少日志或无法解析时不生成通过证据。其他模式须将实际精度、越界和 tiling/profiler 数据按 case_id 关联为 evidence JSON 数组，每项包含 `case_id`、`precision_status`、`memory_oob_status`、`api_level`、`kernel_type`、`batch_mode`、`log_path`。只可填写实际日志中的值，并随报告归档原日志。然后执行：

```bash
python3 matmul/quant_batch_matmul_v3/tests/st/mix_nd/check_coverage.py /tmp/qbmm-mix-nd-<run-id>/manifest.json /tmp/qbmm-mix-nd-<run-id>/evidence.json --output /tmp/qbmm-mix-nd-<run-id>/coverage.json
```

RG07 使用 `--feedback feedback.json`，每项需包含父 case 的 scene/a/b/out/scale/bias、batch_a/batch_b、transpose_a/transpose_b、mnk、case_id 及实际 base_m/base_n/base_k。生成器围绕实际 tile 边界继续随机采样。

NET01 使用 `--network network.json`，每项包含同样的场景与输入签名，以及必填 provenance（真实模型、版本、层/节点和提取来源）。没有真实网络签名时报告缺口，不能用合成大 Shape 冒充网络用例。NET02 原模型端到端验证、NET03 档位/连续执行、性能对照和负向日志审查另附报告；本脚本不会自动把这些未执行项标为通过。

仓内已标记网络的回归可执行 `python3 matmul/quant_batch_matmul_v3/tests/st/mix_nd/generate_repo_regressions.py <独立用例目录> --seed <本轮seed>`，再用 runner 执行。该脚本保持原始 Shape 和量化签名，随机生成可回放输入；由于源 CSV 缺少模型版本和层信息，`network_supplied` 仍为 false。

## 本地检查与当前状态

```bash
python3 -m unittest discover -s matmul/quant_batch_matmul_v3/tests/st/mix_nd -p 'test_*.py' -v
```

2026-09-09 已在 114 服务器 guiruoyu2 容器完成 1009 条不同 Mix Kernel 用例及两条仓内网络标签回归，全部通过精度及越界检查；15 类场景均有实际 N0/N1/N2 证据。对应 1011 条 ACLNN 接口用例全部通过精度检查。另有 16 条相邻 Cube 通过、9 条负向用例命中预期 host 拒绝、9 项 Python 自测通过。详见 [设备验证记录](VALIDATION_20260909.md)。迁移前基线差分、完整模型和性能验收仍待补充。
