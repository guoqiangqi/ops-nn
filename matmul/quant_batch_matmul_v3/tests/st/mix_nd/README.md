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

runner 基于仓内 `scripts/ci/ops_st_test.sh` 的 CLI，开启 task profiler，保留默认内存检查。实际服务器的 TTK 版本和选项须执行前核实。先以 `--filter` 小批冒烟再全量执行；带 filter 的报告不能作为全量完成。ACLNN 使用 aclnnQuantMatmulV4 入口，以覆盖带 pertokenScale 的 V3 内核通路。

相邻 Cube CSV 使用原 `matmul/quant_batch_matmul_v3/tests` plugin，因为双 scalar Cube 的合并 scale/截断与普通 Mix 不同。负向用例单独运行，必须在 host checker 日志中确认对应拒绝原因；Golden 异常、编译失败、缺库、设备故障不能冒充预期拒绝。

## 路由、网络与泛化闭环

N0：API level=2、kernel type=2、batch mode=1；N1：2/3/1；N2：2/2/0。N3 不在 host 准入范围。RG05 仅产生 AL1 候选，不能从 Shape 或用例名推定命中。实际未覆盖 N1 时应依据 tiling 参数继续补采，保留原失败/回退结果。

将实际 TTK 精度结果和 tiling/profiler 数据按 case_id 关联为 evidence JSON 数组，每项包含 `case_id`、`precision_status`、`api_level`、`kernel_type`、`batch_mode`、`log_path`。只可填写实际日志中的值，并随报告归档原日志。然后执行：

```bash
python3 matmul/quant_batch_matmul_v3/tests/st/mix_nd/check_coverage.py /tmp/qbmm-mix-nd-<run-id>/manifest.json /tmp/qbmm-mix-nd-<run-id>/evidence.json --output /tmp/qbmm-mix-nd-<run-id>/coverage.json
```

RG07 使用 `--feedback feedback.json`，每项需包含父 case 的 scene/a/b/out/scale/bias、batch_a/batch_b、transpose_a/transpose_b、mnk、case_id 及实际 base_m/base_n/base_k。生成器围绕实际 tile 边界继续随机采样。

NET01 使用 `--network network.json`，每项包含同样的场景与输入签名，以及必填 provenance（真实模型、版本、层/节点和提取来源）。没有真实网络签名时报告缺口，不能用合成大 Shape 冒充网络用例。NET02 原模型端到端验证、NET03 档位/连续执行、性能对照和负向日志审查另附报告；本脚本不会自动把这些未执行项标为通过。

## 本地检查与当前状态

```bash
python3 -m unittest discover -s matmul/quant_batch_matmul_v3/tests/st/mix_nd -p 'test_*.py' -v
```

当前已执行生成器覆盖/复现检查，以及 INT8 bias、FP8 转置、token/channel 和多维 Batch bias 的独立数值自测。TTK/NPU、HIF8 设备精度、实际路由、基线差分、网络和性能尚未执行；需连接用户指定的 114 服务器及 guiruoyu2 容器后验证。
