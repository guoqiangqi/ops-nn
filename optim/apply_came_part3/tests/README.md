# ApplyCamePart3 测试

本目录只保存可复现的测试代码、固定输入集和必要说明。测试运行产生的原始日志、设备输出和
对比明细保存在仓外验证目录；myOpen对应交付目录只保存规定的正式结果表。

## 目录职责

- `assets/`：TTK 共用 PyTorch golden。
- `generalization/`：800 例 release-kernel 泛化输入集。
- `precision/`：104 例 CPU FP64、A100、Ascend 950 三方精度输入集及执行脚本。
- `performance/`：200 例 NPU/A100 同名性能输入集和 CUDA Events 基准脚本。
- `st/`：常规 ST、50 例 GEIR 输入集和内部 ACLNN ABI harness。
- `ut/`：op-host C++ UT 与 golden Python UT。

## 生成固定用例

在仓库根目录运行：

```bash
python3 optim/apply_came_part3/tests/generate_cases.py
```

该命令一次确定性生成以下四份输入；生成后应由代码评审确认 CSV 没有非预期变化：

- `generalization/ttk_kernel_apply_came_part3_generalization_800.csv`
- `precision/ttk_kernel_apply_came_part3_precision_104.csv`
- `performance/ttk_kernel_apply_came_part3_perf_200.csv`
- `st/arch35/ttk_geir_apply_came_part3_50.csv`

## 运行入口

基础构建与单元测试：

```bash
bash build.sh --opkernel --ops=apply_came_part3 --soc=ascend950 -j8
bash build.sh -u --ophost --ops=apply_came_part3 --soc=ascend950 --cov -j8
python3 -m unittest -v optim/apply_came_part3/tests/ut/test_golden.py
```

800 例 release-kernel 泛化：

```bash
mkdir -p log/apply_came_part3
ASCEND_CUSTOM_OPP_PATH=<isolated-release-vendor> \
python3 -m ttk kernel \
  -i optim/apply_came_part3/tests/generalization/ttk_kernel_apply_came_part3_generalization_800.csv \
  -d false -b release --dev 1 --pc 1 --run 3 --seed 42 --compare close \
  --plugin optim/apply_came_part3/tests/assets/golden.py \
  -o log/apply_came_part3/generalization_raw_800.csv
```

50例GEIR使用`st/arch35/ttk_geir_apply_came_part3_50.csv`。同批输入分两次执行：三方精度加载
`assets/golden.py`并使用`--compare cross_check`；最优GPU性能加载
`assets/golden_performance.py`并使用`--xpu-perf`。两次均使用TTK GEIR runner的
`-d true -c false -b release`参数，再按testcase合并结果。正式性能判据统一采用myOpen全局
folded G/N门槛，不使用raw G/N另设门槛。

200 例 A100 CUDA Events 基准：

```bash
python3 optim/apply_came_part3/tests/performance/benchmark_gpu_cuda_events.py \
  --input optim/apply_came_part3/tests/performance/ttk_kernel_apply_came_part3_perf_200.csv \
  --output log/apply_came_part3/apply_came_part3_gpu_cuda_events_200.csv \
  --warmup 20 --iterations 100 --repeats 5
```

三方精度先基于 NPU dump 生成 A100 同输入输出，再用正式 TTK `cross_check` L1
生成逐输出报告：

```bash
python3 optim/apply_came_part3/tests/precision/three_way_precision.py \
  --cases optim/apply_came_part3/tests/precision/ttk_kernel_apply_came_part3_precision_104.csv \
  --dump-dir <npu-dump-dir> --gpu-dir <gpu-output-dir>

python3 optim/apply_came_part3/tests/precision/formal_precision_report.py \
  --cases optim/apply_came_part3/tests/precision/ttk_kernel_apply_came_part3_precision_104.csv \
  --dump-dir <npu-dump-dir> --gpu-dir <gpu-output-dir> \
  --npu-result <npu-result.csv> --ttk-path <ops-test-kit-root> \
  --output log/apply_came_part3/precision_detail.csv \
  --summary log/apply_came_part3/precision_summary.json
```

mixed-tolerance 只是诊断项，可通过 `--mixed-tolerance-path`加载，或用
`--no-mixed-tolerance`显式跳过；两种情况都不改变正式 L1 结论。内部 ACLNN ABI 入口为
`st/aclnnApplyCamePart3/aclnn_apply_came_part3_144_cases.cpp`。运行依赖实际的 dump、release vendor
和设备环境，运行产物写到仓外验证目录；myOpen的`05_test_result/`仅保存正式结果表。
