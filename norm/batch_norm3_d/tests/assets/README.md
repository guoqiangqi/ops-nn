# BatchNorm3D 报告问题回归

这些资产针对 Ascend 950 上已复现的问题。使用本算子的原始 `golden.py`，不改 golden、容差或输入来掩盖失败。

| 资产 | 用途 |
| --- | --- |
| `generate_nonfinite_cases.py` | 生成三条 Welford 路径、两种输入 dtype 的 36 例固定输入，包含正/负 Inf、混合 Inf、单个 Inf、NaN 和有限值对照。 |
| `batch_norm3d_extreme_constant.csv` | FP32 正负最大有限常量，覆盖归约尾块及 partial-mean buffer 尾部；均值应保持输入值，方差应为零。 |
| `batch_norm3d_infer_scale.csv` | 五条推理路径，分别用有限大方差和 Inf 方差验证有限值乘 scale 溢出时的替代计算路径，避免中间乘法溢出。 |
| `batch_norm3d_large_variance.csv` | 五条推理路径、两种 dtype，方差为 FP32 最大有限值；输出放大到可检测范围，避免零输出被绝对误差掩盖。 |
| `batch_norm3d_reported_numeric.csv` | 保留报告 L1_007 / L1_162 / L1_230 / L1_297 及顺序对照 L1_088 / L1_327 原始形状、参数与输入范围的回归。 |
| `batch_norm3d_const_regression.csv` | `R=118,C=14444` 的常量形状编译与执行，覆盖报告 L1_511 的循环展开问题；包含 fp16/fp32。 |
| `batch_norm3d_invalid_formats.csv` | 三条负向用例：属性与输入格式矛盾、属性枚举非法。预期在 tiling 拒绝，不能把 TTK 的 SKIP 当作精度通过。 |
| `batch_norm3d_geir_regression.csv` | 两种布局、两种 dtype、训练/推理、可选属性省略、M=1 及示例常量输入的 GEIR 回归。 |
| `batch_norm3d_regression.csv` | 40 条边界诊断，覆盖 full_reduce 的向量尾部和 block_split_r。包含已有的 FP32 近零 MARE 超限，应用相同冻结输入比较基线与修改结果，不是全绿验收集。 |

## 准备

在任务目录中分别准备源码、`ops-test-kit`、`MyTestCase` 和独立的基线/修改 CANN 安装。先加载当前待测安装及其算子包的环境；构建有效并行度不超过 8。TTK 执行始终显式使用 `--pc=1`。

```bash
export BN3D_TASK_ROOT=/path/to/task
export BN3D_ASSETS="$BN3D_TASK_ROOT/ops-nn/norm/batch_norm3_d/tests/assets"
mkdir -p "$BN3D_TASK_ROOT/MyTestCase/BatchNorm3D"
cp "$BN3D_ASSETS"/batch_norm3d_*.csv "$BN3D_TASK_ROOT/MyTestCase/BatchNorm3D/"
python3 "$BN3D_ASSETS/generate_nonfinite_cases.py" \
  --output "$BN3D_TASK_ROOT/MyTestCase/BatchNorm3D/welford_regression"
cd "$BN3D_TASK_ROOT/ops-test-kit"
export TILINGKEY_PAR_COMPILE=1 CMAKE_BUILD_PARALLEL_LEVEL=8 MAX_JOBS=8
```

CSV 中的 `op_name=batch_norm3_d` 对应安装入口及 golden 注册键。报告原件的 `BatchNorm3D` 是 GE 算子类型名，不能直接假设是 TTK golden 的查找键。

## 执行

以下 `stat_rel_err` 是显式的两方诊断标准。交付 golden 声明 `cross_check`，最终验收如果使用该标准，必须提供真实第三方结果；没有第三方时不能声称完成三方验证。

```bash
python3 -m ttk kernel --pc=1 --devices=0 -d=false -b=release \
  --plugin "$BN3D_ASSETS/golden.py" --compare stat_rel_err \
  -i "$BN3D_TASK_ROOT/MyTestCase/BatchNorm3D/welford_regression/cases.csv"

python3 -m ttk kernel --pc=1 --devices=0 -c -d=false \
  --plugin "$BN3D_ASSETS/golden.py" --compare stat_rel_err \
  -i "$BN3D_TASK_ROOT/MyTestCase/BatchNorm3D/batch_norm3d_const_regression.csv"

python3 -m ttk kernel --pc=1 --devices=0 -d=false -b=release \
  --plugin "$BN3D_ASSETS/golden.py" --compare stat_rel_err \
  -i "$BN3D_TASK_ROOT/MyTestCase/BatchNorm3D/batch_norm3d_extreme_constant.csv"

python3 -m ttk geir --pc=1 --devices=0 \
  --plugin "$BN3D_ASSETS/golden.py" --compare stat_rel_err \
  -i "$BN3D_TASK_ROOT/MyTestCase/BatchNorm3D/batch_norm3d_geir_regression.csv"
```

静态编译必须检查 `cst_kernel_name`/`cst_compile_s`，`COMPILE_ONLY` 和进程退出码本身不能证明编译成功。预编译包验证检查 `bin_compile_s=BINARY_MATCH` 以及 `bin_precision`，JIT 通过不能代替 binary 验证。

对 40 条诊断用例，先用基线执行 `--no-prof --dump in,golden --manual-data-dirs <任务 MyTestCase 内目录>` 保存输入和 golden，再分别加载该目录运行两套 CANN；保留未通过行及完整 `precision_metrics`。资源准入、golden 生成失败、编译失败和算子数值失败需要分别记录。

full_reduce 的 UB 越界需要使用已插桩 JIT kernel 和 mssanitizer memcheck 检查，普通 TTK GM 哨兵检查不能证明 UB 子缓冲安全。正向精度、负向拒绝和内存检查各自独立判定。
