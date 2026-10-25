# BatchNorm3D报告问题回归

这些资产用于复现和回归<term>Ascend 950PR&950DT系列产品</term>上的报告问题，使用本算子的`golden.py`。

| 资产 | 用途 |
| --- | --- |
| `generate_nonfinite_cases.py` | 生成AR、RA和分核归约问题形状、两种输入dtype的36例固定输入，包含正/负Inf、混合Inf、单个Inf、NaN和有限值对照。 |
| `generate_precision_cases.py` | 生成50例固定输入，覆盖FP32两种布局及FP16通道末维训练、两种dtype的五条推理路径，包含近零抵消、均值低位与Inf scale、不同数量级的大输入、常量、通道尾部、epsilon边界和Inf偏置。 |
| `batch_norm3d_extreme_constant.csv` | FP32正负最大有限常量，覆盖归约尾块及partial-mean buffer尾部；均值应保持输入值，方差应为零。 |
| `batch_norm3d_infer_scale.csv` | 五条推理路径，分别用有限大方差和Inf方差验证有限值乘scale溢出时的替代计算路径，避免中间乘法溢出。 |
| `batch_norm3d_large_variance.csv` | 五条推理路径、两种dtype，方差为FP32最大有限值；输出放大到可检测范围，避免零输出被绝对误差掩盖。 |
| `batch_norm3d_reported_numeric.csv` | 保留报告L1_007 / L1_162 / L1_230 / L1_297及顺序对照L1_088 / L1_327原始形状、参数与输入范围的回归。 |
| `batch_norm3d_const_regression.csv` | `R=118,C=14444`的常量形状编译与执行，覆盖报告L1_511的循环展开问题；包含fp16/fp32。 |
| `batch_norm3d_invalid_formats.csv` | 三条负向用例：属性与输入格式矛盾、属性枚举非法。预期在tiling拒绝，不能把TTK的SKIP当作精度通过。 |
| `batch_norm3d_geir_regression.csv` | 两种布局、两种dtype、训练/推理、可选属性省略、M=1及示例常量输入的GEIR回归。 |
| `batch_norm3d_regression.csv` | 40条边界诊断，覆盖向量尾部、分核归约及近零输出；使用相同冻结输入比较基线与修改结果。 |

## 准备

在任务目录中分别准备源码、`ops-test-kit`、`MyTestCase`和独立的基线/修改CANN安装。按[编译安装指南](../../../../docs/zh/install/compile.md)加载当前待测安装及自定义算子包的环境，确认`ASCEND_CUSTOM_OPP_PATH`指向待测包。构建有效并行度不超过8，TTK执行始终显式使用`--pc=1`。

```bash
export BN3D_TASK_ROOT=/path/to/task
export BN3D_ASSETS="$BN3D_TASK_ROOT/ops-nn/norm/batch_norm3_d/tests/assets"
mkdir -p "$BN3D_TASK_ROOT/MyTestCase/BatchNorm3D"
cp "$BN3D_ASSETS"/batch_norm3d_*.csv "$BN3D_TASK_ROOT/MyTestCase/BatchNorm3D/"
python3 "$BN3D_ASSETS/generate_nonfinite_cases.py" \
  --output "$BN3D_TASK_ROOT/MyTestCase/BatchNorm3D/welford_regression"
python3 "$BN3D_ASSETS/generate_precision_cases.py" \
  --output "$BN3D_TASK_ROOT/MyTestCase/BatchNorm3D/precision_regression"
cd "$BN3D_TASK_ROOT/ops-test-kit"
export TILINGKEY_PAR_COMPILE=1 CMAKE_BUILD_PARALLEL_LEVEL=8 MAX_JOBS=8
```

CSV中的`op_name=batch_norm3_d`对应安装入口及golden注册键。报告原件的`BatchNorm3D`是GE算子类型名，不能直接假设是TTK golden的查找键。

## 执行

以下命令按报告要求采用NPU输出与CPU Golden的两方比对，显式指定`stat_rel_err`。插件默认声明`cross_check`，因此复现本轮报告时需要保留该命令行参数。

Golden的归约和归一化使用float64中间计算。epsilon先转换为接口声明的float32属性值，再提升为float64参与计算，确保参考值与算子接收的是同一个参数。

以下固定测例单例输入不超过140MiB；确认有足够内存后，使用`--no-memory-check`避免TTK将容器页缓存计入已用内存而阻止执行。扩展测例规模时需重新评估内存用量。

```bash
python3 -m ttk kernel --pc=1 --devices=0 --no-memory-check -d=false -b=release \
  --plugin "$BN3D_ASSETS/golden.py" --compare stat_rel_err \
  -i "$BN3D_TASK_ROOT/MyTestCase/BatchNorm3D/welford_regression/cases.csv"

python3 -m ttk kernel --pc=1 --devices=0 --no-memory-check -d=false -b=release \
  --plugin "$BN3D_ASSETS/golden.py" --compare stat_rel_err \
  -i "$BN3D_TASK_ROOT/MyTestCase/BatchNorm3D/precision_regression/cases.csv"

python3 -m ttk kernel --pc=1 --devices=0 --no-memory-check -c -d=false \
  --plugin "$BN3D_ASSETS/golden.py" --compare stat_rel_err \
  -i "$BN3D_TASK_ROOT/MyTestCase/BatchNorm3D/batch_norm3d_const_regression.csv"

python3 -m ttk kernel --pc=1 --devices=0 --no-memory-check -d=false -b=release \
  --plugin "$BN3D_ASSETS/golden.py" --compare stat_rel_err \
  -i "$BN3D_TASK_ROOT/MyTestCase/BatchNorm3D/batch_norm3d_extreme_constant.csv"

python3 -m ttk geir --pc=1 --devices=0 --no-memory-check \
  --plugin "$BN3D_ASSETS/golden.py" --compare stat_rel_err \
  -i "$BN3D_TASK_ROOT/MyTestCase/BatchNorm3D/batch_norm3d_geir_regression.csv"
```

静态编译必须检查`cst_kernel_name`/`cst_compile_s`，`COMPILE_ONLY`和进程退出码本身不能证明编译成功。预编译包验证检查`bin_compile_s=BINARY_MATCH`以及`bin_precision`，JIT通过不能代替binary验证。

对40条诊断用例，先用基线执行`--no-prof --dump in,golden --manual-data-dirs <任务MyTestCase内目录>`保存输入和golden，再分别加载该目录运行两套CANN；保留未通过行及完整`precision_metrics`。`--no-prof`只用于准备冻结数据，验收执行必须移除该参数；`SUPPRESSED`表示未执行，不能计为通过。资源准入、golden生成失败、编译失败和算子数值失败需要分别记录。

full_reduce的UB越界需要使用已插桩JIT kernel和mssanitizer memcheck检查，普通TTK GM哨兵检查不能证明UB子缓冲安全。正向精度、负向拒绝和内存检查各自独立判定。
