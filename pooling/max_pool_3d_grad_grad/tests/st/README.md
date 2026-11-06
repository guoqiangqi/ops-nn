# TensorFlow E2E cases / TensorFlow E2E用例

`arch35/ttk_e2e_max_pool_3d_grad_grad_tf_st.csv` contains 92 FP16 cases for
`tf.raw_ops.MaxPool3DGradGrad`: 80 migrated functional cases and 12 small numerical
branch cases. The TF API uses `orig_input`, `orig_output`, `grad` and `padding`;
the Kernel/GEIR interface uses `orig_x`, `orig_y`, `grads` and `pads`.

该CSV包含92条FP16用例：80条迁移功能用例和12条小型数值分支用例。TF接口使用
`orig_input`、`orig_output`、`grad`和`padding`，Kernel/GEIR接口使用
`orig_x`、`orig_y`、`grads`和`pads`。

## Case provenance / 用例来源

The 80 migrated cases retain their original shapes, FP16 types and pooling
attributes from the following NewSIMT files. Their input ranges are changed to
`orig_input=0`, `orig_output=0`, `grad=1`, so every valid window must write a
nonzero gradient. This avoids accidental all-zero coverage from unrelated random
input/target ranges. Each CSV row records its source case ID and aggregate tensor
size in `remark`.

80条迁移用例保留以下NewSIMT文件中的原始shape、FP16类型和池化属性。输入数值范围
改为`orig_input=0`、`orig_output=0`、`grad=1`，使每个有效窗口必须输出非零梯度，
避免独立随机生成的输入与目标不匹配而退化成全零验证。每行`remark`记录源用例ID与
输入输出张量总字节数。

- `MaxPool3DGradGrad/outputs/max_pool_3d_grad_grad/test_case/op_stdesign/testcases/MaxPool3DGradGrad_l0_functional.csv`: 13 cases; SHA256 `d8afc013b0a24c244bd7551c89ca4e17dc8e7a07231a4cf261048229a1b6acf2`.
- `MaxPool3DGradGrad/outputs/max_pool_3d_grad_grad/test_case/op_stdesign/testcases/MaxPool3DGradGrad_l1_functional.csv`: 67 cases; SHA256 `f99e5b609731c28ba946ccd0a32ad479bf817d52f2c9de018786c519834432c8`.

Selection requires positive static rank-5 shapes, equal `orig_input`/`grad`
shapes, and a pooling output shape consistent with the attributes. Window and
stride attributes are expanded to `[1,D,H,W,1]`; all-zero `pads` becomes `VALID`,
and any nonzero padding entry becomes `SAME`. Unknown shapes, invalid attribute
combinations, non-FP16 cases and cases above 3,000,000,000 tensor bytes are excluded.

筛选要求静态正维度rank-5、`orig_input`与`grad`形状一致、池化输出形状符合属性。
窗口和步长扩展为`[1,D,H,W,1]`；`pads`全零转换为`VALID`，任一非零转换为`SAME`。
排除未知形状、非法属性组合、非FP16及输入输出张量总量超过3,000,000,000字节的用例。

The 12 supplements cover first-match selection with repeated equal values,
finite no-match, NaN targets, NaN inputs, Inf matches and signed zero, under both
SAME and VALID. Their ranges encode the branches directly; the E2E spec does
not replace `orig_output` with a forward result. The full set contains 19 SAME
and 73 VALID cases, including 10 K1 cases. The largest case is 626,442,804 bytes.

12条补充用例分别在SAME和VALID下覆盖重复相等值的首匹配、有限值无匹配、NaN目标、
NaN输入、Inf匹配和正负零。通过输入范围直接构造分支，E2E Spec不会使用前向结果覆盖
`orig_output`。全套包含19条SAME、73条VALID，其中10条K1；最大单例626,442,804字节。

## Running / 执行

Load the CANN and custom package environments, then use a Python environment
with TensorFlow, `npu_device` and TTK. Run from an empty validation directory so
TTK logs and profiling output do not enter the source tree.

加载CANN与自定义包环境，使用包含TensorFlow、`npu_device`和TTK的Python环境。
从独立验证目录启动，避免TTK日志与profiling输出污染源码目录。

```bash
python -m ttk e2e \
  -i "$OPS_NN/pooling/max_pool_3d_grad_grad/tests/st/arch35/ttk_e2e_max_pool_3d_grad_grad_tf_st.csv" \
  --plugin "$OPS_NN/pooling/max_pool_3d_grad_grad/tests/assets/golden.py" \
  --pc=1 --run=1 --warmup=false --proc-no-reuse --proc-timeout=300 \
  --seed=42 --single-log -l 3 -o tf-e2e-result.csv
```

The independent NumPy reference in `tests/assets/golden.py` checks valid-window
positions in D/H/W order and returns the first matching gradient or zero.
`binary_equal` compares the FP16 outputs. A zero exit status alone is insufficient:
require 92 result rows, all `precision_status=PASS`, and actual NPU kernel execution.

`tests/assets/golden.py`中的独立NumPy参考按D/H/W顺序遍历有效窗口，输出首个匹配
位置的梯度或零，采用`binary_equal`比较FP16输出。命令退出码为零并不代表验证通过；
应确认92条结果均为`precision_status=PASS`且实际执行NPU kernel。

For a runtime that crashes in unrelated graph fusion passes, record the default
failure separately. A run with an explicit `npu_device.global_options().fusion_switch_file`
is an isolated validation configuration; its result must not be reported as a
pass with the default fusion configuration.

若运行环境在无关图融合Pass中崩溃，应单独记录默认配置失败。显式设置
`npu_device.global_options().fusion_switch_file`的验证属于隔离配置，结果不能表述为
默认融合配置通过。
