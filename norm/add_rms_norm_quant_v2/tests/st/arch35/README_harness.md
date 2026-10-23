# AddRmsNormQuantV2 检查报告回归用例

这些用例覆盖 2026-10-21 联合检查报告 1184 以及本轮复现发现的接口问题。
测试入口为 TTK；使用本算子 `tests/assets/golden.py`，显式传入 `--pc=1`。

| 用例文件 | 用途 | 判定方式 |
| --- | --- | --- |
| `ttk_aclnn_add_rms_norm_quant_v2_harness_contracts.csv` | 正常输入与 rank=0 非法输入 | 正常控制用例成功；标量输入返回参数错误 161002。 |
| `ttk_kernel_add_rms_norm_quant_v2_harness_contracts.csv` | 输出 dtype/shape 及 dst_type 校验 | 正常控制用例成功；非法输出和不一致的 dst_type 在 tiling 阶段拒绝，不能执行 kernel。 |
| `ttk_geir_add_rms_norm_quant_v2_dst_type.csv` | 64 位属性值校验 | dst_type=2 成功；99、4294967298 必须拒绝，后者不能被截断为 2。 |
| `ttk_kernel_add_rms_norm_quant_v2_rstd_buffer.csv` | PERF/NORMAL/SPLIT_REDUCE 与每核超过 8 行 | 对照冻结输入及 golden，数值比较通过，输出保护区无越界。 |
| `ttk_kernel_add_rms_norm_quant_v2_large_epsilon.csv` | 大 epsilon 与正负大值/Inf 量化对照 | 大 epsilon 的归一化结果不因倒数中间下溢而变为 0；全部用例通过比较。 |
| `ttk_kernel_add_rms_norm_quant_v2_stable_numeric.csv` | 有限大数平方/加法溢出、gamma/scale 中间溢出，覆盖 INT8/FP8/HIFLOAT8 输出 | 保留 FP64 参考；稳定归约与量化结果通过比较，真实 Inf/NaN 另行对照。 |

非法输入 CSV 包含正向控制项。TTK 的原始结果会把预期拒绝记为 `FAIL`；应核对
错误发生阶段和错误码，不应要求该文件全部显示 `PASS`，也不能把非预期的加载、
编译、超时或数据生成错误当作成功拒绝。非法输入测试使用 `--golden-mode Disable`。

合法输入的 Master/Revise 对比应先生成一份数据，然后通过
`--manual-data-dirs <冻结数据目录> --golden-mode Enable` 回灌同一输入；
不能仅靠相同随机 seed。正式 kernel 验证使用 `-d=false -b=release`，并核对
`bin_compile_s=BINARY_MATCH` 和 `precision_status`。

rstd 用例只能验证该路径的数值和可观测的越界检测结果。原实现 32B 缓冲区按行
索引的问题同时由实际 tiling 参数与代码索引范围证明；没有 sanitizer 告警时，
不能把数值通过写成“sanitizer 已抓到越界”。

参考数学使用 Torch FP64，避免 FP32/BF16 输入平方的中间溢出；FP16/BF16 输出
先在目标精度网格上舍入，以避免 CPU FP64→FP32→FP16 的双重舍入。
大数用例覆盖 FP32/BF16 及尾块。原始失败结果应归档，修复验证使用同一冻结输入；
不得通过降低 golden 精度或放宽容差使其通过。
