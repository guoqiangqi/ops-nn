# BNTrainingUpdate 两条问题用例验证

本次仅验收 `BNTrainingUpdate_L1_021` 和
`BNTrainingUpdate_L1_rangebound_highpre_148`，未运行 L0/L1 全量。
用例取自指定仓库 `dong-yanrong/operator_test_case` 的 main 提交
`19197f5628e01ef429da3ea69cef63d531866adc`。专项 CSV
`../st/arch35/ttk_geir_bn_training_update_targets.csv` 保留两条原始用例的全部参数。

## 根因与修复

- `L1_021`：square_sum 为负数，原内核直接返回负的 batch variance，
  并对 `variance + epsilon` 取绝对值后开方；FP16 输出又被饱和截断。
  seed=42 下 batch variance 的 1490802 个通道全部超差，running variance
  及 y 的非有限值分类也失败。修复为先将 batch variance 截到零，
  再统一用于归一化、running variance 和 batch variance 输出；
  y 直接转换为输入类型，保留 Inf/NaN。
- `rangebound_highpre_148`：FP32 sqrt/div 的两次舍入使 multiplier 偏移约
  1 ULP，x 为 FP32 最大值时将该误差放大。seed=57 下旧内核 y 的三方
  RMSE 比值为 `2.1050227299617665`，超过 `1.5`。使用 FMA 计算 sqrt 和
  除法的残差并补偿系数后，该比值降为 `1.006729184924911`。
  极大系数及非有限值继续保持原有 FP32 运算分类。

旧目录的 golden 强制使用 FP32，且含绝对值开方、FP16 饱和处理。
现已同步当前工作分支中符合 CANN 动态实现的参考适配：NumPy 在 Promote
模式使用 FP64，Torch 参考独立使用 FP32。比较标准和阈值未放宽。
本地原生实现依据为 CANN 9.1.0 的
`opp/built-in/op_impl/ai_core/tbe/impl/ops_legacy/dynamic/bn_training_update.py`。

## 验证结果

在 Ascend950PR 上使用 TTK GEIR、`--compare cross_check --provider torch
--golden-mode Promote`，两条用例在 seed=42、57 下均为五个输出全部 PASS；
Torch provider 状态也均为 PASS。seed=42 下 148 的 RMSE 比值为
`1.0332059779846603`。原目录参考契约测试 14 项全部通过。
基线与修复版本使用独立编译缓存，避免加载旧的内核二进制。

本机证据目录：`/tmp/bn_accuracy_20261109/`。
`baseline_targets_retry.csv` 和 `baseline_148_seed57.csv` 为旧内核复现结果；
`fixed_targets_fresh.csv` 和 `fixed_seed57.csv` 为修复后的设备结果；
`target_validation.json` 检查全部五个输出的三方指标、Torch 状态、原始
用例参数和源码哈希。源码已同步到用户指定的 `/data/d30048568/cann/code/ops-nn/`。

## 跨机器反馈后的精确抵消修复

此前 `L1_021` 在 seed=42 下虽为 PASS，但 y 仍有 1 个小值误差点，
因此少数种子的 PASS 不能证明该边界已解决。进一步检查发现，当
`x == batch_mean` 且系数很大时，FP32 和 FP64 的仿射计算均可能丢失 offset，
返回零；居中计算却会恢复这个 offset。仅检查系数小于 `2^64` 和结果有限，
不能避免这种差异。

使用原用例数值范围构造的稳定复现：NCHW `(2, 1, 2, 2)`，x=1.25，
sum=10，square_sum=-0.001，scale=-1，offset=-0.5，epsilon 保持原值。
旧内核的 8 个 y 均为 -0.5，而 FP64 golden 和 Torch 均为 0，三方小值
错误计数比为 8，超过阈值 2。

修复在 x 与 batch_mean 完全相等、且 offset 小到会在 FP64 仿射加数中
被舍入丢失时保留原有仿射结果。其他抵消场景继续使用居中计算；Golden、
Torch 参考和比较阈值均未修改。精度专项 CSV 新增 NCHW、NHWC 两条稳定
复现，以及一条检查较小系数下仍保留 offset 的用例。

修复后原始 `L1_021` 在静态 seed=42、123 及动态 seed=42 下均为五个输出
三方 PASS，y 的小值误差点均为 0。13 条相关精度专项回归全部通过；
原始用例加 3 条新增回归的动态测试也全部通过。未运行 L0/L1 全量。

本次复现和验证证据位于 `/tmp/bn_021_cross_machine_b798zcct/`，
`verification.json` 审计原始参数、源码哈希、Torch 状态及全部逐输出指标。
另一台机器报告的失败是否属于同一原因，仍需对照其具体命令和失败指标。
