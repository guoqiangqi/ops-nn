# BNTrainingUpdate 三方精度验证

当前修改基于 `dev_cw_bn` 的 `d8e5af248`。用例来自指定仓库
`dong-yanrong/operator_test_case` 的 `main` 提交
`19197f5628e01ef429da3ea69cef63d531866adc`，L0 共 50 条，L1 共 610 条。
用例参数、Golden、Torch 三方参考及比较容差保持原值。

## 已确认的问题与修复

- `BNTrainingUpdate_L1_rangebound_highpre_180`：原有系数残差补偿将一个
  系数提高 1 ULP，使有限乘积溢出。seed=42 的通道 14428 中，系数从
  `4.1936427297955087e37` 变为 `4.1936429833256287e37`，最终 y 从
  `3.3819788283874237e38` 变为 Inf。极大系数使用三方原有的 FP32 sqrt/div
  舍入顺序，避免补偿改变非有限值分类。
- `BNTrainingUpdate_L1_302`：两个较大的仿射中间量相减，舍入误差放大小数值域
  的误差点数。仅在仿射结果绝对值小于 addend 绝对值、且系数非极大时改用
  `multiplier * (x - batch_mean) + offset`，同时为原有仿射结果和新结果检查
  有限性。seed=42 的小数值超差点从 35 个降为 0 个，三方为 13 个。
- `BNTrainingUpdate_L1_rangebound_highpre_178`：x 远大于 batch_mean 时，中心化
  会引入不必要的减法舍入。仅在发生仿射抵消时启用中心化，其他元素保持原有
  仿射计算，避免该用例的三方 RMSE 比值从 1.0 增大到 1.514。
- `BNTrainingUpdate_L1_445`：当前基线在 seed=42 下通过；保留原始用例进行回归，
  最终版本在 seed=0、1、42、123、2026 下均通过，动态模式也通过。

系数和归一化同时保留原有极值及非有限处理。新增 offset 临时量复用输入类型转换后
空闲的 UB buffer，不增加 tiling 的 buffer 数或大小。

## 验证方法

使用 TTK GEIR 在线编译，显式指定 `--compare cross_check --provider torch
--golden-mode Promote --seed 42`。每条用例同时检查 Torch provider 成功、
五个输出均为三方 PASS。混合容差结果不能代替三方验收结果。

CPU 参考契约检查：

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 OMP_NUM_THREADS=2 \
python3 -m unittest discover -s norm/bn_training_update/tests/assets -p 'test_golden*.py' -v
```

精度专项回归保留两条既有用例，并加入原始 445、180、302、178 及四条紧凑边界用例：

```bash
python3 -m ttk geir \
  -i "$OPS_NN_ROOT/norm/bn_training_update/tests/st/arch35/ttk_geir_bn_training_update_precision.csv" \
  --plugin "$OPS_NN_ROOT/norm/bn_training_update/tests/assets/golden.py" \
  --compare cross_check --provider torch --golden-mode Promote --seed 42
```

## 验收状态

最终内核版本的 658 条常规资源用例全部三方 PASS：L0 50 条、L1 608 条。
精度专项回归 10 条全部通过；445、180、302、178 在五个随机种子下全部通过，
并在 seed=42 下通过动态模式三方验证。CPU 参考契约 14 项通过。
`BNTrainingUpdate_L1_upboundary_highpre_114` 已按原始 2^32 个 FP16 元素尺寸完成三方测试，五个输出全部通过。
原始用例合计为 659/660 PASS：L0 50/50、L1 609/610。

尚未达到全部 660 条三方 PASS 的验收条件。`BNTrainingUpdate_L1_upboundary_highpre_118`
声明的输入输出合计 176 GiB。GE 编译摘要确认 mean、variance 两组输入输出地址
复用；独立分配诊断仍实际请求 154618822656 字节，即 144 GiB，导致单卡
128 GiB HBM 上的 `aclrtMalloc` 返回 `Memory_Allocation_Failure(EL0004)`。
该诊断使用相同形状和类型、零值虚拟映射输入，仅用于确认分配限制，不能作为精度 PASS。
完整原始用例仍需更大显存的兼容设备，并相应提高 TTK 的 HBM 检查上限后补测；不能将资源受限或未执行结果算作 PASS。


本机验证证据目录：`/tmp/bn_reanalysis_20261107/`。
`original_case_summary.csv` 覆盖全部 660 条原始用例；
`verification_audit.json` 检查逐输出三方指标、Torch provider 状态、用例来源及源码哈希。
`allocation_probe_run.log` 记录 118 的 GE 实际内存分配错误。
