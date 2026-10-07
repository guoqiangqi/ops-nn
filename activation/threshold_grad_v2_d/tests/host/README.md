# ThresholdBackward ACLNN 标杆 Host 回归

在具有 CPU PyTorch、NumPy 和 TTK 的 Python 环境中，从仓库根目录执行：

```bash
python3 activation/threshold_grad_v2_d/tests/host/test_aclnn_golden_selection.py
```

TTK 需可导入；若使用其源码目录，将该目录添加到 Python 模块搜索路径。
测试导入实际 `tests/assets/golden.py`，直接调用 ACLNN 注册的入口，并使用
CPU ATen `threshold_backward` 核对有限 feature 下的输出。

三个测试方法共执行 246 次标杆调用：78 次特殊值及标量调用覆盖 FP16、BF16、
FP32 的被屏蔽/保留 Inf、NaN、有符号零，边界等于 threshold，广播、非连续视图、
8 维和 Tensor threshold；168 次常规调用覆盖三个浮点类型与四个整数类型、
两个 seed、三个整数 threshold、向量、矩阵、8 维及空 Tensor。

检查输出容器、shape、dtype、device、有符号零及输入/预分配 out 的原始字节。
修复前 48 个子用例失败，修复后全部通过；168 个常规返回值修复前后逐字节一致。
此验证不调用 NPU、ACLNN Device 接口或验证 Kernel 性能。feature 为 NaN 的设备
语义由既有 Issue #4736 跟踪，本次保留标杆原有的 `self > threshold` 判断条件。
