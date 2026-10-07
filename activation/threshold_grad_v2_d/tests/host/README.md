# ThresholdBackward ACLNN 标杆 Host 回归

在具有 CPU PyTorch 和 NumPy 的 Python 环境中，从仓库根目录执行：

```bash
python3 activation/threshold_grad_v2_d/tests/host/test_aclnn_golden_selection.py
```

测试导入完整的实际 `tests/assets/golden.py`，直接调用注册的 ACLNN 入口，
并以独立 CPU ATen `threshold_backward` 为参考。TTK 转换器只在实际 Kernel
入口调用时导入；本回归不调用该入口，不需要 TTK，也未模拟或替换转换器。

六个测试方法共执行 238 次标杆调用：

- 78 次非有限梯度与标量调用覆盖 FP16、BF16、FP32 的屏蔽及保留 Inf、NaN、
  有符号零、阈值边界、广播、非连续视图、8 维与 Tensor threshold。
- 144 次常规调用覆盖三个浮点类型及 INT8、UINT8、INT32，两个 seed、
  三个整数 threshold，以及向量、矩阵、8 维和空 Tensor。
- 8 次 INT64 控制仅使用 threshold=0，对应公共 API 的 regbase 支持限制，
  不扩展为非零阈值或非 regbase 的支持声明。
- 6 次 NaN self 调用验证 `self <= threshold ? 0 : gradOutput` 的 Select 语义；
  NaN self 保留梯度。
- 2 次低精度十进制阈值调用以 0.8 验证 FP16、BF16 的 FP32 比较边界。

检查返回容器、shape、dtype、device、有符号零，以及输入和预分配 out 的原始字节。
低精度 self 和浮点 threshold 在比较前使用 FP32，结果保持 gradOutput 的 dtype。

ACLNN 分派将 regbase 的 FP16/BF16/FP32 零阈值路径交给当前上游已有 Select 实现的
ThresholdGradV2，避免 ReluGrad arch35 乘法掩码使被屏蔽的 Inf、NaN 梯度变为 NaN；
整型零阈值、非 regbase 和非零阈值分派保持当前上游行为。

本 Host 回归不验证 C++ UT、regbase 设备分支、原生构建或 Kernel 性能。
这些验证需分别查看原生门禁、CI 及匹配架构的设备运行结果。


## 当前上游分派复核

本次整合保留最新上游的非零阈值分派和 dtype 检查。仅 regbase 的 FLOAT16/BFLOAT16/FLOAT32 零阈值跳过 ReluGrad，进入已有 ThresholdGradV2；其 arch35 DAG 使用 COMPARE_MODE_LE 与 Select(条件为真选零，否则选梯度)，保留 NaN features 的梯度传播。

ThresholdGradV2 当前注册不包含 int64，因此整型零阈值仍保留已有 ReluGrad 路径，不将 int64 错误转入不支持的算子。int64 仍只覆盖 regbase 且 threshold=0，未放宽 API 支持范围。该 C++ 分派与已有 DAG 的核对属于源码验证，设备编译/执行以当前提交的官方 CI 与后续设备实测为准；本轮没有运行 NPU。
