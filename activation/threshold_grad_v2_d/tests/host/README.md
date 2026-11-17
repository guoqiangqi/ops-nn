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
regbase 的 FP16/BF16 输入、梯度与 threshold 使用 FP32 比较，再将结果转回输入 dtype；整型零阈值和非 regbase 分派保持当前上游行为。

本 Host 回归不验证 C++ UT、regbase 设备分支、原生构建或 Kernel 性能。
这些验证需分别查看原生门禁、CI 及匹配架构的设备运行结果。


## 生产路径 NPU 回归

regbase 的 FP16/BF16 在进入 ThresholdGradV2 前将输入和梯度提升到 FP32，
threshold 保持 FP32 比较精度，结果再转换回原 dtype，避免十进制阈值被提前舍入。
整型零阈值仍走现有 ReluGrad，未扩大 INT64 非零阈值支持范围。

先用仓库官方选项构建包含 kernel binary 的匹配架构算子包（`--jit` 包不包含 kernel binary），
在同一 shell 中 source CANN，并设置 `ASCEND_CUSTOM_OPP_PATH` 到该构建产物的 vendor 目录。
安装匹配的真实 PyTorch/torch_npu 后，从仓库根目录执行：

```bash
python3 activation/threshold_grad_v2_d/tests/smoke/test_aclnn_precision.py \
  --opapi-library /path/to/vendor/op_api/lib/libcust_opapi.so \
  --report /path/to/precision-report.json
```

该回归通过显式库句柄调用实际 ACLNN 两阶段接口，校验符号确实来自指定库，
不会改用 torch_npu 自带算子作为被测对象。19 组覆盖浮点十进制与负阈值、
非有限梯度屏蔽、NaN features、有符号零和整型零阈值，CPU ATen 作为独立参考。
需记录实际 CANN、芯片、PyTorch/torch_npu 版本和报告中的库 SHA256；
此入口需要真实 NPU，不属于默认 Host pre-commit 回归，也不代表所有架构或性能验证。
