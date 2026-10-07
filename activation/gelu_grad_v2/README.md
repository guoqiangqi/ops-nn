# GeluGradV2

本目录仅包含GeluGradV2算子对应的aclnn接口；如您想要贡献该算子的AscendC实现，请参考[贡献流程](../../CONTRIBUTING.md)。

## 运行Host标杆回归

安装NumPy、SciPy、CPU版PyTorch和ml_dtypes后，在仓库根目录执行：

```bash
python3 activation/gelu_grad_v2/tests/host/test_approximate_mode.py
```

测试在CPU上调用已注册Kernel标杆，并对两个approximate模式与正向GELU的自动求导结果进行比较，覆盖三种浮点类型、梯度权重、非连续输入、标量、空张量和八维张量。缺省模式与显式none的结果逐字节核对；两个模式均显式回写输入dtype，FLOAT32输出为float32，与NumPy版本无关。Host测试不能替代NPU上的算子ST或设备精度验证。
