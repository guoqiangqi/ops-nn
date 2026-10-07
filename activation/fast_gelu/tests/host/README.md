# FastGelu标杆Host回归

安装NumPy、PyTorch（CPU版即可）和`ml_dtypes`后，从仓库根目录执行：

```bash
python3 activation/fast_gelu/tests/host/test_scalar_golden.py
```

三个unittest方法调用真实`fast_gelu_golden`共81次：21个零维输入、54个既有Tensor控制与6个空Tensor形状控制。覆盖FP16、FP32、BF16、正负值、有符号零、0/1/2/8维，以及连续和跨步输入。

独立数值参考使用CPU FP64的`torch.nn.functional.silu(1.702 * x) / 1.702`，再转换为输入dtype。断言检查dtype、原始输入形状（标量为`()`），以及输入字节和形状不变。空Tensor检查输出形状与dtype，不提供数值精度证据。

这些测试只验证Host参考函数，不调用CANN SDK、ACLNN接口、NPU Kernel或TTK设备对比路径。
