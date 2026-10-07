# Hardtanh反向标杆Host回归

安装NumPy、ml_dtypes和CPU PyTorch后，从仓库根目录执行：

```bash
python3 activation/hardtanh_grad/tests/host/test_aclnn_golden_selection.py
```

测试调用真实的ACLNN和Kernel标杆入口。独立CPU参考对float64 PyTorch正向Hardtanh求导，并对有限features将选中的梯度转换为输入dtype。NaN features按Kernel DAG的显式NaN掩码单独检查，要求保留梯度；正向自动求导的NaN约定与此不同。

覆盖FP16/BF16/FP32、NaN/Inf上游梯度、NaN features、端点和两组上下限、标量/一维/二维/八维与非连续输入、标量Tensor参数，以及输入和输出缓冲区不变。有限值控制同时保持既有Kernel标杆行为。

这些测试只执行Host参考函数，不调用CANN ACLNN接口、不编译Kernel，也不运行NPU精度测试。
