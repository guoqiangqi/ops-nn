# aclnnCrossEntropyLossV2

计算未归约硬标签交叉熵，loss 类型与 logits 相同，逐行 LSE 为 FP32，不输出完整 log_prob。

## 构建与调用

```bash
source /usr/local/Ascend/cann/set_env.sh
bash build.sh --pkg --soc=ascend950 \
  --ops=cross_entropy_loss_v2,cross_entropy_loss_grad_v2 --vendor_name=ce_lse_v2 -j4
```

将生成 vendor 包解压／安装到独立前缀，再通过仓库现有 `torch_extension` 构建两个算子的 Python 包。不需要修改 torch_npu 源码。完整隔离验证命令见设计文档。

```python
from cann_ops_nn.ops.loss.cross_entropy_loss_v2 import cross_entropy_loss_v2
from cann_ops_nn.ops.loss.cross_entropy_loss_grad_v2 import cross_entropy_loss_grad_v2

loss, lse = cross_entropy_loss_v2(logits, target)
dlogits = cross_entropy_loss_grad_v2(logits, target, grad_loss, lse)
```

这里提供显式前后向，不自动保存／重算 logits，也不注册 `loss.backward()`。调用者在反向提供原 logits 或相同数值的重算结果及 LSE。`*_out` 版本支持预分配输出。

- [ACLNN API](docs/aclnnCrossEntropyLossV2.md)
- [Design and tests](docs/design.md)
- [C++ example](examples/test_aclnn_cross_entropy_loss_v2.cpp)

显式反向的 `grad_loss` 仍要求 FP32 `[N]`；全 1 上游梯度可用 `torch.ones_like(lse)` 创建，其类型不随 loss 输出改变。
