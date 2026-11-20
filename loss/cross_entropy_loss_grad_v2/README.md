# aclnnCrossEntropyLossGradV2

使用 logits、逐行 FP32 LSE 和上游梯度计算未归约硬标签交叉熵梯度。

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

- [ACLNN API](docs/aclnnCrossEntropyLossGradV2.md)
- [Design and tests](../cross_entropy_loss_v2/docs/design.md)
- [C++ forward/backward example](../cross_entropy_loss_v2/examples/test_aclnn_cross_entropy_loss_v2.cpp)

前向 loss 类型随 logits；本显式反向接口的 grad_loss 和 LSE 仍为 FP32。全 1 上游梯度应使用 torch.ones_like(lse)。
