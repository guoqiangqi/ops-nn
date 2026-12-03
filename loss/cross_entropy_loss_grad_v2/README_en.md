# aclnnCrossEntropyLossGradV2

Explicit unreduced hard-label CE gradient from logits and FP32 row LSE.

## Build and use

```bash
source /usr/local/Ascend/cann/set_env.sh
bash build.sh --pkg --soc=ascend950 \
  --ops=cross_entropy_loss_v2,cross_entropy_loss_grad_v2 --vendor_name=ce_lse_v2 -j4
```

Install the generated vendor package in an isolated prefix, and build the existing `torch_extension` package with both operators selected. No torch_npu source patch is needed. See the forward design document for exact validation commands.

```python
from cann_ops_nn.ops.loss.cross_entropy_loss_v2 import cross_entropy_loss_v2
from cann_ops_nn.ops.loss.cross_entropy_loss_grad_v2 import cross_entropy_loss_grad_v2

loss, lse = cross_entropy_loss_v2(logits, target)
dlogits = cross_entropy_loss_grad_v2(logits, target, grad_loss, lse)
```

This API provides explicit forward/backward calls. It does not retain or recompute logits, and does not register automatic `loss.backward()`. The caller must supply the same logits (or recomputed values) and LSE in backward. Out variants accept preallocated outputs.

- [ACLNN API](docs/aclnnCrossEntropyLossGradV2_en.md)
- [Design and tests](../cross_entropy_loss_v2/docs/design.md)
- [C++ forward/backward example](../cross_entropy_loss_v2/examples/test_aclnn_cross_entropy_loss_v2.cpp)

Forward loss follows the logits dtype; this explicit backward interface still takes FP32 grad_loss and LSE. Use torch.ones_like(lse) for unit upstream gradients.
