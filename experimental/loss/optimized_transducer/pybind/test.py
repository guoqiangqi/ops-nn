import torch
import torch_npu

torch_npu.npu.set_device(0)
import optimized_transducer_ascend_ops as ops

B, T, U, V = 2, 4, 4, 5
logits = torch.randn(B * T * U, V, dtype=torch.float32, device="npu:0")
targets = torch.randint(1, V, (B, U - 1), dtype=torch.int32, device="npu:0")
logit_lens = torch.full((B,), T, dtype=torch.int32, device="npu:0")
target_lens = torch.full((B,), U - 1, dtype=torch.int32, device="npu:0")

loss, grad = ops.rnnt_loss(logits, targets, logit_lens, target_lens, 0)
print(f"loss: {loss.cpu()}\ngrad: {grad.flatten()[:5].cpu()}")
