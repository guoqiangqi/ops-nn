import torch
import torchaudio
import torch_npu
torch_npu.npu.set_device(0)
import optimized_transducer_ascend_ops as ops

# 测试参数
B, T, U, V = 100, 100, 1000, 1024  # U = max_target_len + 1
torch.manual_seed(42)

# 1. 构造 torchaudio 格式输入: (B, T, U, V)
logits_4d = torch.randn(B, T, U, V, dtype=torch.float32)
targets = torch.randint(1, V, (B, U - 1), dtype=torch.int32)  # (B, max_target_len)
logit_lens = torch.full((B,), T, dtype=torch.int32)
target_lens = torch.full((B,), U - 1, dtype=torch.int32)

# 2. CPU 参考: torchaudio.functional.rnnt_loss
loss_cpu = torchaudio.functional.rnnt_loss(
    logits_4d,
    targets.int(),
    logit_lens.int(),
    target_lens.int(),
    blank=0,
    reduction='none',
    fused_log_softmax=True
)

# 3. reshape 为我们的压缩格式: [Σ(T*U), V]
# 每个 batch 的 logits 展平后拼接
logits_packed = logits_4d.view(B * T * U, V)

# 4. NPU 算子
loss_npu, grad_npu = ops.rnnt_loss(
    logits_packed.to("npu:0"),
    targets.to("npu:0"),
    logit_lens.to("npu:0"),
    target_lens.to("npu:0"),
    0
)
loss_npu = loss_npu.cpu()

# 5. 对比
print("=" * 50)
print("RNN-T Loss 验证 (对比 torchaudio CPU 实现)")
print("=" * 50)
print(f"输入: B={B}, T={T}, U={U}, V={V}")
print(f"  torchaudio 格式: ({B}, {T}, {U}, {V})")
print(f"  我们的格式: ({B * T * U}, {V})")
print("-" * 50)
print("Loss 对比:")
print(f"  CPU (torchaudio): {loss_cpu.numpy()}")
print(f"  NPU (our op):     {loss_npu.numpy()}")
print(f"  绝对误差: {(loss_npu - loss_cpu).abs().numpy()}")
print(f"  最大误差: {(loss_npu - loss_cpu).abs().max().item():.6e}")
print("=" * 50)
