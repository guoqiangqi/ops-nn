import torch
import torchaudio
import torch_npu
import time
torch_npu.npu.set_device(0)
import optimized_transducer_ascend_ops as ops

# 测试参数
B, T, U, V = 10, 10, 100, 1024  # U = max_target_len + 1
torch.manual_seed(42)

# 1. 构造 torchaudio 格式输入: (B, T, U, V)
logits_4d = torch.randn(B, T, U, V, dtype=torch.float32, requires_grad=True)
targets = torch.randint(1, V, (B, U - 1), dtype=torch.int32)  # (B, max_target_len)
logit_lens = torch.full((B,), T, dtype=torch.int32)
target_lens = torch.full((B,), U - 1, dtype=torch.int32)

# 2. CPU 参考: torchaudio.functional.rnnt_loss (forward + backward)
cpu_start = time.perf_counter()
loss_cpu = torchaudio.functional.rnnt_loss(
    logits_4d,
    targets.int(),
    logit_lens.int(),
    target_lens.int(),
    blank=0,
    reduction='none',
    fused_log_softmax=True
)
loss_cpu.sum().backward()
cpu_time = time.perf_counter() - cpu_start
grad_cpu = logits_4d.grad.clone()  # (B, T, U, V)

# 3. reshape 为我们的压缩格式: [Σ(T*U), V]
# 每个 batch 的 logits 展平后拼接
logits_packed = logits_4d.view(B * T * U, V)

# 4. NPU 算子
# 预热
logits_npu = logits_packed.to("npu:0")
targets_npu = targets.to("npu:0")
logit_lens_npu = logit_lens.to("npu:0")
target_lens_npu = target_lens.to("npu:0")
torch_npu.npu.synchronize()

# 正式计时
npu_start = time.perf_counter()
loss_npu, grad_npu = ops.rnnt_loss(
    logits_npu,
    targets_npu,
    logit_lens_npu,
    target_lens_npu,
    0
)
torch_npu.npu.synchronize()
npu_time = time.perf_counter() - npu_start

loss_npu = loss_npu.cpu()
grad_npu = grad_npu.cpu().view(B, T, U, V)  # reshape 回 (B, T, U, V) 以便对比

# 5. 对比
print("=" * 50)
print("RNN-T Loss 验证 (对比 torchaudio CPU 实现)")
print("=" * 50)
print(f"输入: B={B}, T={T}, U={U}, V={V}")
print(f"  torchaudio 格式: ({B}, {T}, {U}, {V})")
print(f"  我们的格式: ({B * T * U}, {V})")
print("-" * 50)
print("Loss 对比:")
loss_cpu_val = loss_cpu.detach()
print(f"  CPU (torchaudio): {loss_cpu_val.numpy()}")
print(f"  NPU (our op):     {loss_npu.numpy()}")
print(f"  绝对误差: {(loss_npu - loss_cpu_val).abs().numpy()}")
print(f"  最大误差: {(loss_npu - loss_cpu_val).abs().max().item():.6e}")
print("-" * 50)
print("梯度对比:")
print(f"  CPU grad shape: {grad_cpu.shape}")
print(f"  NPU grad shape: {grad_npu.shape}")
grad_diff = (grad_npu - grad_cpu).abs()
print(f"  最大绝对误差: {grad_diff.max().item():.6e}")
print(f"  平均绝对误差: {grad_diff.mean().item():.6e}")
print(f"  相对误差 (max): {(grad_diff / (grad_cpu.abs() + 1e-8)).max().item():.6e}")
print("-" * 50)
print("耗时统计 (forward + backward):")
print(f"  CPU (torchaudio): {cpu_time * 1000:.2f} ms")
print(f"  NPU (our op):     {npu_time * 1000:.2f} ms")
print(f"  加速比: {cpu_time / npu_time:.2f}x")
print("=" * 50)
