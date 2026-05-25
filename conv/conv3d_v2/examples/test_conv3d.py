import torch
import torch_npu
import torch.nn.functional as F

torch.npu.set_device(6)

# torch_npu.npu.set_option({"ACL_OP_DEBUG_LEVEL":4})

torch_npu.npu.conv.allow_hf32=False
# aclnn:
torch.npu.config.allow_internal_format = False
torch.npu.set_compile_mode(jit_compile=False)

# aclop 静态图:
# torch.npu.config.allow_internal_format = True
# torch.npu.set_compile_mode(jit_compile=True)

# aclop 动态图 当前默认方式
# torch.npu.config.allow_internal_format = True
# torch.npu.set_compile_mode(jit_compile=False)

# fp32 precision problem
inputs = torch.randn(7, 15, 8, 8, 9).to(torch.float32)
filters = torch.randn(17, 15, 7, 1, 6).to(torch.float32)

bias = torch.randn(17).to(torch.float32)

output = F.conv3d(inputs.npu(), filters.npu(), bias.npu() if bias is not None else None, stride=(1,8,15), padding=(2,1,4), dilation=(1, 17, 3), groups=1)
golden = F.conv3d(inputs.to(torch.float32), filters.to(torch.float32), bias.to(torch.float32) if bias is not None else None, stride=(1,8,15), padding=(2,1,4), dilation=(1, 17, 3), groups=1)

# import numpy as np
# np.save("output", output.detach().cpu().to(torch.float32).numpy())
# np.save("golden", golden.detach().to(torch.float32).numpy())

# Compare NPU output with CPU golden
output_cpu = output.detach().cpu().to(torch.float32)
golden_cpu = golden.detach().cpu().to(torch.float32)

diff = (output_cpu - golden_cpu).abs()
max_diff = diff.max().item()
mean_diff = diff.mean().item()

print(f"Max absolute difference: {max_diff}")
print(f"Mean absolute difference: {mean_diff}")

if torch.allclose(output_cpu, golden_cpu, rtol=1e-3, atol=1e-3):
    print("PASS: NPU output matches CPU golden (rtol=1e-3, atol=1e-3)")
else:
    print("FAIL: NPU output does not match CPU golden")
    # Show more details
    mismatch_count = (diff > 1e-3).sum().item()
    total_count = output_cpu.numel()
    print(f"Mismatch elements: {mismatch_count}/{total_count} ({mismatch_count/total_count*100:.2f}%)")
