import torch
import torch_npu

so_path = "/home/d00657570/SuperHub/deepseekv4_ops_cannbot/tools/build_output/libcustom_ops.so"
torch.ops.load_library(so_path)
device = torch.device("npu:0")

for i in range(10):
    x = torch.randn(1024, 4096, dtype=torch.bfloat16, device=device)
    y, scale, _ = torch.ops.npu_test.swiglu_group_quant(
        x, dst_type=torch.float8_e4m3fn, quant_mode=1, clamp_value=10.0)
    torch.npu.synchronize()
    print(f"iter {i}: y={y.shape}, scale={scale.shape}")

print("ALL 10 iters passed!")
