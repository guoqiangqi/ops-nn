import torch
import torch_npu, ctypes

so_path = "/home/d00657570/SuperHub/deepseekv4_ops_cannbot/tools/build_output/libcustom_ops.so"
torch.ops.load_library(so_path)
device = torch.device("npu:0")

# Test with single core: force coreNum=1 in the C++ code
# By making totalRows <= tileRows (=1), only 1 core needed
# Actually tileRows=1 always, so totalRows must be 1 for single core

# Try: what if we pass 3D input?
x = torch.randn(2, 512, 4096, dtype=torch.bfloat16, device=device)
try:
    y, scale, _ = torch.ops.npu_test.swiglu_group_quant(
        x, dst_type=torch.float8_e4m3fn, quant_mode=1, clamp_value=10.0)
    torch.npu.synchronize()
    print(f"3D input [2,512,4096]: y={y.shape}, scale={scale.shape}")
except Exception as e:
    print(f"3D input failed: {e}")

# Now test exact boundary: rows=1007 vs 1008
for rows in [1007, 1008]:
    try:
        x = torch.randn(rows, 4096, dtype=torch.bfloat16, device=device)
        y, scale, _ = torch.ops.npu_test.swiglu_group_quant(
            x, dst_type=torch.float8_e4m3fn, quant_mode=1, clamp_value=10.0)
        torch.npu.synchronize()
        print(f"rows={rows}: OK")
    except Exception as e:
        print(f"rows={rows}: FAILED")
