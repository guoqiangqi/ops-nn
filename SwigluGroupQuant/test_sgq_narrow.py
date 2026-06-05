"""
Standalone SwigluGroupQuant test - narrow down the crash rows.
"""
import torch
import torch_npu

so_path = "/home/d00657570/SuperHub/deepseekv4_ops_cannbot/tools/build_output/libcustom_ops.so"
torch.ops.load_library(so_path)
device = torch.device("npu:0")

# Binary search for the crash threshold
for rows in [512, 600, 700, 800, 900, 1000, 1024]:
    try:
        x = torch.randn(rows, 4096, dtype=torch.bfloat16, device=device)
        y, scale, _ = torch.ops.npu_test.swiglu_group_quant(
            x, dst_type=torch.float8_e4m3fn, quant_mode=1, clamp_value=10.0)
        torch.npu.synchronize()
        print(f"rows={rows}: OK, y={y.shape}, scale={scale.shape}")
    except Exception as e:
        print(f"rows={rows}: FAILED - {e}")
        break
