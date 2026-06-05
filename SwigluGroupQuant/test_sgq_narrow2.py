import torch
import torch_npu

so_path = "/home/d00657570/SuperHub/deepseekv4_ops_cannbot/tools/build_output/libcustom_ops.so"
torch.ops.load_library(so_path)
device = torch.device("npu:0")

for rows in [1000, 1008, 1016, 1020, 1022, 1023, 1024]:
    try:
        x = torch.randn(rows, 4096, dtype=torch.bfloat16, device=device)
        y, scale, _ = torch.ops.npu_test.swiglu_group_quant(
            x, dst_type=torch.float8_e4m3fn, quant_mode=1, clamp_value=10.0)
        torch.npu.synchronize()
        print(f"rows={rows}: OK")
    except Exception as e:
        print(f"rows={rows}: FAILED")
        import subprocess
        plog = subprocess.run(['bash', '-c', 'ls -t /root/ascend/log/debug/plog/plog-* | head -1 | xargs grep "fault kernel_name" | tail -1'], capture_output=True, text=True)
        print(plog.stdout.strip())
        break
