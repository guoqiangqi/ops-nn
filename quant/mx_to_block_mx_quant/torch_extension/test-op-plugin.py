import torch
import torch_npu

x_tmp = torch.randn((64, 64), dtype=torch.bfloat16).npu()
x, mxscale = torch_npu.npu_dynamic_mx_quant(
    x_tmp,
    axis=-1,
    round_mode="rint",
    dst_type=torch_npu.float4_e2m1fn_x2,
    block_size=32,
    scale_alg=0,
)
print("npu_dynamic_mx_quant:============")
print(x)

y, scale1, scale2 = torch.ops.cann_ops_nn.mx_to_block_mx_quant(
    x, mxscale, dst_type=torch.float8_e5m2, x_type=torch_npu.float4_e1m2fn_x2
)
print("npu_mx_to_block_mx_quant:============")
print("x:============", x.shape, x.cpu())
print("mxscale:============", mxscale.shape, mxscale.cpu().view(torch.uint8))
print("y:============", y.shape, y.cpu())
print("scale1:============", scale1.shape, scale1.cpu().view(torch.uint8))
print("scale2:============", scale2.shape, scale2.cpu().view(torch.uint8))
