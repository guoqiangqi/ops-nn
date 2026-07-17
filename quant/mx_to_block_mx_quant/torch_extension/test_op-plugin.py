import torch
import torch_npu
import cann_ops_nn

# generate inputs 1
# x = torch.randn((64, 32), dtype=torch.float32).to(dtype=torch.uint8)
# x = x.npu()
# mxscale = torch.randn((64, 1, 2), dtype=torch.float32).to(dtype=torch.float8_e8m0fnu)
# mxscale = mxscale.npu()

# generate inputs 2
x_tmp = torch.randn((64, 64), dtype=torch.bfloat16).npu()
# print(x_tmp)
x, mxscale = torch_npu.npu_dynamic_mx_quant(x_tmp, axis=-1, round_mode="rint", dst_type=torch_npu.float4_e2m1fn_x2, block_size=32, scale_alg=0)

print("npu_dynamic_mx_quant:============")
print(x)
print(x.shape)  # shape: (64, 32)

# run api
y, scale1, scale2 = torch.ops.cann_ops_nn.mx_to_block_mx_quant(
    x, mxscale, dst_type=torch.float8_e4m3fn, x_type=torch_npu.float4_e2m1fn_x2)
# y, scale1, scale2 = torch.ops.custom.npu_mx_to_block_mx_quant(x, mxscale, dst_type=36, x_type=torch_npu.float4_e2m1fn_x2)
print("npu_mx_to_block_mx_quant:============")
print("x:============", x.shape, x.cpu())
print("mxscale:============", mxscale.shape)
# print("mxscale:============", mxscale.shape, mxscale.cpu().view(torch.uint8))
print(mxscale.dtype)
print("y:============", y.shape, y.cpu())
print("scale1:============", scale1.shape)
print("scale2:============", scale2.shape)
# print("scale1:============", scale1.shape, scale1.cpu().view(torch.uint8))
# print("scale2:============", scale2.shape, scale2.cpu().view(torch.uint8))