# 刚刚那个脚本是cpu的golden的，不太对，用这个
# nt8类型输入场景：
import torch
import torch_npu
import logging
import os

cpu_x1 = torch.randint(-5, 5, (1, 256, 768), dtype=torch.int8)
cpu_x2 = torch.randint(-5, 5, (31, 768, 16), dtype=torch.int8)
scale = torch.randn(16, dtype=torch.float32)
offset = torch.randn(16, dtype=torch.float32)
bias = torch.randn( (31, 1, 16), dtype=torch.int32)
bias1= torch.randn( (31, 1, 16), dtype=torch.float32)

# Method 1：You can directly call npu_quant_matmul

npu_out = torch_npu.npu_quant_matmul(cpu_x1.npu(), cpu_x2.npu(), scale.npu(), offset=offset.npu(), bias=bias.npu())

npu_out = torch_npu.npu_quant_matmul(cpu_x1.npu(), cpu_x2.npu(), scale.npu(), offset=offset.npu(), bias=bias1.npu())
# # Method 2: You can first call npu_trans_quant_param to convert scale and offset from float32 to int64 when output dtype is not torch.bfloat16 and pertoken_scale is none
# scale_1 = torch_npu.npu_trans_quant_param(scale.npu(), offset.npu())
# npu_out = torch_npu.npu_quant_matmul(cpu_x1.npu(), cpu_x2.npu(), scale_1,  bias=bias.npu())


# import torch
# import torch_npu
# cpu_x1 = torch.randint(-5, 5, (1, 256, 768), dtype=torch.int8)
# cpu_x2 = torch.randint(-5, 5, (31, 768, 16), dtype=torch.int8)
# scale = torch.randn(16, dtype=torch.float32)
# offset = torch.randn(16, dtype=torch.float32)
# x1 = cpu_x1.npu()
# x2 = cpu_x2.npu()
# scale_npu = scale.npu()
# offset_npu = offset.npu()


# # ============================================================
# # Case 1: x1=int8, x2=int8, no bias
# # ============================================================

# print("===== Case 1: x1=int8, x2=int8, no bias =====")

# try:
#     out1 = torch_npu.npu_quant_matmul(
#         x1,
#         x2,
#         scale_npu,
#         offset=offset_npu
#     )

#     torch_npu.npu.synchronize()
#     print("Case 1 success")
#     print("output shape:", out1.shape)
#     print("output dtype:", out1.dtype)

# except Exception as e:
#     print("Case 1 failed")
#     print(e)


# # ============================================================
# # Case 2: x1=int8, x2=int8, bias=float32
# # ============================================================

# print("\n===== Case 2: x1=int8, x2=int8, bias=float32 =====")

# bias_fp32 = torch.randn(
#     (31, 1, 16),
#     dtype=torch.float32
# ).npu()

# try:
#     out2 = torch_npu.npu_quant_matmul(
#         x1,
#         x2,
#         scale_npu,
#         offset=offset_npu,
#         bias=bias_fp32
#     )

#     torch_npu.npu.synchronize()
#     print("Case 2 success")
#     print("bias dtype:", bias_fp32.dtype)
#     print("output shape:", out2.shape)
#     print("output dtype:", out2.dtype)

# except Exception as e:
#     print("Case 2 failed")
#     print("bias dtype:", bias_fp32.dtype)
#     print(e)


# # ============================================================
# # Case 3: x1=int8, x2=int8, bias=int32
# # ============================================================

# print("\n===== Case 3: x1=int8, x2=int8, bias=int32 =====")

# bias_int32 = torch.randint(
#     -5,
#     5,
#     (31, 1, 16),
#     dtype=torch.int32
# ).npu()

# try:
#     out3 = torch_npu.npu_quant_matmul(
#         x1,
#         x2,
#         scale_npu,
#         offset=offset_npu,
#         bias=bias_int32
#     )

#     torch_npu.npu.synchronize()
#     print("Case 3 success")
#     print("bias dtype:", bias_int32.dtype)
#     print("output shape:", out3.shape)
#     print("output dtype:", out3.dtype)

# except Exception as e:
#     print("Case 3 failed")
#     print("bias dtype:", bias_int32.dtype)
#     print(e)