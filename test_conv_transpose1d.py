import torch
import torch.nn as nn
import torch_npu
import os
import numpy as np

device="npu"


'''
3、input_data  requires_grad=True。
910B走aclnn直调，报错Input tensor's shape[[3, 4, 16]] should be same with output's shape[[3, 4, 15]].
910B走图，卷积反向涉及Conv2DTranspose，不涉及DW和DX。有正向Conv2D
[Attention] input_data.grad.shape= torch.Size([3, 4, 15])
[Attention] lazy_conv_transpose.weight.grad.shape= torch.Size([4, 4, 3])

David上只能走aclnn直调，会走DW算子报错out_backprop's W = 15 is not equal with inferred W = 1

'''
npu_mode = "torch_api"        # David上走aclnn直调 910B上走aclnn直调
#npu_mode = "torch_api_aclop"  # David上走aclnn直调 910B上走的图

if (device == 'npu'):
    # allow_internal_format 默认为True， 会走TBE，AscendC需要设置为False
    torch.npu.config.allow_internal_format = False
    #torchnpu_pre_setting_per_cube_math_type(cube_math_type)
    if (npu_mode == "torch_api_aclop"):
        print("[Attention]jit_compile = True")
        torch.npu.set_compile_mode(jit_compile=True)  # 路径3 aclop
    else:
        print("[Attention]jit_compile = False")
        torch.npu.set_compile_mode(jit_compile=False)

# 1. 定义LazyConvTranspose1d层，命名为lazy_conv_transpose
lazy_conv_transpose = nn.ConvTranspose1d(
    in_channels=4,
    out_channels=8,      # 输出通道数
    kernel_size=3,       # 卷积核大小
    output_padding=1,    # 输出填充
    dilation=2,          # 膨胀系数
    groups=2             # 分组卷积数（4和8都能被2整除，满足分组要求）
).npu()

# 2. 创建输入数据input_data，形状为[3,4,15]
# [batch_size, in_channels, length] = [3,4,15]
input_data = torch.randn((3, 4, 15), device=device, requires_grad=True)
print(f"输入数据形状 input_data.shape: {input_data.shape}")
print("input_data device=", input_data.device)

# 3. 将input_data传入lazy_conv_transpose，得到output_data
output_data = lazy_conv_transpose(input_data)
print(f"输出数据形状 output_data.shape: {output_data.shape}")
print("output_data device=", output_data.device)
loss = output_data.sum()
print(f"输出数据形状 loss.shape: {loss.shape}")
print("loss device=", loss.device)
aa = loss.backward()
#aa = output_data.backward()
print("aa=", aa)

print("[Attention] input_data.grad.shape=", input_data.grad.shape)
print("[Attention] lazy_conv_transpose.weight.grad.shape=",lazy_conv_transpose.weight.grad.shape)
#print("[Attention] input_data.grad=", input_data.grad)
#print("[Attention] lazy_conv_transpose.weight.grad=", lazy_conv_transpose.weight.grad)

# 可选：打印层的详细信息，验证参数
print("\nLazyConvTranspose1d层的参数信息：")
print(f"层的名称与类型: {lazy_conv_transpose}")
print(f"卷积核权重形状: {lazy_conv_transpose.weight.shape}")  # 权重形状[4,4,3]
print("weight device=", lazy_conv_transpose.weight.device)