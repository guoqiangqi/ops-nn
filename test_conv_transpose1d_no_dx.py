import torch
import torch.nn as nn
import torch_npu
import os
import numpy as np

device="npu"

'''
1、input_data  不设置requires_grad时。
CPU和GPU上aa = loss.backward()的输出是None
910B走aclnn直调（会有ERROR打屏显示） 或者 走图（需要开启日志(不管日志级别）跑才会打印ERROR日志信息），aa = loss.backward()的输出都是None。
David上只能走aclnn直调，会有ERROR打屏显示，aa = loss.backward() 之前就进程退出 不会有None。

2、input_data  不设置requires_grad时。
910B走直调，output_mask=[0, 1, 1]  biasSizes!=[0]
910B走图，卷积反向涉及（Conv2DTranspose，Conv2DBackpropFilter），DW算子在check pads报错有ERROR。
David上走直调，output_mask=[1, 1, 0]  biasSizes=[0]
GPU和CPU不知道  Emmm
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
lazy_conv_transpose = nn.LazyConvTranspose1d(
    out_channels=8,      # 输出通道数
    kernel_size=3,       # 卷积核大小
    output_padding=1,    # 输出填充
    dilation=2,          # 膨胀系数
    groups=2             # 分组卷积数（4和8都能被2整除，满足分组要求）
).npu()

# 2. 创建输入数据input_data，形状为[3,4,15]
# [batch_size, in_channels, length] = [3,4,15]
input_data = torch.randn((3, 4, 15), device=device)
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
print("aa=", aa)


# 可选：打印层的详细信息，验证参数
print("\nLazyConvTranspose1d层的参数信息：")
print(f"层的名称与类型: {lazy_conv_transpose}")
print(f"卷积核权重形状: {lazy_conv_transpose.weight.shape}")  # 权重形状[4,4,3]
print("weight device=", lazy_conv_transpose.weight.device)