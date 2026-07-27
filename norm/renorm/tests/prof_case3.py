#!/usr/bin/env python3
"""Profile Case3: shape=(15,1,8,20,20,9,19), p=83, dim=-1"""
import torch
import torch_npu

x = torch.randn(15, 1, 8, 20, 20, 9, 19, dtype=torch.float32).npu()
y = torch.renorm(x, 83, -1, 80.0)
torch.npu.synchronize()
