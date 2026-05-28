#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# ----------------------------------------------------------------------------

import sys
import numpy as np
import torch

def silu(x):
    """SiLU activation: x * sigmoid(x)"""
    return x * torch.sigmoid(x)

def silu_grad(x):
    """SiLU gradient: sigmoid(x) * (1 + x * (1 - sigmoid(x)))"""
    sig = torch.sigmoid(x)
    return sig * (1 + x * (1 - sig) * sig)

def gen_golden_data_simple(tokens, dim2H, dtype, has_clamp=0, clamp_value=0.0, has_topk_weight=0):
    """
    Generate golden data for SwiGLU Group Quant Grad kernel test.
    
    Forward pass (for reference):
        x0 = x[:, :H], x1 = x[:, H:]
        if clamp_value != 0: x0 = min(x0, clamp_value), x1 = clip(x1, -clamp_value, clamp_value)
        y = silu(x0) * x1
        if topk_weight: y = y * topk_weight
    
    Backward pass:
        grad_x0 = grad_y * x1 * silu_grad(x0_clamped)
        grad_x1 = grad_y * silu(x0_clamped)
        if clamp: apply mask to grad_x0, grad_x1 (only where x wasn't clamped)
    """
    dimH = dim2H // 2
    
    np.random.seed(42)
    grad_y = np.random.uniform(-1, 1, [tokens, dimH]).astype(dtype)
    x = np.random.uniform(-2, 2, [tokens, dim2H]).astype(dtype)
    
    if has_topk_weight:
        topk_weight = np.random.uniform(0.5, 1.5, [tokens, 1]).astype(np.float32)
    else:
        topk_weight = None
    
    tensor_grad_y = torch.from_numpy(grad_y).to(torch.float32)
    tensor_x = torch.from_numpy(x).to(torch.float32)
    
    x0 = tensor_x[:, :dimH]
    x1 = tensor_x[:, dimH:]
    
    x0_clamped = x0.clone()
    x1_clamped = x1.clone()
    
    if has_clamp and clamp_value > 0:
        x0_clamped = torch.clamp(x0_clamped, max=clamp_value)
        x1_clamped = torch.clamp(x1_clamped, -clamp_value, clamp_value)
    
    silu_x0 = silu(x0_clamped)
    silu_grad_x0 = silu_grad(x0_clamped)
    
    grad_y_scaled = tensor_grad_y
    if has_topk_weight:
        tensor_topk_weight = torch.from_numpy(topk_weight).to(torch.float32)
        grad_y_scaled = tensor_grad_y * tensor_topk_weight
    
    grad_x0 = grad_y_scaled * x1_clamped * silu_grad_x0
    grad_x1 = grad_y_scaled * silu_x0
    
    if has_clamp and clamp_value > 0:
        mask_x0 = (x0 < clamp_value).to(torch.float32)
        mask_x1 = ((x1 > -clamp_value) & (x1 < clamp_value)).to(torch.float32)
        grad_x0 = grad_x0 * mask_x0
        grad_x1 = grad_x1 * mask_x1
    
    grad_x = torch.cat([grad_x0, grad_x1], dim=-1)
    
    grad_x_out = grad_x.to(torch.float32).numpy()
    
    grad_y.tofile("./input_grad_y.bin")
    x.tofile("./input_x.bin")
    if has_topk_weight:
        topk_weight.tofile("./input_topk_weight.bin")
    grad_x_out.tofile("./output_grad_x_golden.bin")
    
    print(f"Generated: tokens={tokens}, dim2H={dim2H}, dimH={dimH}, dtype={dtype}")
    print(f"  grad_y shape: {grad_y.shape}, x shape: {x.shape}, grad_x shape: {grad_x_out.shape}")
    if has_topk_weight:
        print(f"  topk_weight shape: {topk_weight.shape}")

if __name__ == "__main__":
    if len(sys.argv) < 4:
        print("Usage: python gen_data.py <tokens> <dim2H> <dtype> [has_clamp] [clamp_value] [has_topk_weight]")
        sys.exit(1)
    
    tokens = int(sys.argv[1])
    dim2H = int(sys.argv[2])
    dtype = sys.argv[3]
    has_clamp = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    clamp_value = float(sys.argv[5]) if len(sys.argv) > 5 else 0.0
    has_topk_weight = int(sys.argv[6]) if len(sys.argv) > 6 else 0
    
    gen_golden_data_simple(tokens, dim2H, dtype, has_clamp, clamp_value, has_topk_weight)