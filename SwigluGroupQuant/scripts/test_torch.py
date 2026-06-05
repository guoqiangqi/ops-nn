# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# ============================================================================
# PyTorch 通路测试 - SwigluGroupQuant (Step A: placeholder)
# ============================================================================

import torch
import torch_npu
import sys
import os

def main():
    lib_path = os.path.join(os.path.dirname(__file__), "..", "build", "libswiglu_group_quant_ops.so")
    if os.path.exists(lib_path):
        torch.ops.load_library(lib_path)
        print(f"Loaded: {lib_path}")
        print(f"Available ops: {torch.ops.npu.swiglu_group_quant}")
        print("Step A: PyTorch binding test - PASS (library loaded)")
    else:
        print(f"Library not found: {lib_path}")
        sys.exit(1)

if __name__ == "__main__":
    main()
