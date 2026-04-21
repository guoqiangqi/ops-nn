#!/usr/bin/env python3
# coding: utf-8
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import sys
from pathlib import Path

import torch
import torch.nn.functional as F


CASE_LIST = {
    "test_big_kernel_original_template": {
        "input_shape": (1, 1, 512, 512),
        "output_size": (1, 1),
    },
    "test_big_kernel_multi_copy_kernel_tail": {
        "input_shape": (1, 33, 64, 64),
        "output_size": (4, 4),
    },
    "test_big_kernel_multi_copy_w_tail": {
        "input_shape": (1, 1, 64, 2048),
        "output_size": (2, 65),
    },
    "test_big_kernel_multi_copy_core_tail": {
        "input_shape": (1, 65, 64, 64),
        "output_size": (4, 4),
    },
}

OUTPUT_DIR = Path(__file__).resolve().parent
PREVIEW_COUNT = 20


def build_input(input_shape):
    numel = 1
    for dim in input_shape:
        numel *= dim
    data = torch.arange(numel, dtype=torch.float32)
    data = ((data * 7) % 29 - 14) * 0.0625
    return data.reshape(input_shape).to(torch.float16)


def gen_golden_data(case_name):
    config = CASE_LIST[case_name]
    print(f"[gen_data] case={case_name}")
    print(f"[gen_data] output_dir={OUTPUT_DIR}")
    print(f"[gen_data] input_shape={config['input_shape']}, output_size={config['output_size']}")
    x = build_input(config["input_shape"])
    y = F.adaptive_avg_pool2d(x.to(torch.float32), config["output_size"]).to(torch.float16)
    input_path = OUTPUT_DIR / "input.bin"
    golden_path = OUTPUT_DIR / "y_golden.bin"
    x.cpu().numpy().tofile(input_path)
    y.cpu().numpy().tofile(golden_path)
    input_preview = x.flatten()[:PREVIEW_COUNT].to(torch.float32).tolist()
    golden_preview = y.flatten()[:PREVIEW_COUNT].to(torch.float32).tolist()
    print(f"[gen_data] input_path={input_path}")
    print(f"[gen_data] golden_path={golden_path}")
    print(f"[gen_data] input_numel={x.numel()}, output_numel={y.numel()}")
    print(f"[gen_data] first_{len(input_preview)}_input={input_preview}")
    print(f"[gen_data] first_{len(golden_preview)}_golden={golden_preview}")
    print("[gen_data] done")


if __name__ == "__main__":
    torch.set_num_threads(1)
    gen_golden_data(sys.argv[1])
