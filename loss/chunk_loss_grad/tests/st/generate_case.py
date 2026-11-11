# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Generate CPU autograd golden and raw inputs for the C++ ACLNN ST/simulator runner."""

import argparse
from pathlib import Path
import torch
from reference import forward_cache, autograd_weight_gradient

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument(
    "--shape", nargs=3, type=int, default=(65, 17, 129), metavar=("N", "H", "V")
)
parser.add_argument("--dtype", choices=("fp16", "bf16"), default="fp16")
parser.add_argument("--alpha", type=float, default=13.0)
parser.add_argument("--grad-output", type=float, default=-2.0)
args = parser.parse_args()
n, h, v = args.shape
if min(args.shape) <= 0 or args.alpha <= 0:
    parser.error("shape and alpha must be positive")
torch.manual_seed(31)
torch.set_num_threads(1)
dtype = torch.float16 if args.dtype == "fp16" else torch.bfloat16
hidden = (torch.randn(n, h) * 0.1).to(dtype)
weight = (torch.randn(v, h) * 0.1).to(dtype)
labels = torch.randint(v, (n,))
labels[0], labels[-1] = 0, v - 1
maximum, denominator = forward_cache(hidden, weight)
golden = autograd_weight_gradient(
    hidden, weight, labels, torch.tensor(args.alpha), torch.tensor(args.grad_output)
)
args.output.mkdir(parents=True, exist_ok=True)
for name, tensor in (
    ("hidden", hidden),
    ("weight", weight),
    ("labels", labels),
    ("maximum", maximum),
    ("denominator", denominator),
    ("golden", golden),
):
    if tensor.dtype in (torch.float16, torch.bfloat16):
        tensor = tensor.view(torch.int16)
    tensor.contiguous().numpy().tofile(args.output / (name + ".bin"))
(args.output / "case.txt").write_text(
    f"{n} {h} {v} {args.dtype} {args.alpha} {args.grad_output}\n"
)
print(f"Generated {args.dtype} {args.shape} in {args.output}")
