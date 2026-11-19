# Copyright (c) 2026 CANN Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Generate portable little-endian raw CPU golden files and SHA256 metadata."""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    spec = importlib.util.spec_from_file_location(
        "ce_golden", Path(__file__).with_name("golden.py")
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    gen = torch.Generator().manual_seed(42)
    cases = []
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        for rows, cols in ((3, 7), (3, 1024), (3, 32769), (3, 155648)):
            name = f"{str(dtype).split('.')[-1]}_{rows}_{cols}"
            directory = args.output / name
            directory.mkdir(exist_ok=True)
            x = torch.randn(rows, cols, generator=gen).to(dtype)
            target = torch.randint(cols, (rows,), generator=gen)
            grad = torch.randn(rows, generator=gen)
            loss, lse, dx = mod.reference(x, target, grad)
            tensors = {
                "input": x,
                "target": target,
                "grad_loss": grad,
                "loss": loss,
                "lse": lse,
                "x_grad": dx,
            }
            files = {}
            for key, value in tensors.items():
                data = value.contiguous().view(torch.uint8).numpy().tobytes()
                path = directory / f"{key}.bin"
                path.write_bytes(data)
                files[key] = {
                    "file": f"{name}/{key}.bin",
                    "shape": list(value.shape),
                    "dtype": str(value.dtype),
                    "bytes": len(data),
                    "sha256": hashlib.sha256(data).hexdigest(),
                }
            cases.append({"name": name, "ignore_index": -100, "files": files})
    manifest = {
        "seed": 42,
        "endianness": "little",
        "oracle": "CPU float64; loss cast to input dtype then FP32",
        "cases": cases,
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"cases": len(cases), "output": str(args.output)}))


if __name__ == "__main__":
    main()
