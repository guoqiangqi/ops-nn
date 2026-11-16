#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Run the V5 manifest through torch_npu with real optional index entries.

TTK's current CSV TensorList parser cannot represent nested None entries, and
customize_inputs only mutates data. This runner preserves the original axes.
Load the intended custom vendor environment before running this script.
"""

import argparse
import json
from pathlib import Path

import torch
import torch_npu  # noqa: F401

from golden import _campaign_inputs, deterministic_e2e_golden

DEFAULT_REPEAT_COUNT = 3


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--repeat", type=int, default=DEFAULT_REPEAT_COUNT)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--manifest", type=Path, default=Path(__file__).with_name("v5_manifest.json")
    )
    args = parser.parse_args()
    if args.repeat < 2:
        parser.error("--repeat must be at least two to check determinism")
    torch.npu.set_device(args.device)
    torch.npu.set_compile_mode(jit_compile=False)
    torch.use_deterministic_algorithms(True)
    cases = json.loads(args.manifest.read_text())
    results = []
    for case in cases:
        name = case["name"]
        try:
            _, x, active, values = _campaign_inputs(name, framework=True)
            source = iter(active)
            indices = [
                next(source) if axis in case["axes"] else None
                for axis in range(max(case["axes"]) + 1)
            ]
            expected = deterministic_e2e_golden(x, indices, values, case["accumulate"])[
                0
            ]
            npu_indices = [
                index.npu() if index is not None else None for index in indices
            ]
            npu_values = values.npu()
            previous = None
            for _ in range(args.repeat):
                work = x.npu()
                torch.ops.aten._index_put_impl_.default(
                    work, npu_indices, npu_values, case["accumulate"], False
                )
                actual = work.cpu()
                # Fixtures are binary fractions, so these cases also admit an exact oracle.
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                bits = actual.contiguous().view(torch.uint8)
                if previous is not None and not torch.equal(bits, previous):
                    raise AssertionError("repeat outputs differ bitwise")
                previous = bits.clone()
            result = {
                "name": name,
                "expected_mode": case["phase3_mode"],
                "status": "PASS",
                "repetitions": args.repeat,
            }
        except Exception as error:
            result = {"name": name, "status": "FAIL", "error": str(error)}
        results.append(result)
        print(json.dumps(result), flush=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n")
    failed = sum(item["status"] != "PASS" for item in results)
    print(f"PASS {len(results) - failed}/{len(results)}", flush=True)
    raise SystemExit(bool(failed))


if __name__ == "__main__":
    main()
