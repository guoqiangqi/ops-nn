#!/usr/bin/env python3
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Run the adapter suite, with optional compatibility for the local TorchAir build."""

import argparse
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Other arguments are passed to pytest; ANTI_MX_QUANT_TEST_PACKAGE selects the installed wheel.",
    )
    parser.add_argument(
        "--torchair-hint-compat",
        action="store_true",
        help="Expose optimization_hint under its old hint_int name for bundled TorchAir.",
    )
    parser.add_argument(
        "--require-graph",
        action="store_true",
        help="Fail if TorchAir dependencies are unavailable instead of skipping graph tests.",
    )
    args, pytest_args = parser.parse_known_args()
    if args.torchair_hint_compat:
        import torch.fx.experimental.symbolic_shapes as symbolic_shapes

        if not hasattr(symbolic_shapes, "hint_int"):
            # Same fallback as the supplied TorchAir source's continguous.py,
            # infer_symbol_shape.py and utils.py; confined to this test process.
            optimization_hint = getattr(symbolic_shapes, "optimization_hint", None)
            if optimization_hint is None:
                parser.error("this PyTorch build exposes neither hint_int nor optimization_hint")
            symbolic_shapes.hint_int = optimization_hint
            print("TorchAir compatibility: hint_int = optimization_hint (test process only)", flush=True)
    if args.require_graph:
        os.environ["ANTI_MX_QUANT_REQUIRE_GRAPH"] = "1"

    import pytest

    os.chdir(Path(__file__).resolve().parent)
    return pytest.main(["test_anti_mx_quant_torch_extension.py", *pytest_args])


if __name__ == "__main__":
    raise SystemExit(main())
