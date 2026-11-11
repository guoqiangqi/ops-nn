#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Build and run the NPU precision regressions against the selected custom package.

Load the matching CANN and custom operator package environments, then run:
    python3 quant/act_ulq_clamp_min_grad/tests/st/arch35/run_precision.py --device 0
Use --case cross_groups to run one fixture with both supported FP32 mask types.
"""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile


def run(build_dir, args, cann):
    source = Path(__file__).with_name("test_act_ulq_clamp_min_grad_precision.cpp")
    build_dir.mkdir(parents=True, exist_ok=True)
    binary = build_dir / "precision_st"
    command = [os.environ.get("CXX", "c++"), "-std=c++17", "-O2", "-D_GLIBCXX_USE_CXX11_ABI=0", str(source)]
    command += ["-I" + str(cann / path) for path in
                ["include", "include/graph", "include/ge", "include/external", "opp/built-in/op_proto/inc"]]
    command += ["-L" + str(cann / "lib64"), "-lgraph", "-lge_runner", "-lgraph_base", "-lge_compiler",
                "-ltiling_api", "-lplatform", "-lascendcl", "-lascendalog", "-lunified_dlog", "-o", str(binary)]
    subprocess.run(command, check=True)
    env = dict(os.environ)
    # A one-op package may contain weak ES stubs used by GE fusion passes.
    # Resolve them against the matching SDK's full ES implementation.
    preload = [str(cann / "lib64" / name) for name in ["libes_math.so", "libes_nn.so"]
               if (cann / "lib64" / name).is_file()]
    if env.get("LD_PRELOAD"):
        preload.append(env["LD_PRELOAD"])
    env["LD_PRELOAD"] = ":".join(preload)
    env.setdefault("ASCEND_CACHE_PATH", str(build_dir / "cache"))
    Path(env["ASCEND_CACHE_PATH"]).mkdir(parents=True, exist_ok=True)
    subprocess.run([str(binary), str(args.device), args.case], cwd=build_dir, env=env, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--case", default="all")
    parser.add_argument("--build-dir", type=Path)
    args = parser.parse_args()
    home = os.environ.get("ASCEND_HOME_PATH")
    if not home or not (Path(home) / "include/ge/ge_api.h").is_file():
        parser.error("Load the matching CANN set_env.sh first (ASCEND_HOME_PATH is required).")
    if not os.environ.get("ASCEND_CUSTOM_OPP_PATH"):
        parser.error("Load the custom operator package environment first (ASCEND_CUSTOM_OPP_PATH is required).")
    if args.build_dir:
        run(args.build_dir.resolve(), args, Path(home))
    else:
        with tempfile.TemporaryDirectory(prefix="act-ulq-clamp-min-grad-st-") as directory:
            run(Path(directory), args, Path(home))


if __name__ == "__main__":
    main()
