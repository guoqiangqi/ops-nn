# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""TTK adapters: execute the same GE graph with the fusion option off/on.

The baseline is an actual NPU small-operator graph, not the mathematical CPU
golden in tests/assets/golden.py. Each call persists its inputs, graph dumps,
output and runner log under RMSNORM_TEST_ARTIFACTS.
"""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import uuid

import numpy as np
import torch

from ge_runner_device import input_device


def _require_fusion(directory):
    try:
        statistics = json.loads((directory / "fusion_result.json").read_text())
        applied = any(
            int(
                graph.get("graph_fusion", {})
                .get("RmsNormFusionPass", {})
                .get("effect_times", 0)
            )
            > 0
            for graph in statistics.values()
        )
    except (OSError, ValueError, TypeError, AttributeError) as error:
        raise RuntimeError(
            "Cannot verify RMSNorm fusion statistics: " + str(directory)
        ) from error
    if not applied:
        raise RuntimeError("RMSNorm fusion did not run: " + str(directory))


def _execute(x, gamma, enabled, casts, square, mean, root, restore):
    if x.dim() != 2:
        raise ValueError(
            "RMSNorm GE runner requires a 2-D x tensor; got shape "
            + str(tuple(x.shape))
        )
    rows, columns = x.shape
    device = input_device(x, gamma)
    runner = Path(os.environ["RMSNORM_TEST_RUNNER"]).resolve(strict=True)
    directory = Path(os.environ["RMSNORM_TEST_ARTIFACTS"]).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    directory = directory / (("fused_" if enabled else "baseline_") + uuid.uuid4().hex)
    directory.mkdir()
    fingerprints = []
    for name, tensor in (("x", x), ("gamma", gamma)):
        raw = tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
        (directory / (name + ".bin")).write_bytes(raw)
        fingerprints.append(hashlib.sha256(raw).hexdigest())
    dtype = {torch.float32: 0, torch.float16: 1, torch.bfloat16: 27}[x.dtype]
    arguments = [
        enabled,
        dtype,
        rows,
        columns,
        casts,
        square,
        mean,
        root,
        restore,
        "x.bin",
        "gamma.bin",
        "output.bin",
        1,
    ]
    command = [str(runner), *map(str, arguments)]
    env = dict(
        os.environ,
        DUMP_GE_GRAPH="1",
        DUMP_GRAPH_LEVEL="1",
        TE_PARALLEL_COMPILER="8",
        MAX_COMPILE_CORE_NUMBER="8",
        RMSNORM_TEST_DEVICE=device,
    )
    with (directory / "run.log").open("w") as log:
        subprocess.run(
            command,
            cwd=directory,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            timeout=240,
            check=True,
        )
    (directory / "execution.json").write_text(
        json.dumps(
            {
                "command": command,
                "input_sha256": fingerprints,
                "runner_sha256": hashlib.sha256(runner.read_bytes()).hexdigest(),
                "soc": env["RMSNORM_TEST_SOC"],
                "device": device,
            },
            indent=2,
        )
    )
    # Use GE's applied count, independently of the production debug log level.
    if enabled:
        _require_fusion(directory)
    dtype_np = np.float32 if x.dtype == torch.float32 else np.uint16
    data = np.fromfile(directory / "output.bin", dtype=dtype_np)
    output = torch.from_numpy(data).view(x.dtype).reshape(x.shape)
    return output.to(x.device)


def fused(
    x: torch.Tensor,
    gamma: torch.Tensor,
    *,
    casts: int = 0,
    square: int = 0,
    mean: int = 0,
    root: int = 0,
    restore: int = 0,
):
    return _execute(x, gamma, 1, casts, square, mean, root, restore)


def baseline(
    x: torch.Tensor,
    gamma: torch.Tensor,
    *,
    casts: int = 0,
    square: int = 0,
    mean: int = 0,
    root: int = 0,
    restore: int = 0,
):
    return _execute(x, gamma, 0, casts, square, mean, root, restore)
