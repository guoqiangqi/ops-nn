# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Explicit-file-only performance TTK spec with fused Torch/Inductor.

The production ``golden.py`` remains the precision oracle. This plugin reuses
its input hook and FP64 golden while compiling the identical Torch expression
for A100 device-time comparisons. Do not use its timing without --xpu-perf.
"""

from functools import lru_cache
import importlib
import os

from golden import LpNormReduceTestSpec, P_INF, P_NEG_INF, _parameters

__spec__ = {
    "lp_norm_reduce": "LpNormReducePerfSpec",
    "LpNormReduce": "LpNormReducePerfSpec",
}

# The remote A100 process may JIT-build Inductor kernels. Keep every nested
# compiler/backend within the workspace's global eight-job limit.
for _build_control in (
    "TORCHINDUCTOR_COMPILE_THREADS",
    "MAX_JOBS",
    "JOBS",
    "CMAKE_BUILD_PARALLEL_LEVEL",
):
    os.environ[_build_control] = "8"
os.environ["MAKEFLAGS"] = "-j8"


def _torch_expression(x, p, dims, keepdim, torch=None):
    if torch is None:
        torch = importlib.import_module("torch")
    calc = x.to(torch.float32) if x.dtype in (torch.float16, torch.bfloat16) else x
    a = torch.abs(calc)
    if p == P_INF:
        y = torch.amax(a, dim=dims, keepdim=keepdim)
    elif p == P_NEG_INF:
        y = torch.amin(a, dim=dims, keepdim=keepdim)
    elif p == 0:
        y = (a != 0).to(calc.dtype).sum(dim=dims, keepdim=keepdim)
    elif p == 1:
        y = torch.sum(a, dim=dims, keepdim=keepdim)
    else:
        y = torch.sum(torch.pow(a, p), dim=dims, keepdim=keepdim)
    return y.to(x.dtype)


@lru_cache(maxsize=8)
def _compiled_expression(p, dims, keepdim, shape, dtype):
    # The XPU server runs each case in a fresh child process. Cache only the
    # repeated warmup/profiler calls within that request, not across cases.
    torch = importlib.import_module("torch")

    def expression(x):
        # Pass the already-imported module so fullgraph tracing never sees a
        # dynamic import inside the compiled function.
        return _torch_expression(x, p, dims, keepdim, torch)

    return torch.compile(expression, backend="inductor", fullgraph=True)


class TorchLpNormReduceCompiled:
    """Same math as golden's Torch comparator; require a compiled baseline."""

    def __init__(self, *, p=2, axes=None, keepdim=False, epsilon=1e-12, **kwargs):
        self.p = p
        self.axes = axes
        self.keepdim = keepdim

    def __call__(self, x, **kwargs):
        p, dims = _parameters(x.shape, self.p, self.axes)
        key = (p, dims, self.keepdim, tuple(x.shape), str(x.dtype))
        # Compile failure must propagate: a silent eager fallback would make
        # GPU/NPU device-time comparison incomparable.
        return [_compiled_expression(*key)(x)]


class LpNormReducePerfSpec(LpNormReduceTestSpec):
    third_party = {"torch": TorchLpNormReduceCompiled}
