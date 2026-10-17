#!/usr/bin/env python3
# coding: utf-8
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

"""Cross-check: delivered PyPTO kernel (JIT, same source as the packaged binary)
vs the NPU golden reference, across the P0 case matrix."""

import os
import sys
import torch
import torch_npu  # noqa

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(
    0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "proto"))
)

device_id = int(os.environ.get("TILE_FWK_DEVICE_ID", 0))
torch.npu.set_device(f"npu:{device_id}")

from test_full import lp_norm_reduce_v2, LpNormReduceV2Tiling, mode_of_p, DT_MAP  # noqa: E402  (sys.path set above for the standalone cross-check layout)
from lp_norm_reduce_v2_golden import (  # noqa: E402
    lp_norm_reduce_v2_golden,
    _make_inputs,
    _get_device,
)

device = _get_device()
cases = _make_inputs(device)
print(f"{'case':<26} {'kernel-vs-golden':<16} maxdiff")
all_ok = True
for name, args, kwargs in cases:
    x, axes_t = args
    rank = x.dim()
    axes_list = axes_t.tolist()
    axes_norm = sorted(
        set(a + rank if a < 0 else a for a in (axes_list or list(range(rank))))
    )
    k, m = axes_norm[0], axes_norm[-1]
    outer = 1
    for i in range(k):
        outer *= x.shape[i]
    rt = 1
    for i in range(k, m + 1):
        rt *= x.shape[i]
    inner = 1
    for i in range(m + 1, rank):
        inner *= x.shape[i]
    red = set(axes_norm)
    yshape = [x.shape[i] for i in range(rank) if i not in red]
    y = torch.empty(yshape if yshape else [1], device=x.device, dtype=x.dtype)
    ws = torch.empty(16, device=x.device, dtype=torch.uint8)
    t = LpNormReduceV2Tiling(
        outer=outer, inner=inner, r_total=rt, p_val=float(kwargs["p"])
    )
    key = {"Mode": mode_of_p(kwargs["p"]), "Inner": 0 if inner == 1 else 1}
    bd = max(1, min(40, ((outer + 15) // 16) * ((inner + 127) // 128)))
    lp_norm_reduce_v2[None, bd, key, {"x": DT_MAP[x.dtype], "y": DT_MAP[x.dtype]}](
        x, y, ws, t
    )
    torch.npu.synchronize()
    g = lp_norm_reduce_v2_golden(x, axes_t, **kwargs).reshape(y.shape)
    yf, gf = y.float(), g.float()
    nan_ok = ((yf != yf) == (gf != gf)).all().item()
    inf_ok = ((yf == float("inf")) == (gf == float("inf"))).all().item() and (
        (yf == float("-inf")) == (gf == float("-inf"))
    ).all().item()
    finite = (yf == yf) & (gf == gf) & (yf.abs() != float("inf"))
    tol = 1e-4 if x.dtype == torch.float32 else 3e-2
    close = (~finite) | ((yf - gf).abs() <= tol + tol * gf.abs())
    ok = nan_ok and inf_ok and bool(close.all().item())
    md = float((yf - gf).abs().max().item()) if yf.numel() else 0.0
    print(f"{name:<26} {'PASS' if ok else 'FAIL':<16} {md:.3e}")
    all_ok = all_ok and ok
print("=" * 60)
print("ALL PASS" if all_ok else "SOME FAILED")
sys.exit(0 if all_ok else 1)
