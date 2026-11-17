# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""ATK precision executor and separate ACLNN interface-status observations.

Interface suite compares *return codes*, never operator output accuracy. A match
in that suite is not evidence that a requested generalization is supported.
"""
import ctypes as C
import json
import os
import sys
from pathlib import Path

import torch
import torch_npu  # noqa: F401
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from golden import aclnn_union_sparse_gen


def make_inputs(s):
    y, k, h = max(1, s["block_y"]), s["top_k"], s["heads"]
    q, kv = s["q_storage"], s["kv_storage"]
    cq, ck, uq, uk = s["presence"]
    if s.get("contract_status", 0) == 0 and not cq and not uq:
        total, maximum = sum(q), s["max_q_seqlen"]
        batch = (total // maximum + int(total % maximum != 0)) if maximum else (len(q) if ck or uk else 0)
        q = [min(maximum, total - b*maximum) for b in range(batch)]
        if not ck and not uk:
            kv = [s["max_kv_seqlen"]] * batch
    eq = s["q_used"] if s["presence"][2] else q
    ek = s["kv_used"] if s["presence"][3] else kv
    if s.get("contract_status", 0) == 0:
        if not cq and not uq:
            eq = [min(s["max_q_seqlen"], sum(q) - b*s["max_q_seqlen"]) for b in range(len(q))]
        if not ck and not uk:
            ek = [s["max_kv_seqlen"]] * len(q)
    qo, ko = [0], [0]
    for a, b in zip(q, kv):
        qo.append(qo[-1]+a)
        ko.append(ko[-1]+b)
    idx = torch.full((h, sum(q), k), 123456, dtype=torch.int32)
    cnt = torch.zeros((h, sum(q)), dtype=torch.int32)
    rng = torch.Generator().manual_seed(s["seed"])
    for b, cap in enumerate(q):
        for row in range(cap):
            pos = qo[b]+row
            blocks = (ek[b]+y-1)//y
            if row >= eq[b]:
                cnt[:, pos] = k
                idx[:, pos] = 0  # Poisoned nonempty storage padding must be ignored.
                continue
            if s.get("force_empty"):
                continue
            if s.get("dense_membership"):
                # Select all logical blocks plus duplicates and one invalid ID.
                vals=torch.tensor([0,blocks-1,0,blocks-1,blocks],dtype=torch.int32)
                vals=vals.sort().values if s["is_input_idx_sorted"] else vals.flip(0)
                idx[:,pos]=vals
                cnt[:,pos]=k
                continue
            n = min(k, (0, 1, 3, k//2, k)[(row+b)%5], blocks)
            cnt[:, pos] = n
            for head in range(h):
                if n:
                    # Include duplicates and non-monotone input for sorted=false.
                    vals = torch.randint(blocks, (n,), generator=rng).sort().values
                    if not s["is_input_idx_sorted"]:
                        vals = vals[torch.randperm(n, generator=rng)]
                    idx[head, pos, :n] = vals
    meta = [torch.tensor(v, dtype=torch.int64 if i < 2 else torch.int32) if p else None
            for i, (v, p) in enumerate(zip((qo, ko, s["q_used"], s["kv_used"]), s["presence"]))]
    return [idx, cnt, *meta], qo, eq, ek


def geometry(s, eq, ek):
    g = sum((n+7)//8 for n in eq)
    y = max(1, s["block_y"])
    logical = max(1, max(((n+y-1)//y for n in ek), default=0))
    u = min(8*(s["top_k"]+s["residual_block_mode"]), logical)
    h = s["heads"]
    return [(h, g, u), (h, g), (h, g, u*y)], g, logical


def reference(s, inputs, qo, eq, ek):
    """Compatibility adapter; all CPU output computation lives in tests/golden.py."""
    del qo
    shapes, groups, logical = geometry(s, eq, ek)
    exact = aclnn_union_sparse_gen(
        *inputs, (s["block_x"], s["block_y"]), s["union_size"], s["mask_type"],
        s["max_q_seqlen"], s["max_kv_seqlen"], s["layout_sparse_pattern"],
        s["is_input_idx_sorted"], s["residual_block_mode"], groups, logical,
    )
    # The unchanged Torch adapter can reserve extra residual padding. Adapt only
    # storage shape here; every valid ID, count and mask bit comes from golden.py.
    out = [torch.full(shape, -1 if i == 0 else 0, dtype=torch.int32) for i, shape in enumerate(shapes)]
    capacity = exact.union_sparse_idx.shape[2]
    out[0][:, :, :capacity] = exact.union_sparse_idx
    out[1].copy_(exact.union_sparse_count)
    out[2][:, :, :capacity*s['block_y']] = exact.exact_mask
    return tuple(out)


class Aclnn:
    def __init__(self):
        self.meta = C.CDLL("libnnopbase.so", mode=C.RTLD_GLOBAL)
        self.lib = C.CDLL(os.environ["USG_VENDOR"]+"/op_api/lib/libcust_opapi.so", mode=C.RTLD_GLOBAL)
        p, i, u = C.c_void_p, C.c_int64, C.c_uint64
        self.meta.aclCreateTensor.argtypes = [C.POINTER(i), u, C.c_int, C.POINTER(i), i, C.c_int, C.POINTER(i), u, p]
        self.meta.aclCreateTensor.restype = p
        self.meta.aclDestroyTensor.argtypes = [p]
        self.meta.aclDestroyTensor.restype = C.c_int
        self.meta.aclCreateIntArray.argtypes = [C.POINTER(i), u]
        self.meta.aclCreateIntArray.restype = p
        self.meta.aclDestroyIntArray.argtypes = [p]
        self.meta.aclDestroyIntArray.restype = C.c_int
        # Mainline ABI: six tensors, blockShape array, nine scalar attributes.
        self.lib.aclnnUnionSparseGenGetWorkspaceSize.argtypes = [p]*7 + [i]*5 + [C.c_bool] + [i]*3 + [p]*3 + [C.POINTER(u), C.POINTER(p)]
        self.lib.aclnnUnionSparseGenGetWorkspaceSize.restype = C.c_int
        self.lib.aclnnUnionSparseGen.argtypes = [p, u, p, p]
        self.lib.aclnnUnionSparseGen.restype = C.c_int

    def descriptor(self, t):
        if t is None:
            return None
        dims = (C.c_int64*t.ndim)(*t.shape)
        strides = (C.c_int64*t.ndim)(*t.stride())
        desc = self.meta.aclCreateTensor(dims, t.ndim, 9 if t.dtype == torch.int64 else 3, strides, 0, 2, dims, t.ndim, t.data_ptr())
        if not desc:
            raise RuntimeError("aclCreateTensor failed")
        return desc

    def call(self, s, inputs, eq, ek):
        shapes, groups, logical = geometry(s, eq, ek)
        device = torch.device("npu:0")
        data = [None if t is None else t.to(device) for t in inputs]
        out = [torch.full(sh, -777, dtype=torch.int32, device=device) for sh in shapes]
        # ctypes uses the current torch_npu stream. Flush producer ops before C API.
        torch.npu.synchronize()
        descriptors = [self.descriptor(t) for t in data+out]
        workspace_size, executor = C.c_uint64(), C.c_void_p()
        block_values = (C.c_int64 * 2)(s["block_x"], s["block_y"])
        block_shape = self.meta.aclCreateIntArray(block_values, 2)
        if not block_shape:
            raise RuntimeError("aclCreateIntArray failed")
        try:
            args = descriptors[:6] + [block_shape, s["union_size"], s["mask_type"],
                    s["max_q_seqlen"], s["max_kv_seqlen"], s["layout_sparse_pattern"], s["is_input_idx_sorted"],
                    s["residual_block_mode"], groups, logical] + descriptors[6:]
            status = self.lib.aclnnUnionSparseGenGetWorkspaceSize(*args, C.byref(workspace_size), C.byref(executor))
            phase = "GetWorkspaceSize"
            if status == 0:
                workspace = torch.empty((workspace_size.value,), dtype=torch.uint8, device=device)
                status = self.lib.aclnnUnionSparseGen(workspace.data_ptr(), workspace_size.value, executor, torch.npu.current_stream().npu_stream)
                phase = "Execute"
                torch.npu.synchronize()
            return status, phase, tuple(out)
        finally:
            self.meta.aclDestroyIntArray(block_shape)
            for desc in descriptors:
                if desc:
                    self.meta.aclDestroyTensor(desc)


_ACL = None
_SPECS = None


@register("executor_union_sparse_gen")
class FunctionApi(BaseApi):
    def __call__(self, input_data, with_output=False):
        del input_data, with_output
        global _ACL, _SPECS
        if _SPECS is None:
            _SPECS = json.loads(Path(os.environ["USG_SPECS"]).read_text())
        s = _SPECS[str(self.task_result.case_config.id)]
        inputs, qo, eq, ek = make_inputs(s)
        if self.device == "cpu":
            if s["suite"] == "interface":
                return torch.tensor([s["contract_status"]], dtype=torch.int32)
            return reference(s, inputs, qo, eq, ek)
        if self.device not in {"npu", "pyaclnn"}:
            raise RuntimeError("unsupported backend "+self.device)
        if _ACL is None:
            _ACL = Aclnn()
        status, phase, out = _ACL.call(s, inputs, eq, ek)
        with open(os.environ["USG_TRACE"], "a") as f:
            f.write(json.dumps({"id": s["id"], "status": status, "phase": phase, "suite": s["suite"]})+"\n")
        if s["suite"] == "interface":
            return torch.tensor([status], dtype=torch.int32, device="npu:0")
        if status:
            raise RuntimeError(f"ACLNN_STATUS={status} phase={phase} case={s['id']}")
        return out
