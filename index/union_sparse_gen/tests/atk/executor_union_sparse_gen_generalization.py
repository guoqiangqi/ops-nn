"""ATK precision executor and separate ACLNN interface-status observations.

Interface suite compares *return codes*, never operator output accuracy. A match
in that suite is not evidence that a requested generalization is supported.
"""
import ctypes as C
import json
import os
from pathlib import Path

import torch
import torch_npu  # noqa: F401
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi


def make_inputs(s):
    y, k, h = s["block_y"], s["top_k"], s["heads"]
    q, kv = s["q_storage"], s["kv_storage"]
    eq = s["q_used"] if s["presence"][2] else q
    ek = s["kv_used"] if s["presence"][3] else kv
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
            if s["residual_block_mode"] and s["is_causal"]:
                blocks = max(0, ek[b]-eq[b]+row+1)//y
            n = min((0, 1, 3, k//2, k)[(row+b)%5], blocks)
            cnt[:, pos] = n
            for head in range(h):
                if n:
                    # Include duplicates and non-monotone input for sorted=false.
                    vals = torch.randint(blocks, (n,), generator=rng).sort().values
                    if not s["is_input_idx_sorted"]:
                        vals = vals[torch.randperm(n, generator=rng)]
                    idx[head, pos, :n] = vals
    meta = [torch.tensor(v, dtype=torch.int32) if p else None
            for v, p in zip((qo, ko, s["q_used"], s["kv_used"]), s["presence"])]
    return [idx, cnt, *meta], qo, eq, ek


def geometry(s, eq, ek):
    g = sum((n+7)//8 for n in eq)
    logical = max(1, max((n+s["block_y"]-1)//s["block_y"] for n in ek))
    u = min(8*(s["top_k"]+s["residual_block_mode"]), logical)
    h, y = s["heads"], s["block_y"]
    return [(h, g, u), (h, g), (h, g, u*y)], g, logical


def reference(s, inputs, qo, eq, ek):
    """Scalar set/bit oracle, independent of tiling and device implementation."""
    shapes, _, _ = geometry(s, eq, ek)
    result = [torch.full(shapes[0], -1, dtype=torch.int32),
              torch.zeros(shapes[1], dtype=torch.int32), torch.zeros(shapes[2], dtype=torch.int32)]
    idx, cnt = inputs[:2]
    y, group = s["block_y"], 0
    for b, qlen in enumerate(eq):
        for start in range(0, qlen, 8):
            rows = min(8, qlen-start)
            for h in range(s["heads"]):
                members = {}
                for slot in range(rows):
                    pos = qo[b]+start+slot
                    visible = ek[b]-qlen+start+slot+1
                    for block in idx[h, pos, :int(cnt[h, pos])].tolist():
                        if 0 <= block < (ek[b]+y-1)//y and (not s["residual_block_mode"] or block < max(0, visible)//y):
                            members[block] = members.get(block, 0) | (1 << slot)
                    if s["residual_block_mode"] and visible > 0 and visible % y:
                        block = visible//y
                        members[block] = members.get(block, 0) | (1 << slot)
                ordered = sorted(members)
                result[1][h, group] = len(ordered)
                for rank, block in enumerate(ordered):
                    result[0][h, group, rank] = block
                    for lane in range(y):
                        token = block*y+lane
                        bits = sum(1 << slot for slot in range(rows)
                                   if members[block] & (1 << slot) and token < ek[b]
                                   and (not s["is_causal"] or token < ek[b]-qlen+start+slot+1))
                        result[2][h, group, rank*y+lane] = bits
            group += 1
    return tuple(result)


class Aclnn:
    def __init__(self):
        self.meta = C.CDLL("libnnopbase.so", mode=C.RTLD_GLOBAL)
        self.lib = C.CDLL(os.environ["USG_VENDOR"]+"/op_api/lib/libcust_opapi.so", mode=C.RTLD_GLOBAL)
        p, i, u = C.c_void_p, C.c_int64, C.c_uint64
        self.meta.aclCreateTensor.argtypes = [C.POINTER(i), u, C.c_int, C.POINTER(i), i, C.c_int, C.POINTER(i), u, p]
        self.meta.aclCreateTensor.restype = p
        self.meta.aclDestroyTensor.argtypes = [p]
        self.meta.aclDestroyTensor.restype = C.c_int
        self.lib.aclnnUnionSparseGenGetWorkspaceSize.argtypes = [p]*6 + [i]*3 + [C.c_bool] + [i]*3 + [C.c_bool] + [i]*3 + [p]*3 + [C.POINTER(u), C.POINTER(p)]
        self.lib.aclnnUnionSparseGenGetWorkspaceSize.restype = C.c_int
        self.lib.aclnnUnionSparseGen.argtypes = [p, u, p, p]
        self.lib.aclnnUnionSparseGen.restype = C.c_int

    def descriptor(self, t):
        if t is None:
            return None
        dims = (C.c_int64*t.ndim)(*t.shape)
        strides = (C.c_int64*t.ndim)(*t.stride())
        desc = self.meta.aclCreateTensor(dims, t.ndim, 3, strides, 0, 2, dims, t.ndim, t.data_ptr())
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
        try:
            args = descriptors[:6] + [1, s["block_y"], 8, s["is_causal"],
                    s["max_q_seqlen"], s["max_kv_seqlen"], 4, s["is_input_idx_sorted"],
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
            for desc in descriptors:
                if desc:
                    self.meta.aclDestroyTensor(desc)


_ACL = None
_SPECS = None


@register("executor_union_sparse_gen_generalization")
class FunctionApi(BaseApi):
    def __call__(self, input_data, with_output=False):
        del input_data, with_output
        global _ACL, _SPECS
        if _SPECS is None:
            _SPECS = json.loads(Path(os.environ["USG_GENERALIZATION_SPECS"]).read_text())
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
        with open(os.environ["USG_GENERALIZATION_TRACE"], "a") as f:
            f.write(json.dumps({"id": s["id"], "status": status, "phase": phase, "suite": s["suite"]})+"\n")
        if s["suite"] == "interface":
            return torch.tensor([status], dtype=torch.int32, device="npu:0")
        if status:
            raise RuntimeError(f"ACLNN_STATUS={status} phase={phase} case={s['id']}")
        return out
