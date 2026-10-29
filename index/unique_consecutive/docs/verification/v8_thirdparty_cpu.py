#!/usr/bin/env python3
"""V8 third_party CPU 直调验证：三 Spec 的竞品类在 CPU 上的注册、Tensor 适配与数值自证。

GOLDEN.13 要求：参考注册、Loader 命中与设备通过分别记录。本脚本给出
- Loader 命中（get_spec_attr third_party）
- 竞品类 CPU 实例化 + native torch 调用（无 cast/copy/pad）
- 与 torch 官方 API 独立对照（13 dtype × 开关组合）
- 竞品类合同（拒绝域 NotImplementedError）
GPU 执行：本机无 CUDA 设备 → 记「待验证」，不以 CPU 冒充 GPU。
"""
import sys

import numpy as np
import torch

sys.path.insert(0, '/workspace/huangqiang/hq_claude/issue_cannbot/HPTG3/workspace/issue-177/ops-nn/index/unique_consecutive/tests/assets')
import golden as g

os_plugin_dir = '/workspace/huangqiang/hq_claude/issue_cannbot/HPTG3/workspace/issue-177/ops-test-kit'
import os
os.chdir(os_plugin_dir)
sys.path.insert(0, os_plugin_dir)
from ttk.test_spec import get_spec_attr

PLUGIN = '/workspace/huangqiang/hq_claude/issue_cannbot/HPTG3/workspace/issue-177/ops-nn/index/unique_consecutive/tests/assets'

results = []


def check(name, got, expect):
    ok = got == expect
    print(f"{'PASS' if ok else 'FAIL'} {name}: got={got} expect={expect}")
    return ok


def make_inputs(dt):
    if dt.is_floating_point:
        return torch.randn(97).mul(3).round().to(dt)
    if dt == torch.bool:
        return torch.randint(0, 2, (97,)).bool()
    if dt in (torch.uint8, torch.uint16, torch.uint32, torch.uint64):
        return torch.randint(0, 4, (97,), dtype=dt)
    return torch.randint(-3, 4, (97,), dtype=dt)


def split_official(official, ri, rc):
    if isinstance(official, tuple):
        lst = list(official)
        return lst[0], (lst[1] if ri else None), (lst[-1] if rc else None)
    return official, None, None


# 1. Loader 命中
for key, cls_name in [
    ("unique_consecutive", "UniqueConsecutiveKernelCompetitor"),
    ("aclnnUniqueConsecutive", "UniqueConsecutiveAclnnCompetitor"),
    ("torch.unique_consecutive", "UniqueConsecutiveTorchCompetitor"),
]:
    tp = get_spec_attr(key, "third_party", PLUGIN)
    ok = isinstance(tp, dict) and "torch" in tp and tp["torch"].__name__ == cls_name
    results.append(check(f"loader third_party {key}", ok, True))

# 2. E2E competitor vs torch 官方（13 dtype × 4 开关）
for dt in [torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8, torch.uint16,
           torch.uint32, torch.uint64, torch.float16, torch.bfloat16, torch.float32,
           torch.float64, torch.bool]:
    t = make_inputs(dt)
    for (ri, rc) in [(False, False), (True, False), (False, True), (True, True)]:
        comp = g.UniqueConsecutiveTorchCompetitor(return_inverse=ri, return_counts=rc)
        c_r = comp(t, dim=None)
        o_r = torch.unique_consecutive(t, return_inverse=ri, return_counts=rc, dim=None)
        ok = _ = True
        cv, ci, cc = (None, None, None)
        if isinstance(c_r, tuple):
            cv, ci, cc = split_official(c_r, ri, rc)
        else:
            cv = c_r
        ov, oi, oc = split_official(o_r, ri, rc)
        ok = torch.equal(cv, ov) and (not ri or torch.equal(ci, oi)) and (not rc or torch.equal(cc, oc))
        results.append(check(f"e2e competitor vs official {str(dt)[6:]} inv={ri} cnt={rc}", ok, True))

# 3. ACLNN competitor vs torch 官方（含 dim 模式）
for dt in [torch.int64, torch.float32]:
    t = make_inputs(dt)
    for (ri, rc) in [(False, False), (True, False), (False, True), (True, True)]:
        comp = g.UniqueConsecutiveAclnnCompetitor(returnInverse=ri, returnCounts=rc)
        c_r = comp(t, dim=1000)
        o_r = torch.unique_consecutive(t, return_inverse=ri, return_counts=rc, dim=None)
        cv, ci, cc = split_official(c_r, ri, rc)
        ov, oi, oc = split_official(o_r, ri, rc)
        ok = torch.equal(cv, ov) and (not ri or torch.equal(ci, oi)) and (not rc or torch.equal(cc, oc))
        results.append(check(f"aclnn competitor vs official {str(dt)[6:]} inv={ri} cnt={rc}", ok, True))
# dim 语义（哨兵 1000 → None）
t2 = torch.tensor([[1, 1, 2], [1, 1, 2], [3, 3, 3]])
comp = g.UniqueConsecutiveAclnnCompetitor(returnInverse=True, returnCounts=True)
c_r = comp(t2, dim=0)
o_r = torch.unique_consecutive(t2, dim=0, return_inverse=True, return_counts=True)
ok = torch.equal(c_r[0], o_r[0]) and torch.equal(c_r[1], o_r[1]) and torch.equal(c_r[2], o_r[2])
results.append(check("aclnn competitor dim=0", ok, True))

# 4. Kernel competitor（展平合同）vs torch 官方
for dt in [torch.int8, torch.int64, torch.uint64, torch.bfloat16]:
    t = make_inputs(dt)
    comp = g.UniqueConsecutiveKernelCompetitor(return_counts=True)
    c_r = comp(t)
    o_v, o_c = torch.unique_consecutive(t, return_counts=True, dim=None)
    ok = torch.equal(c_r[0], o_v) and torch.equal(c_r[2], o_c) and c_r[1] is None
    results.append(check(f"kernel competitor {str(dt)[6:]}", ok, True))
# out_idx=INT32
comp = g.UniqueConsecutiveKernelCompetitor(return_counts=True, out_idx=3)
c_r = comp(torch.tensor([1, 1, 2, 2, 1]))
ok = torch.equal(c_r[2], torch.tensor([2, 2, 1], dtype=torch.int32)) and c_r[2].dtype == torch.int32
results.append(check("kernel competitor out_idx=3 int32 counts", ok, True))

# 5. 竞品类合同（复杂 dtype 与越域参数显式拒绝）
try:
    g.UniqueConsecutiveTorchCompetitor()(torch.tensor([1 + 2j]))
    results.append(check("competitor complex reject", "no error", "NotImplementedError"))
except NotImplementedError:
    results.append(check("competitor complex reject", "NotImplementedError", "NotImplementedError"))
try:
    g.UniqueConsecutiveKernelCompetitor(return_idx=True)
    results.append(check("competitor kernel return_idx reject", "no error", "NotImplementedError"))
except NotImplementedError:
    results.append(check("competitor kernel return_idx reject", "NotImplementedError", "NotImplementedError"))
try:
    g.UniqueConsecutiveKernelCompetitor(return_counts=True)(torch.tensor([1.5, 1.5]), axis=0)
    results.append(check("competitor kernel axis reject", "no error", "NotImplementedError"))
except NotImplementedError:
    results.append(check("competitor kernel axis reject", "NotImplementedError", "NotImplementedError"))

print("\nNOTE: GPU execution NOT performed — host has no CUDA device; recorded as pending-verification.")
n_fail = sum(1 for r in results if not r)
print(f"\n=== V8 THIRD-PARTY CPU: {len(results)} checks, {n_fail} failed ===")
sys.exit(1 if n_fail else 0)
