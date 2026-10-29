#!/usr/bin/env python3
"""V1 CPU 数学验证：手算样例 + torch 官方独立对照 + 三入口 golden/competitor 直调。"""
import sys
import numpy as np
import torch

sys.path.insert(0, '/workspace/huangqiang/hq_claude/issue_cannbot/HPTG3/workspace/issue-177/ops-nn/index/unique_consecutive/tests/assets')
import golden as g


def check(name, got, expect):
    ok = got == expect
    print(f"{'PASS' if ok else 'FAIL'} {name}: got={got} expect={expect}")
    return ok


def split_official(official, ri, rc):
    if isinstance(official, tuple):
        lst = list(official)
        return lst[0], (lst[1] if ri else None), (lst[-1] if rc else None)
    return official, None, None


def make_inputs(dt):
    if dt.is_floating_point:
        return torch.randn(97).mul(3).round().to(dt)
    if dt == torch.bool:
        return torch.randint(0, 2, (97,)).bool()
    if dt in (torch.uint8, torch.uint16, torch.uint32, torch.uint64):
        return torch.randint(0, 4, (97,), dtype=dt)
    return torch.randint(-3, 4, (97,), dtype=dt)


results = []
# ---- 共享核心：手算样例 ----
v, inv, c = g._reference_consecutive(torch.tensor([1, 1, 2, 2, 1]), return_inverse=True, return_counts=True)
results.append(check("basic values", v.tolist(), [1, 2, 1]))
results.append(check("basic inverse", inv.tolist(), [0, 0, 1, 1, 2]))
results.append(check("basic counts", c.tolist(), [2, 2, 1]))
v, inv, c = g._reference_consecutive(
    torch.tensor([float('nan'), float('nan'), 1.0, 1.0, float('nan')]),
    return_inverse=True, return_counts=True)
results.append(check("nan adjacent distinct groups", (c.tolist(), v.numel()), ([1, 1, 2, 1], 4)))
v, _, c = g._reference_consecutive(torch.tensor([-0.0, 0.0, -0.0, 1.0]), return_counts=True)
results.append(check("signed zero same group", c.tolist(), [3, 1]))
results.append(check("signed zero head signbit", np.signbit(v[0].item()), True))
v, _, c = g._reference_consecutive(
    torch.tensor([2**63 - 1, 2**63 - 1, -(2**63), 2**53 + 1, 2**53 + 1], dtype=torch.int64),
    return_counts=True)
results.append(check("int64 boundary values", v.tolist(), [2**63 - 1, -(2**63), 2**53 + 1]))
results.append(check("int64 boundary counts", c.tolist(), [2, 1, 2]))
v, _, c = g._reference_consecutive(
    torch.tensor([2**64 - 1, 2**64 - 1, 0, 2**64 - 2], dtype=torch.uint64), return_counts=True)
results.append(check("uint64 boundary values", v.tolist(), [2**64 - 1, 0, 2**64 - 2]))
results.append(check("uint64 boundary counts", c.tolist(), [2, 1, 1]))
t6 = torch.tensor([[1, 1, 2], [3, 3, 3], [1, 1, 2]])
v, inv, c = g._reference_consecutive(t6, return_inverse=True, return_counts=True, dim=0)
results.append(check("dim0 values(slices)", v.tolist(), [[1, 1, 2], [3, 3, 3], [1, 1, 2]]))
results.append(check("dim0 inverse", inv.tolist(), [0, 1, 2]))
results.append(check("dim0 counts", c.tolist(), [1, 1, 1]))
v, _, c = g._reference_consecutive(t6, return_counts=True, dim=1)
results.append(check("dim1 values(slices)", v.tolist(), [[1, 2], [3, 3], [1, 2]]))
results.append(check("dim1 counts(slices)", c.tolist(), [2, 1]))
v, inv, c = g._reference_consecutive(torch.empty(0, dtype=torch.int64), return_inverse=True, return_counts=True)
results.append(check("empty shapes", (tuple(v.shape), tuple(inv.shape), tuple(c.shape)), ((0,), (0,), (0,))))

# ---- complex 补充路径（torch 官方不支持 complex，手算核对）----
flat = np.array([complex(1, 2), complex(1, 2), complex(1, -2), complex(3, 4), complex(3, 4)], dtype=np.complex64)
v, inv, c = g._reference_consecutive(torch.from_numpy(flat), return_inverse=True, return_counts=True)
results.append(check("complex manual", (v.tolist(), inv.tolist(), c.tolist()),
                     ([complex(1, 2), complex(1, -2), complex(3, 4)], [0, 0, 1, 2, 2], [2, 1, 2])))
results.append(check("complex dtype preserved", v.dtype, torch.complex64))
t8b = torch.tensor([complex(float('nan'), 1), complex(float('nan'), 1), complex(0, 1)], dtype=torch.complex64)
v, _, c = g._reference_consecutive(t8b, return_counts=True)
results.append(check("complex nan components distinct", c.tolist(), [1, 1, 1]))
v, _, c = g._reference_consecutive(
    torch.tensor([complex(1.5, 2.5), complex(1.5, 2.5), complex(0, 1)], dtype=torch.complex128),
    return_counts=True)
results.append(check("complex128 counts", c.tolist(), [2, 1]))
results.append(check("complex128 dtype", v.dtype, torch.complex128))
v, inv, c = g._reference_consecutive(torch.empty(0, dtype=torch.complex64), return_inverse=True, return_counts=True)
results.append(check("complex empty", (tuple(v.shape), tuple(inv.shape), tuple(c.shape)), ((0,), (0,), (0,))))
v, _, c = g._reference_consecutive(torch.tensor([True, True, False, False, True]), return_counts=True)
results.append(check("bool values", v.tolist(), [True, False, True]))
results.append(check("bool counts", c.tolist(), [2, 2, 1]))

# ---- torch 官方 API 独立对照（13 dtype × 4 开关组合）----
for dt in [torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8, torch.uint16,
           torch.uint32, torch.uint64, torch.float16, torch.bfloat16, torch.float32,
           torch.float64, torch.bool]:
    t = make_inputs(dt)
    for (ri, rc) in [(False, False), (True, False), (False, True), (True, True)]:
        gv, gi, gc = g._reference_consecutive(t, return_inverse=ri, return_counts=rc)
        official = torch.unique_consecutive(t, return_inverse=ri, return_counts=rc, dim=None)
        ov, oi, oc = split_official(official, ri, rc)
        ok = torch.equal(gv, ov) and (not ri or torch.equal(gi, oi)) and (not rc or torch.equal(gc, oc))
        results.append(check(f"official cross {str(dt)[6:]} inv={ri} cnt={rc}", ok, True))

# ---- Kernel golden（手算 + 拒绝域 + 占位合同）----
y, idx, count = g.unique_consecutive_golden(np.array([5, 5, 3, 3, 3, 5], dtype=np.int32),
                                            return_counts=True, axis=1000, out_idx=9)
results.append(check("kernel y", y.tolist(), [5, 3, 5]))
results.append(check("kernel idx placeholder (1,)/i64", (idx.shape, idx.dtype), ((1,), np.dtype(np.int64))))
results.append(check("kernel count", count.tolist(), [2, 3, 1]))
y, idx, count = g.unique_consecutive_golden(np.array([5, 5, 3, 3, 3, 5], dtype=np.int32),
                                            return_counts=True, axis=1000, out_idx=3)
results.append(check("kernel count int32 via out_idx=3", count.dtype, np.dtype(np.int32)))
y, idx, count = g.unique_consecutive_golden(np.array([5, 5, 3], dtype=np.int64), return_counts=False, axis=1000)
results.append(check("kernel count placeholder when off", count.shape, (1,)))
results.append(check("kernel y values when count off", y.tolist(), [5, 3]))
y, idx, count = g.unique_consecutive_golden(np.empty(0, dtype=np.int64), return_counts=True, axis=1000)
results.append(check("kernel empty", (y.shape, idx.shape, count.shape), ((0,), (0,), (0,))))
for bad_kwargs, tag in [({"axis": 0}, "axis"), ({"return_idx": True}, "return_idx")]:
    try:
        g.unique_consecutive_golden(np.array([1]), **bad_kwargs)
        results.append(check(f"kernel {tag} reject", "no error", "ValueError"))
    except ValueError:
        results.append(check(f"kernel {tag} reject", "ValueError", "ValueError"))
import ml_dtypes
bf = np.array([ml_dtypes.bfloat16(1.5), ml_dtypes.bfloat16(1.5), ml_dtypes.bfloat16(2.5)],
               dtype=ml_dtypes.bfloat16)
y, idx, count = g.unique_consecutive_golden(bf, return_counts=True, axis=1000)
results.append(check("kernel bf16 dtype preserved", y.dtype, bf.dtype))
results.append(check("kernel bf16 y", [float(x) for x in y], [1.5, 2.5]))
results.append(check("kernel bf16 count", count.tolist(), [2, 1]))

# ---- ACLNN golden（三槽位 / None 语义 / dim 哨兵 / dtype 适配）----
res = g.aclnn_unique_consecutive_golden(torch.tensor([7, 7, 8, 8, 7]), True, True, 1000)
results.append(check("aclnn values", res[0].tolist(), [7, 8, 7]))
results.append(check("aclnn inverse", res[1].tolist(), [0, 0, 1, 1, 2]))
results.append(check("aclnn counts", res[2].tolist(), [2, 2, 1]))
res = g.aclnn_unique_consecutive_golden(torch.tensor([7, 7, 8]), False, False, 1000)
results.append(check("aclnn all-off slots", (len(res), res[1] is None, res[2] is None), (3, True, True)))
res = g.aclnn_unique_consecutive_golden(torch.tensor([7, 7, 8]), False, True, 1000)
results.append(check("aclnn counts-only", (len(res), res[0].tolist(), res[2].tolist()), (3, [7, 8], [2, 1])))
res = g.aclnn_unique_consecutive_golden(torch.tensor([[1, 1, 2], [1, 1, 2], [3, 3, 3]]), True, True, -2)
results.append(check("aclnn dim=-2 values", res[0].tolist(), [[1, 1, 2], [3, 3, 3]]))
res = g.aclnn_unique_consecutive_golden(torch.tensor([1, 1, 2]), False, True, 1000,
                                        countsOut=torch.empty(2, dtype=torch.int32))
results.append(check("aclnn counts int32 adaptation", res[2].dtype, torch.int32))

# ---- E2E golden（ATen Python 层裁剪语义的可变结构）----
r = g.UniqueConsecutiveTorchSpec.golden(torch.tensor([1, 1, 2, 2, 1]))
results.append(check("e2e values-only", r.tolist(), [1, 2, 1]))
r = g.UniqueConsecutiveTorchSpec.golden(torch.tensor([1, 1, 2, 2, 1]), return_inverse=True)
results.append(check("e2e values+inv", (len(r), r[0].tolist(), r[1].tolist()), (2, [1, 2, 1], [0, 0, 1, 1, 2])))
r = g.UniqueConsecutiveTorchSpec.golden(torch.tensor([1, 1, 2, 2, 1]), return_inverse=True, return_counts=True)
results.append(check("e2e triple", (len(r), r[2].tolist()), (3, [2, 2, 1])))
r = g.UniqueConsecutiveTorchSpec.golden(torch.tensor([[1, 1, 2], [1, 1, 2]]), return_counts=True, dim=0)
results.append(check("e2e dim0", (len(r), r[0].tolist(), r[1].tolist()), (2, [[1, 1, 2]], [2])))

# ---- third_party competitors 直调 ----
comp = g.UniqueConsecutiveTorchCompetitor(return_inverse=True, return_counts=True)
r = comp(torch.tensor([1, 1, 2, 2, 1]))
results.append(check("competitor e2e", (len(r), r[1].tolist()), (3, [0, 0, 1, 1, 2])))
comp = g.UniqueConsecutiveAclnnCompetitor(returnInverse=False, returnCounts=True)
r = comp(torch.tensor([1, 1, 2, 2, 1]), dim=1000)
results.append(check("competitor aclnn", (len(r), r[2].tolist()), (3, [2, 2, 1])))
comp = g.UniqueConsecutiveKernelCompetitor(return_counts=True)
r = comp(torch.tensor([1, 1, 2, 2, 1]))
results.append(check("competitor kernel", (len(r), r[1], r[2].tolist()), (3, None, [2, 2, 1])))
results.append(check("competitor kernel int32 counts",
                     g.UniqueConsecutiveKernelCompetitor(return_counts=True, out_idx=3)(
                         torch.tensor([1, 1, 2, 2, 1]))[2].dtype, torch.int32))
try:
    g.UniqueConsecutiveKernelCompetitor(return_idx=True)
    results.append(check("competitor kernel return_idx reject", "no error", "NotImplementedError"))
except NotImplementedError:
    results.append(check("competitor kernel return_idx reject", "NotImplementedError", "NotImplementedError"))

# ---- customize_inputs 模式注入 ----
x = np.zeros((6,), dtype=np.int32)
g.UniqueConsecutiveKernelSpec.customize_inputs(x, testcase_name="uc_x_order_pattern_x")
results.append(check("kernel customize order", x.tolist(), [3, 1, 3, 2, 1, -1]))
x = np.zeros((5,), dtype=np.float32)
g.UniqueConsecutiveKernelSpec.customize_inputs(x, testcase_name="uc_x_signed_zero_x")
results.append(check("kernel customize signed_zero", x.tolist(), [-0.0, 0.0, -2.0, 1.0, 1.0]))
results.append(check("kernel customize signbit", bool(np.signbit(x[0])), True))
t = torch.zeros((6,), dtype=torch.int64)
g.UniqueConsecutiveAclnnSpec.customize_inputs(t, testcase_name="uc_x_largeint_x")
results.append(check("aclnn customize largeint",
                     t.tolist(), [2**63 - 1, 2**63 - 1, -(2**63), 2**53 + 1, 2**53 + 1, 2**63 - 1]))
t = torch.zeros((4,), dtype=torch.uint64)
g.UniqueConsecutiveTorchSpec.customize_inputs(t, testcase_name="uc_e2e_u64_largeint")
results.append(check("e2e customize u64 largeint", t.tolist(), [2**64 - 1, 2**64 - 1, 0, 2**64 - 2]))
t = torch.zeros((5,), dtype=torch.float16)
g.UniqueConsecutiveTorchSpec.customize_inputs(t, testcase_name="uc_e2e_f16_nan")
results.append(check("e2e customize nan", len(t.tolist()), 5))

n_fail = sum(1 for r in results if not r)
print(f"\n=== V1 CPU MATH VERIFICATION: {len(results)} checks, {n_fail} failed ===")
sys.exit(1 if n_fail else 0)
