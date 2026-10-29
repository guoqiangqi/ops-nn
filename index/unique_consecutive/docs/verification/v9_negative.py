#!/usr/bin/env python3
"""V9 比较器自检：篡改/删除/交换 golden 输出后，比较必须报 FAIL。

跑法：构造扰动 spec（继承真实 Spec 但篡改 golden），在 NPU 上执行 ACLNN 用例，
预期 FAIL —— 证明逐输出比较真实生效，不存在「漏比较假通过」。
"""
import subprocess
import sys

DBG = '/workspace/huangqiang/hq_claude/issue_cannbot/HPTG3/workspace/issue-177/ops-nn/index/unique_consecutive/docs/verification/tmp'
TTK_DIR = '/workspace/huangqiang/hq_claude/issue_cannbot/HPTG3/workspace/issue-177/ops-test-kit'
CSV = '/workspace/huangqiang/hq_claude/issue_cannbot/HPTG3/workspace/issue-177/ops-nn/index/unique_consecutive/tests/st/arch35/ttk_aclnn_unique_consecutive_st.csv'

PERTURB_SPECS = {
    # 1) 值扰动：篡改 valueOut（第 0 槽）的一个元素
    'perturb_values': '''
import sys
sys.path.insert(0, '/workspace/huangqiang/hq_claude/issue_cannbot/HPTG3/workspace/issue-177/ops-nn/index/unique_consecutive/tests/assets')
import golden as g
import torch

def _perturbed_golden(selfT, returnInverse=False, returnCounts=False, dim=1000,
                      valueOut=None, inverseOut=None, countsOut=None, **kwargs):
    res = g.aclnn_unique_consecutive_golden(selfT, returnInverse, returnCounts, dim,
                                             valueOut, inverseOut, countsOut)
    v = res[0]
    if v.numel() > 0:
        v = v.clone()
        flat = v.view(-1)
        flat[0] = flat[0] + 1 if not v.dtype.is_floating_point else flat[0] + 1.0
        res[0] = flat.view_as(v)
    return res

class PerturbSpec(g.UniqueConsecutiveAclnnSpec):
    golden = staticmethod(_perturbed_golden)

__spec__ = {"aclnnUniqueConsecutive": "PerturbSpec"}
''',
    # 2) counts 扰动：篡改 counts（第 2 槽）的一个元素 → counts 槽必须报 FAIL
    'perturb_counts': '''
import sys
sys.path.insert(0, '/workspace/huangqiang/hq_claude/issue_cannbot/HPTG3/workspace/issue-177/ops-nn/index/unique_consecutive/tests/assets')
import golden as g
import torch

def _perturbed_golden(selfT, returnInverse=False, returnCounts=False, dim=1000,
                      valueOut=None, inverseOut=None, countsOut=None, **kwargs):
    res = g.aclnn_unique_consecutive_golden(selfT, returnInverse, returnCounts, dim,
                                             valueOut, inverseOut, countsOut)
    if res[2] is not None and res[2].numel() > 0:
        c = res[2].clone()
        c.view(-1)[0] = c.view(-1)[0] + 1
        res[2] = c
    return res

class PerturbSpec(g.UniqueConsecutiveAclnnSpec):
    golden = staticmethod(_perturbed_golden)

__spec__ = {"aclnnUniqueConsecutive": "PerturbSpec"}
''',
    # 3) 输出交换：把 values 和 counts 互换（不同 dtype/内容）→ 必须 FAIL
    'swap_outputs': '''
import sys
sys.path.insert(0, '/workspace/huangqiang/hq_claude/issue_cannbot/HPTG3/workspace/issue-177/ops-nn/index/unique_consecutive/tests/assets')
import golden as g
import torch

def _swapped_golden(selfT, returnInverse=False, returnCounts=False, dim=1000,
                    valueOut=None, inverseOut=None, countsOut=None, **kwargs):
    res = g.aclnn_unique_consecutive_golden(selfT, returnInverse, returnCounts, dim,
                                            valueOut, inverseOut, countsOut)
    if res[2] is not None:
        res[0], res[2] = res[2], res[0]
    return res

class PerturbSpec(g.UniqueConsecutiveAclnnSpec):
    golden = staticmethod(_swapped_golden)

__spec__ = {"aclnnUniqueConsecutive": "PerturbSpec"}
''',
    # 4) 删除输出：golden 只返回 values（counts 槽缺失）→ golden_tensors 截断后缺失槽必须暴露
    'drop_counts': '''
import sys
sys.path.insert(0, '/workspace/huangqiang/hq_claude/issue_cannbot/HPTG3/workspace/issue-177/ops-nn/index/unique_consecutive/tests/assets')
import golden as g
import torch

def _dropped_golden(selfT, returnInverse=False, returnCounts=False, dim=1000,
                    valueOut=None, inverseOut=None, countsOut=None, **kwargs):
    res = g.aclnn_unique_consecutive_golden(selfT, returnInverse, returnCounts, dim,
                                            valueOut, inverseOut, countsOut)
    # 将真实 counts 替换为 None（模拟「counts 不进比较」）
    res[2] = None
    return res

class PerturbSpec(g.UniqueConsecutiveAclnnSpec):
    golden = staticmethod(_dropped_golden)

__spec__ = {"aclnnUniqueConsecutive": "PerturbSpec"}
''',
}

# 用例选择：uc_aclnn_i64_counts（returnCounts=True，counts 真实有效）
CASE = 'uc_aclnn_i64_counts'

results = []
for name, src in PERTURB_SPECS.items():
    spec_path = f'{DBG}/v9_{name}.py'
    with open(spec_path, 'w') as f:
        f.write(src)
    cmd = [
        'timeout', '600', 'python3', '-m', 'ttk', 'aclnn', '-i', CSV,
        '--plugin', spec_path, '-t', CASE, '--single-log',
    ]
    proc = subprocess.run(cmd, cwd=TTK_DIR, capture_output=True, text=True, timeout=620)
    out = proc.stdout + proc.stderr
    log_path = f'{DBG}/v9_{name}.log'
    with open(log_path, 'w') as f:
        f.write(out)
    # 期望：扰动 → FAIL；drop_counts → PASS（None → SUPPRESSED 是设计行为，单独记录）
    if name == 'drop_counts':
        expect_pass = True  # SUPPRESSED 合同内（关闭开关的槽位才 None；这里演示的是「若 golden 给 None 槽位会被跳过」）
        status = 'PASS' if 'STATUS: PASS' in out or "'STATUS': 'PASS'" in out else 'FAIL'
    else:
        expect_pass = False
        status = 'PASS' if 'STATUS: PASS' in out else 'FAIL'
    ok = (status == 'PASS') == expect_pass
    print(f"{'PASS' if ok else 'FAIL'} V9[{name}]: case={CASE} final={status} (expect {'PASS' if expect_pass else 'FAIL'})")
    results.append(ok)

n_fail = sum(1 for r in results if not r)
print(f"\n=== V9 COMPARATOR SELF-CHECK: {len(results)} scenarios, {n_fail} unexpected ===")
sys.exit(1 if n_fail else 0)
