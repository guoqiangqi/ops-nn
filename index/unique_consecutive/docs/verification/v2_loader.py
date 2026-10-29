#!/usr/bin/env python3
"""V2 Loader 验证：__spec__ 三 key 的 golden/tolerance/third_party/customize_inputs 命中。"""
import os
import sys

os.chdir('/workspace/huangqiang/hq_claude/issue_cannbot/HPTG3/workspace/issue-177/ops-test-kit')
sys.path.insert(0, os.getcwd())
sys.path.insert(0, '/workspace/huangqiang/hq_claude/issue_cannbot/HPTG3/workspace/issue-177/ops-test-kit')

from ttk.test_spec import get_spec_attr, get_spec_class_meta

PLUGIN = '/workspace/huangqiang/hq_claude/issue_cannbot/HPTG3/workspace/issue-177/ops-nn/index/unique_consecutive/tests/assets'

results = []
for key in ["unique_consecutive", "aclnnUniqueConsecutive", "torch.unique_consecutive"]:
    for attr in ["golden", "tolerance", "third_party", "customize_inputs"]:
        val = get_spec_attr(key, attr, PLUGIN)
        ok = val is not None
        results.append((key, attr, ok, type(val).__name__ if val is not None else "None"))
        print(f"{'PASS' if ok else 'FAIL'} {key}.{attr} -> {type(val).__name__ if val is not None else 'None'}")
    meta = get_spec_class_meta(key, PLUGIN)
    ok = meta is not None and meta.get("class_name")
    print(f"{'PASS' if ok else 'FAIL'} {key} class meta -> {meta}")

# 老式 __golden__ 注册保留验证（兼容层）
sys.path.insert(0, PLUGIN)
import importlib.util
spec = importlib.util.spec_from_file_location("golden_check", os.path.join(PLUGIN, "golden.py"))
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
ok = mod.__golden__.get("kernel", {}).get("unique_consecutive") == "unique_consecutive_golden"
print(f"{'PASS' if ok else 'FAIL'} legacy __golden__ kernel registration kept")

n_fail = sum(1 for *_, ok, _ in [(r[0], r[1], r[2], r[3]) for r in results] if not ok)
print(f"\n=== V2 LOADER: {len(results)} attribute lookups, {n_fail} missed ===")
sys.exit(1 if n_fail else 0)
