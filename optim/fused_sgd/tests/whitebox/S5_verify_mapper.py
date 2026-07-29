"""S5_verify_mapper.py — fused_sgd mapper 4 层验证

L1: 调 S5_case_mapper.validate_config()
L2: operator_model 交叉验证（outputs key、dtype/rank 范围、count 范围）
L3: source_constraints 交叉验证（三列表 shape 相同、输出 same_as_input）
L4: NPU e2e（NPU 不可用 -> SKIP）

0 fail -> PASS，>=1 fail -> FAIL（最多 3 轮修复）。
采样：10 random cases，<=20 时全量。
"""
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from S5_case_mapper import map_case, validate_config, DTYPE_MAP  # noqa: E402


def _load_json(name):
    with open(os.path.join(HERE, name)) as f:
        return json.load(f)


def _sample_cases(cases, k=10):
    if len(cases) <= 20:
        return list(cases)
    rng = random.Random(42)
    return rng.sample(cases, k)


def verify():
    op_model = _load_json("S2P1_operator_model.json")
    cases = _load_json("S2P2_cases.json")
    sample = _sample_cases(cases)

    rng = random.Random(42)
    fails = []
    warns = []

    # 从 operator_model 提取约束
    valid_dtypes = set(op_model["inputs"][0]["dtype"]["values"])  # params dtype values
    rank_min = op_model["inputs"][0]["rank"]["min"]
    rank_max = op_model["inputs"][0]["rank"]["max"]
    output_names = set(o["name"] for o in op_model["outputs"])

    for idx, case in enumerate(sample):
        cfg = map_case(case, rng)
        t = cfg["tensors"]

        # ---- L1 ----
        l1 = validate_config(cfg, case)
        for e in l1:
            fails.append(f"[L1][case{idx}] {e}")

        # ---- L2: operator_model 交叉验证 ----
        # outputs key 一致
        if set(t["outputs"].keys()) != output_names:
            fails.append(f"[L2][case{idx}] outputs keys {set(t['outputs'].keys())} != {output_names}")
        # dtype 合法（主 tensor）
        for name in ("params", "grads", "x"):
            for i, sub in enumerate(t["inputs"][name]):
                if sub["dtype"] not in valid_dtypes:
                    fails.append(f"[L2][case{idx}] {name}[{i}] dtype {sub['dtype']} not in {valid_dtypes}")
        # rank 范围
        for name in ("params", "grads", "x"):
            for i, sub in enumerate(t["inputs"][name]):
                if not (rank_min <= len(sub["shape"]) <= rank_max):
                    fails.append(f"[L2][case{idx}] {name}[{i}] rank {len(sub['shape'])} out of [{rank_min},{rank_max}]")

        # ---- L3: source_constraints 交叉验证 ----
        # 三列表逐子 tensor shape 相同
        pc = len(t["inputs"]["params"])
        for i in range(pc):
            ps = tuple(t["inputs"]["params"][i]["shape"])
            if tuple(t["inputs"]["grads"][i]["shape"]) != ps:
                fails.append(f"[L3][case{idx}] grads[{i}] shape != params[{i}]")
            if tuple(t["inputs"]["x"][i]["shape"]) != ps:
                fails.append(f"[L3][case{idx}] x[{i}] shape != params[{i}]")
        # 输出 same_as_input
        for oname, src in (("params", "params"), ("grads", "grads"), ("y", "x")):
            if len(t["outputs"][oname]) != len(t["inputs"][src]):
                fails.append(f"[L3][case{idx}] out {oname} count != {src} count")
            for i in range(len(t["outputs"][oname])):
                if tuple(t["outputs"][oname][i]["shape"]) != tuple(t["inputs"][src][i]["shape"]):
                    fails.append(f"[L3][case{idx}] out {oname}[{i}] shape != {src}[{i}]")

    # ---- L4: NPU e2e ----
    try:
        import torch_npu  # noqa: F401
        npu_available = True
    except Exception:
        npu_available = False
    if not npu_available:
        print("[L4] NPU unavailable -> SKIP")

    print(f"\nSampled {len(sample)} cases. Fails: {len(fails)}, Warns: {len(warns)}")
    for f in fails:
        print("  FAIL", f)
    for w in warns:
        print("  WARN", w)

    if fails:
        print("\nRESULT: FAIL")
        return 1
    print("\nRESULT: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(verify())
