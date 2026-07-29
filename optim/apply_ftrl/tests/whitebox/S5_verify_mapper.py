"""S5_verify_mapper.py — apply_ftrl mapper 4 层自动验证

L1: S5_case_mapper.validate_config()
L2: operator_model 交叉验证（outputs key、dtype/rank 范围）
L3: source_constraints 交叉验证（sync_with / 标量约束）
L4: NPU e2e（NPU 不可用则 SKIP）

0 fail -> PASS，>=1 fail -> FAIL。采样 10 random cases，<=20 时全量。
"""
import json
import math
import os
import random
import sys

import S5_case_mapper as M

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def _load(name):
    with open(os.path.join(OUT_DIR, name)) as f:
        return json.load(f)


def main():
    cases = _load("S2P2_cases.json")
    model = _load("S2P1_operator_model.json")

    # 采样
    rng = random.Random(42)
    if len(cases) <= 20:
        sample = list(cases)
    else:
        sample = rng.sample(cases, 10)

    map_rng = random.Random(42)
    fails = []
    warns = []

    # operator_model 约束提取
    out_keys = {o["name"] for o in model["outputs"]}
    var_dtype_vals = set(model["inputs"][0]["dtype"]["values"])
    var_rank = model["inputs"][0]["rank"]

    for i, case in enumerate(sample):
        cfg = M.map_case(case, map_rng)
        t = cfg["tensors"]
        inp = t["inputs"]
        out = t["outputs"]
        tag = f"[case#{i} {case.get('_group', '?')}/{case.get('var_dtype')}]"

        # ---- L1 ----
        errs = M.validate_config(cfg, case)
        for e in errs:
            fails.append(f"L1 {tag}: {e}")

        # ---- L2 operator_model 交叉验证 ----
        if set(out.keys()) != out_keys:
            fails.append(f"L2 {tag}: outputs key {set(out.keys())} != {out_keys}")
        vd = inp["var"]["dtype"]
        if vd not in var_dtype_vals:
            fails.append(f"L2 {tag}: var dtype {vd} not in {var_dtype_vals}")
        vn = len(inp["var"]["shape"])
        if not (var_rank["min"] <= vn <= var_rank["max"]):
            fails.append(
                f"L2 {tag}: var rank {vn} not in "
                f"[{var_rank['min']},{var_rank['max']}]")

        # ---- L3 source_constraints 交叉验证 ----
        # accum/linear/grad sync_with var
        for name in ("accum", "linear", "grad"):
            if inp[name]["shape"] != inp["var"]["shape"]:
                fails.append(f"L3 {tag}: {name} not synced shape with var")
            if inp[name]["dtype"] != inp["var"]["dtype"]:
                fails.append(f"L3 {tag}: {name} not synced dtype with var")
        # lr/l1/l2/lr_power 标量约束
        for name in ("lr", "l1", "l2", "lr_power"):
            s = inp[name]["shape"]
            if len(s) > 1 or math.prod(s) != 1:
                fails.append(f"L3 {tag}: {name} shape {s} violates scalar constraint")
        # 输出 var same_as_input
        if out["var"]["shape"] != inp["var"]["shape"]:
            fails.append(f"L3 {tag}: out var shape != in var shape")

    # ---- L4 NPU e2e ----
    l4_status = "SKIP"
    try:
        import torch  # noqa: F401
        import torch_npu  # noqa: F401
        if not torch.npu.is_available():
            raise RuntimeError("npu not available")
        # 路线 B 无 aclnn/op_api/torch 暴露，无法通过 torch 直接调用算子
        l4_status = "SKIP (route B: no torch exposure)"
    except Exception:
        l4_status = "SKIP (NPU/torch unavailable)"

    print(f"L4 NPU e2e: {l4_status}")
    print(f"Sampled {len(sample)} cases; {len(warns)} warnings, {len(fails)} fails")
    for w in warns:
        print("  WARN " + w)
    for f in fails:
        print("  FAIL " + f)

    if fails:
        print("RESULT: FAIL")
        sys.exit(1)
    print("RESULT: PASS")
    sys.exit(0)


if __name__ == "__main__":
    main()
