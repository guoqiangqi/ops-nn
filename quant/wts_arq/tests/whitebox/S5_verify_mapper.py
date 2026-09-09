"""S5_verify_mapper.py — wts_arq mapper 4 层验证（L1 字段级 / L2 operator_model / L3 source_constraints / L4 NPU e2e）

0 fail -> PASS (exit 0)；>=1 fail -> FAIL (exit 1)。
采样：10 random cases（seed=42），<=20 时全量。
"""
import json
import math
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from S5_case_mapper import map_case, validate_config, SHAPE_SIZE_LIMIT

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
CASES_FILE = os.path.join(OUT_DIR, "S2P2_cases.json")
MODEL_FILE = os.path.join(OUT_DIR, "S2P1_operator_model.json")

results = {"pass": 0, "fail": 0, "warn": 0, "skip": 0}


def report(level, name, status, msg=""):
    results[status] += 1
    print(f"[{status.upper():4s}] {level} {name}: {msg}")


def sample_cases(cases, n=10):
    if len(cases) <= 20:
        return cases
    return random.Random(42).sample(cases, n)


# === L1：字段级动态校验 ===
def verify_l1(cases):
    for case in cases:
        cfg = map_case(case, random.Random(42))
        errs = validate_config(cfg, case)
        if errs:
            report("L1", f"validate {case.get('_group')}", "fail", "; ".join(errs))
        else:
            report("L1", f"validate {case.get('_group')} shapeLen={case.get('shapeLen')}", "pass")


# === L2：operator_model 交叉验证 ===
def verify_l2(cases, model):
    model_out_names = [o["name"] for o in model["outputs"]]
    dtype_values = None
    rank_lo, rank_hi = 0, 8
    for inp in model["inputs"]:
        if inp["name"] == "w":
            dtype_values = inp["dtype"]["values"]
            rank_lo, rank_hi = inp["rank"]["min"], inp["rank"]["max"]
    for case in cases:
        cfg = map_case(case, random.Random(42))
        t = cfg["tensors"]
        errs = []
        if list(t["outputs"].keys()) != model_out_names:
            errs.append(f"outputs keys {list(t['outputs'].keys())} != {model_out_names}")
        w = t["inputs"]["w"]
        if w["dtype"] not in dtype_values:
            errs.append(f"w dtype {w['dtype']} not in {dtype_values}")
        if not (rank_lo <= len(w["shape"]) <= rank_hi):
            errs.append(f"w rank {len(w['shape'])} not in [{rank_lo},{rank_hi}]")
        # w_min/w_max dtype/rank 与 w 一致（operator_model sync_with）
        for name in ("w_min", "w_max"):
            if t["inputs"][name]["dtype"] != w["dtype"]:
                errs.append(f"{name} dtype != w dtype (sync_with violated)")
            if len(t["inputs"][name]["shape"]) != len(w["shape"]):
                errs.append(f"{name} rank != w rank (sync_with violated)")
        if errs:
            report("L2", f"model-cross {case.get('_group')}", "fail", "; ".join(errs))
        else:
            report("L2", f"model-cross {case.get('_group')}", "pass")


# === L3：source_constraints 交叉验证 ===
def verify_l3(cases, model):
    # operator_model shape.constraints 中的语义约束（fail 级）；Format ND 为 API 限制（warn 级）
    for case in cases:
        cfg = map_case(case, random.Random(42))
        t = cfg["tensors"]
        w = t["inputs"]["w"]
        errs = []
        # "rank <= 8"
        if len(w["shape"]) > 8:
            errs.append("rank > 8")
        # "总元素数 <= 2^31"
        numel = math.prod(w["shape"]) if w["shape"] else 1
        if numel > SHAPE_SIZE_LIMIT:
            errs.append("w numel > 2^31")
        # "shape(w_min) == shape(w_max)"
        if tuple(t["inputs"]["w_min"]["shape"]) != tuple(t["inputs"]["w_max"]["shape"]):
            errs.append("w_min shape != w_max shape")
        # "每个维度 == 1 或 == w 对应维度"
        for d, (md, wd) in enumerate(zip(t["inputs"]["w_min"]["shape"], w["shape"])):
            if md != wd and md != 1:
                errs.append(f"w_min dim {d} violates restricted broadcast")
        # 空 tensor 支持性：dim==0 时 numel==0 合法（构造层面不报错即可）
        if errs:
            report("L3", f"constraints {case.get('_group')}", "fail", "; ".join(errs))
        else:
            report("L3", f"constraints {case.get('_group')}", "pass")
    report("L3", "Format ND-only", "warn", "format 为 API 层限制，mapper 无 format 字段，由下游 TTK 固定 ND")


# === L4：NPU e2e ===
def verify_l4(cases):
    # wts_arq 为 GEIR-only 算子，无 aclnn/torch 用户态 API，无法在 mapper 层做 e2e 调用
    report("L4", "npu-e2e", "skip", "GEIR-only 算子无 aclnn API；e2e 由 Step 6 pytest/TTK 在图模式执行")


def main():
    with open(CASES_FILE) as f:
        cases = json.load(f)
    with open(MODEL_FILE) as f:
        model = json.load(f)
    sampled = sample_cases(cases)
    print(f"verifying {len(sampled)} / {len(cases)} cases")
    verify_l1(sampled)
    verify_l2(sampled, model)
    verify_l3(sampled, model)
    verify_l4(sampled)
    print(f"\nsummary: pass={results['pass']} fail={results['fail']} warn={results['warn']} skip={results['skip']}")
    if results["fail"] > 0:
        print("FAIL")
        sys.exit(1)
    print("PASS")
    sys.exit(0)


if __name__ == "__main__":
    main()
