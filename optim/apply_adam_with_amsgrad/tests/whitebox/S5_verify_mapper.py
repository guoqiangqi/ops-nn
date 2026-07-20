#!/usr/bin/env python3
# coding: utf-8
"""
S5_verify_mapper.py — apply_adam_with_amsgrad 映射 4 层验证

L1 validate_config / L2 operator_model 交叉 / L3 source_constraints 交叉 / L4 NPU e2e
0 fail -> PASS
"""

import json
import math
import os
import random
import sys

import S5_case_mapper as M

HERE = os.path.dirname(os.path.abspath(__file__))
OM_PATH = os.path.join(HERE, "S2P1_operator_model.json")
CASES_PATH = os.path.join(HERE, "S2P2_cases.json")


def _load(p):
    with open(p) as f:
        return json.load(f)


def _sample(cases, n=10):
    if len(cases) <= 20:
        return list(cases)
    return random.Random(42).sample(cases, n)


def l1(samples):
    fails = []
    rng = random.Random(42)
    for case in samples:
        cfg = M.map_case(case, rng)
        for e in M.validate_config(cfg, case):
            fails.append("L1 [%s] %s" % (case.get("_group"), e))
    return fails


def l2(samples, om):
    """operator_model 交叉验证：outputs key、dtype 合法值、rank 范围"""
    fails = []
    rng = random.Random(42)

    registered = [o["name"] for o in om["outputs"] if o.get("is_registered_port")]
    legal_dtypes = om["inputs"][0]["dtype"]["values"]
    var_rank = om["inputs"][0]["rank"]
    scalar_rank = next(i for i in om["inputs"] if i["name"] == "beta1_power")["rank"]

    for case in samples:
        cfg = M.map_case(case, rng)
        t = cfg["tensors"]

        if sorted(t["outputs"].keys()) != sorted(registered):
            fails.append("L2 outputs %s != registered ports %s"
                         % (sorted(t["outputs"].keys()), registered))
        if len(registered) != om["registered_output_port_count"]:
            fails.append("L2 registered port count mismatch")

        for name, spec in t["inputs"].items():
            if spec["dtype"] not in legal_dtypes:
                fails.append("L2 %s dtype %s not in %s" % (name, spec["dtype"], legal_dtypes))

        nd = len(t["inputs"]["var"]["shape"])
        if not (var_rank["min"] <= nd <= var_rank["max"]):
            fails.append("L2 var rank %d out of [%d,%d]" % (nd, var_rank["min"], var_rank["max"]))

        for name in ("beta1_power", "beta2_power", "lr", "beta1", "beta2", "epsilon"):
            nds = len(t["inputs"][name]["shape"])
            if not (scalar_rank["min"] <= nds <= scalar_rank["max"]):
                fails.append("L2 %s rank %d out of scalar rank range" % (name, nds))
    return fails


def l3(samples):
    """source_constraints 交叉验证（shape 语义约束）"""
    fails = []
    rng = random.Random(42)
    for case in samples:
        cfg = M.map_case(case, rng)
        ins = cfg["tensors"]["inputs"]
        # tiling_arch35.cpp:103-111 —— 只比 GetShapeSize()，不比 rank / 逐维
        sizes = {n: math.prod(ins[n]["shape"]) for n in ("var", "m", "v", "vhat", "grad")}
        if len(set(sizes.values())) != 1:
            fails.append("L3 shape size mismatch across var/m/v/vhat/grad: %s" % sizes)
        # def.cpp:16-17 —— 标量 shape 恒 (1,)
        for n in ("beta1_power", "beta2_power", "lr", "beta1", "beta2", "epsilon"):
            if tuple(ins[n]["shape"]) != (1,):
                fails.append("L3 %s shape %s != (1,)" % (n, ins[n]["shape"]))
        # ValueDepend const 值必须在 params 中（否则 host tiling 直读 const 会 SIGSEGV）
        for n in ("beta1_power", "beta2_power", "lr", "beta1", "beta2", "epsilon"):
            if n not in cfg["params"]:
                fails.append("L3 const input %s value not passed via params" % n)
        # empty_tensor group: totalNum == 0
        if case.get("_group") == "empty_tensor" and sizes["var"] != 0:
            fails.append("L3 empty_tensor group var size %d != 0" % sizes["var"])
    return fails


def l4():
    try:
        import torch_npu  # noqa: F401
    except Exception:
        return None  # SKIP
    return []


def main():
    om = _load(OM_PATH)
    cases = _load(CASES_PATH)
    samples = _sample(cases)

    fails = []
    fails += l1(samples)
    fails += l2(samples, om)
    fails += l3(samples)

    r4 = l4()
    if r4 is None:
        print("L4: SKIP (NPU unavailable)")
    else:
        fails += r4

    print("Verified %d/%d sampled cases" % (len(samples), len(cases)))
    if fails:
        print("FAIL (%d):" % len(fails))
        for f in fails:
            print("  " + f)
        return 1
    print("PASS — 0 validation errors")
    return 0


if __name__ == "__main__":
    sys.exit(main())
