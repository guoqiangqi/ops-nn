"""S5_verify_mapper.py — dynamic_quant_update_scatter mapper 4 层验证

L1 validate_config / L2 operator_model 交叉 / L3 source_constraints 交叉 / L4 NPU e2e。
0 fail -> PASS。
"""
import json
import math
import os
import random
import sys

from S5_case_mapper import compute_indices_value_domain, load_mapped_configs, map_case, validate_config

HERE = os.path.dirname(os.path.abspath(__file__))
SAMPLE_N = 10


def _load(name):
    with open(os.path.join(HERE, name)) as f:
        return json.load(f)


def _sample(cases):
    if len(cases) <= 20:
        return list(cases)
    return random.Random(42).sample(cases, SAMPLE_N)


def layer1(pairs):
    fails = []
    for case, cfg in pairs:
        for e in validate_config(cfg, case):
            fails.append(f"[L1][{cfg['id']}] {e}")
    return fails


def layer2(pairs, model):
    """operator_model 交叉验证：outputs key、dtype 合法值、rank 范围。"""
    fails = []
    out_keys = {o["name"] for o in model["outputs"]}
    dtype_values, rank_range = {}, {}
    for inp in model["inputs"]:
        if "values" in inp["dtype"]:
            dtype_values[inp["name"]] = set(inp["dtype"]["values"])
        r = inp["rank"]
        if "min" in r:
            rank_range[inp["name"]] = (r["min"], r["max"])

    for _, cfg in pairs:
        t = cfg["tensors"]
        if set(t["outputs"].keys()) != out_keys:
            fails.append(f"[L2][{cfg['id']}] outputs keys {sorted(t['outputs'])} != {sorted(out_keys)}")
        for name, spec in t["inputs"].items():
            if spec is None:
                continue
            if name in dtype_values and spec["dtype"] not in dtype_values[name]:
                fails.append(f"[L2][{cfg['id']}] {name} dtype {spec['dtype']} not in {sorted(dtype_values[name])}")
            if name in rank_range:
                lo, hi = rank_range[name]
                if not (lo <= len(spec["shape"]) <= hi):
                    fails.append(f"[L2][{cfg['id']}] {name} ndim {len(spec['shape'])} outside [{lo}, {hi}]")
        # sync_with dtype/rank
        if t["inputs"]["smooth_scales"] is not None:
            if t["inputs"]["smooth_scales"]["dtype"] != t["inputs"]["updates"]["dtype"]:
                fails.append(f"[L2][{cfg['id']}] smooth_scales dtype does not sync with updates")
        for n in ("var_scale", "updates"):
            if len(t["inputs"][n]["shape"]) != len(t["inputs"]["var"]["shape"]):
                fails.append(f"[L2][{cfg['id']}] {n} rank does not sync with var")
    return fails


def layer3(pairs):
    """source_constraints 交叉验证（operator_model.shape.constraints 的语义复核）。"""
    fails = []
    for _, cfg in pairs:
        t = cfg["tensors"]["inputs"]
        cid = cfg["id"]
        var_s, vs_s = tuple(t["var"]["shape"]), tuple(t["var_scale"]["shape"])
        idx_s, upd_s = tuple(t["indices"]["shape"]), tuple(t["updates"]["shape"])
        rank = len(var_s)
        a = cfg["params"]["axis"]
        axis = a + rank if a < 0 else a

        # var: rank >= 3 且 0 < axis < rank-1
        if rank < 3 or not (0 < axis < rank - 1):
            fails.append(f"[L3][{cid}] rank {rank} / axis {axis} violates the inner-axis constraint")
        # var4d.tail % 32 == 0
        if math.prod(var_s[axis + 1:]) % 32 != 0:
            fails.append(f"[L3][{cid}] merged int8 tail is not 32-byte aligned")
        # var4d.batch >= updates4d.batch, var4d.axis >= updates4d.axis
        if var_s[0] < upd_s[0] or var_s[axis] < upd_s[axis]:
            fails.append(f"[L3][{cid}] var4d batch/axis smaller than updates4d")
        # varElements % updates.shape[-1] == 0, varScaleElements == varElements / lastDim
        last = upd_s[-1]
        if math.prod(var_s) % last != 0 or math.prod(vs_s) != math.prod(var_s) // last:
            fails.append(f"[L3][{cid}] var_scale does not hold exactly one scale per quantized row")
        # var_scale.shape[-1] == 1 且前 rank-1 维与 var 一致
        if vs_s[-1] != 1 or vs_s[:-1] != var_s[:-1]:
            fails.append(f"[L3][{cid}] var_scale shape violates the tiling constraint")
        # indices: rank 1/2, rank2 末维 2, dim0 == updates4d.batch
        if len(idx_s) not in (1, 2) or (len(idx_s) == 2 and idx_s[1] != 2) or idx_s[0] != upd_s[0]:
            fails.append(f"[L3][{cid}] indices shape {idx_s} violates the tiling constraint")
        # 控制量值域：per-case、非负、不越界
        vd = t["indices"].get("_value_domain")
        expected = compute_indices_value_domain(len(idx_s), var_s[0], var_s[axis], upd_s[axis])
        if vd != expected:
            fails.append(f"[L3][{cid}] indices _value_domain {vd} is not the per-case domain {expected}")
        # 非空 tensor
        for n, s in (("var", var_s), ("var_scale", vs_s), ("indices", idx_s), ("updates", upd_s)):
            if any(d <= 0 for d in s):
                fails.append(f"[L3][{cid}] {n} is an empty tensor, which tiling rejects")
        # smooth_scales
        ss = t["smooth_scales"]
        if ss is not None and (len(ss["shape"]) != 1 or ss["shape"][0] != last):
            fails.append(f"[L3][{cid}] smooth_scales must be rank-1 with length {last}")
    return fails


def layer4(pairs):
    """NPU e2e。无 NPU 时 SKIP。"""
    try:
        import torch  # noqa: F401
        import torch_npu  # noqa: F401
    except ImportError:
        print("[L4] SKIP: torch_npu is unavailable")
        return []
    print("[L4] SKIP: dynamic_quant_update_scatter exposes no aclnn/torch_npu API "
          "(operator_model.torch_npu_api_exposure is null); e2e shape checking is left to TTK")
    return []


def main():
    cases = _load("S2P2_cases.json")
    mapped = load_mapped_configs(os.path.join(HERE, "S2P2_cases.json"))
    pairs = list(zip(cases, mapped))
    pairs = _sample(pairs)
    model = _load("S2P1_operator_model.json")

    fails = layer1(pairs) + layer2(pairs, model) + layer3(pairs) + layer4(pairs)
    for f in fails:
        print(f)
    print(f"\nVerified {len(pairs)} sampled cases: {len(fails)} failures")
    print("PASS" if not fails else "FAIL")
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
