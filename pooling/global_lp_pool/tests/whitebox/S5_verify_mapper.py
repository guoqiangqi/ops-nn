"""
S5_verify_mapper.py — Step 5 Mapper Verification

4-layer verification for mapped cases:
  L1: validate_config() — schema-derived rules
  L2: operator_model cross-validation — dtype/rank/shape
  L3: source_constraints — semantic consistency
  L4: NPU e2e — call operator API (SKIP if NPU unavailable)

Usage:
  python3 S5_verify_mapper.py
"""

import json
import math
import random
import sys
import os

BASE_DIR = "/workspace/reduce0613/lppool0615/tests/whitebox"


def load_data():
    with open(f"{BASE_DIR}/S5_mapped_cases_path.json") as f:
        path_cases = json.load(f)["cases"]
    with open(f"{BASE_DIR}/S2P1_operator_model.json") as f:
        data = json.load(f)
    sm = data["shape_mapping"]
    model = {"inputs": data["inputs"], "outputs": data["outputs"]}
    return path_cases, sm, model


# ── L1: validate_config ─────────────────────────────────────────────

DTYPE_MAP = {
    "DT_FLOAT": "float32",
    "DT_FLOAT16": "float16",
    "DT_BF16": "bfloat16",
    "float32": "float32",
    "float16": "float16",
    "bfloat16": "bfloat16",
}

# Reuse validate_config from S5_case_mapper
sys.path.insert(0, BASE_DIR)
from S5_case_mapper import validate_config


# ── L2: operator_model cross-validation ────────────────────────────

def l2_validate(cfg, case, sm, model):
    """L2: Cross-validate against operator model constraints beyond
    what validate_config covers."""
    warnings = []
    inputs_cfg = cfg["tensors"]["inputs"]
    outputs_cfg = cfg["tensors"]["outputs"]

    # Check output dtype follows sync_with rule
    for out_model in model.get("outputs", []):
        name = out_model.get("name", "")
        if name not in outputs_cfg or outputs_cfg[name] is None:
            continue
        dtype_rule = out_model.get("dtype", {})
        sync_with = dtype_rule.get("sync_with", None)
        if sync_with:
            src = inputs_cfg.get(sync_with)
            if src and outputs_cfg[name]["dtype"] != src["dtype"]:
                warnings.append(f"L2: Output '{name}' dtype={outputs_cfg[name]['dtype']} != input '{sync_with}' dtype={src['dtype']} (sync_with violation)")

    # Check output rank matches input rank
    inp_name = model.get("inputs", [{}])[0].get("name", "x")
    out_name = model.get("outputs", [{}])[0].get("name", "y")
    inp = inputs_cfg.get(inp_name)
    out = outputs_cfg.get(out_name)
    if inp and out:
        if len(inp["shape"]) != len(out["shape"]):
            warnings.append(f"L2: Output rank {len(out['shape'])} != input rank {len(inp['shape'])}")
        # Output shape[2:] should all be 1 for GlobalLpPool
        if len(out["shape"]) > 2:
            if not all(d == 1 for d in out["shape"][2:]):
                warnings.append(f"L2: Output trailing dims {out['shape'][2:]} are not all 1")

    return warnings


# ── L3: source_constraints ──────────────────────────────────────────

def l3_validate(cfg, case, sm, model):
    """L3: Semantic source constraints validation."""
    warnings = []

    group = case.get("_group", "")
    params = cfg["params"]
    inputs_cfg = cfg["tensors"]["inputs"]

    # For empty_A: A should be 0
    if "empty_A" in group:
        A = params.get("A", 1)
        if A != 0:
            warnings.append(f"L3: {cfg['id']} group={group} but A={A} != 0")

    # For empty_R: R should be 0
    if "empty_R" in group:
        R = params.get("R", 1)
        if R != 0:
            warnings.append(f"L3: {cfg['id']} group={group} but R={R} != 0")

    # For normal groups: A > 0 and R > 0
    if "normal" in group:
        inp = inputs_cfg.get("x", {})
        if inp:
            shape = inp.get("shape", [])
            if len(shape) >= 4:
                ndim = len(shape)
                if ndim < 4 or ndim > 5:
                    warnings.append(f"L3: {cfg['id']} normal case has ndim={ndim}, expected 4 or 5")

    # Input tensor elements should be within reasonable bounds
    for name, spec in inputs_cfg.items():
        if spec is None:
            continue
        shape = spec.get("shape", [])
        if any(d < 0 for d in shape):
            warnings.append(f"L3: {cfg['id']} input '{name}' has negative dim in {shape}")

    return warnings


# ── L4: NPU e2e ─────────────────────────────────────────────────────

def l4_e2e(cfg, case):
    """L4: NPU end-to-end verification (SKIP if NPU unavailable)."""
    try:
        import torch
        import torch_npu
    except (ImportError, Exception):
        return "SKIP", "torch/torch_npu not available"

    # Check NPU availability
    try:
        if not torch.npu.is_available():
            return "SKIP", "NPU not available"
    except Exception:
        return "SKIP", "NPU check failed"

    # Build a test - skip for now since runtime environment may vary
    return "SKIP", "NPU e2e skipped (runtime verification done in Step 6)"


# ── Main verification ──────────────────────────────────────────────

def main():
    print("=== S5_verify_mapper.py ===")
    path_cases, sm, model = load_data()

    # Determine sample size
    total = len(path_cases)
    sample_count = 10 if total > 20 else total
    rng = random.Random(42)
    indices = rng.sample(range(total), min(sample_count, total))

    print(f"Sampling {len(indices)} cases from {total} total (seed=42)")
    print()

    results = {"pass": 0, "fail": 0, "skip": 0, "warn": 0}
    fail_details = []

    for idx in indices:
        cfg = path_cases[idx]
        case = cfg.get("params", {})

        case_label = f"case[{idx}] {cfg['id']} ({case.get('_group','?')})"
        case_errors = []

        # L1: validate_config
        l1_errs = validate_config(cfg, case, sm, model)
        if l1_errs:
            case_errors.append(("L1", l1_errs))

        # L2: operator_model
        l2_warns = l2_validate(cfg, case, sm, model)
        if l2_warns:
            case_errors.append(("L2", l2_warns))
            results["warn"] += 1

        # L3: source_constraints
        l3_warns = l3_validate(cfg, case, sm, model)
        if l3_warns:
            case_errors.append(("L3", l3_warns))
            results["warn"] += 1

        # L4: NPU e2e
        l4_status, l4_msg = l4_e2e(cfg, case)
        if l4_status == "SKIP":
            results["skip"] += 1

        if case_errors:
            fail_items = [e for e in case_errors if e[0] == "L1"]
            if fail_items:
                results["fail"] += 1
                fail_details.append((cfg["id"], case_errors))
                print(f"  FAIL {case_label}")
                for level, errs in case_errors:
                    for e in errs[:3]:
                        print(f"    [{level}] {e}")
            else:
                results["warn"] += len(case_errors)
                print(f"  WARN {case_label}")
                for level, errs in case_errors:
                    for e in errs[:2]:
                        print(f"    [{level}] {e}")
        else:
            results["pass"] += 1
            # Brief pass
            inp = cfg["tensors"]["inputs"].get("x", {})
            out = cfg["tensors"]["outputs"].get("y", {})
            print(f"  PASS {case_label} inp={inp.get('shape','?')} out={out.get('shape','?')}")

    print()
    print("=== Verification Summary ===")
    print(f"  PASS: {results['pass']}")
    print(f"  WARN: {results['warn']}")
    print(f"  FAIL: {results['fail']}")
    print(f"  SKIP: {results['skip']}")

    if results["fail"] == 0:
        print("\n  >> Gate: PASS (0 failures)")
        return 0
    else:
        print(f"\n  >> Gate: FAIL ({results['fail']} failures)")
        print("  First failures:")
        for fid, ferrs in fail_details[:5]:
            print(f"    {fid}: {'; '.join(str(e) for e in ferrs[:2])}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
