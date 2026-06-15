#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""S5 Case Mapper for operator apply_ftrl (OpType ApplyFtrl).

Maps abstract parameter combinations (S2P2_cases.json) into concrete tensor
construction configs (shape + dtype), driven entirely by the shape_mapping
section of S2P1_operator_model.json. Pure-computation module: no torch / NPU
dependency, no hardcoded shape logic.

Run:
    python3 S5_case_mapper.py
Produces:
    S5_mapped_cases_path.json   {"cases": [...]}
"""
import os
import json
import math
import heapq
import random

_HERE = os.path.dirname(os.path.abspath(__file__))
_MODEL_FILE = os.path.join(_HERE, "S2P1_operator_model.json")
_CASES_FILE = os.path.join(_HERE, "S2P2_cases.json")
_OUT_FILE = os.path.join(_HERE, "S5_mapped_cases_path.json")


# ---------------------------------------------------------------------------
# schema loading (runtime, never hardcoded)
# ---------------------------------------------------------------------------
def load_schema(model_file=_MODEL_FILE):
    with open(model_file, encoding="utf-8") as f:
        _data = json.load(f)
    sm = _data["shape_mapping"]
    model = {"inputs": _data["inputs"], "outputs": _data["outputs"]}
    # shape_mapping.outputs keys must match operator_model.outputs names.
    model_out_names = [o["name"] for o in model["outputs"]]
    for k in list(sm.get("outputs", {}).keys()):
        if k not in model_out_names:
            # operator_model is authoritative; drop stray keys.
            sm["outputs"].pop(k, None)
    return sm, model


# ---------------------------------------------------------------------------
# decomposition helpers
# ---------------------------------------------------------------------------
def _prime_factors(n):
    """Return the prime factor list of n (e.g. 49 -> [7, 7])."""
    n = int(n)
    factors = []
    d = 2
    while d * d <= n:
        while n % d == 0:
            factors.append(d)
            n //= d
        d += 1
    if n > 1:
        factors.append(n)
    return factors


def _balanced_decompose(num, parts):
    """Decompose num into `parts` integer factors with product == num,
    factors as balanced as possible. Factors may be 1, never 0."""
    num = int(num)
    parts = int(parts)
    if parts <= 0:
        raise ValueError("parts must be > 0 (use () for parts==0 upstream)")
    if num == 0:
        # 0 cannot be a non-zero product; caller (empty tensor) handles 0.
        result = [1] * parts
        result[-1] = 0
        return tuple(result)
    primes = sorted(_prime_factors(num), reverse=True)
    buckets = [1] * parts
    # min-heap of (value, index)
    heap = [(1, i) for i in range(parts)]
    heapq.heapify(heap)
    for p in primes:
        val, idx = heapq.heappop(heap)
        val *= p
        buckets[idx] = val
        heapq.heappush(heap, (val, idx))
    assert math.prod(buckets) == num, (buckets, num)
    return tuple(buckets)


def _balanced_decompose_nontrivial(num, parts):
    """Like _balanced_decompose but tries to keep every factor > 1.
    Falls back to a result containing 1s when prime count < parts."""
    num = int(num)
    parts = int(parts)
    primes = sorted(_prime_factors(num), reverse=True)
    if len(primes) < parts:
        # cannot make all > 1; degrade to padded result.
        result = [1] * parts
        for i, p in enumerate(primes):
            result[parts - len(primes) + i] = p
        return tuple(result)
    return _balanced_decompose(num, parts)


# ---------------------------------------------------------------------------
# param resolution
# ---------------------------------------------------------------------------
def _resolve_param(case, param_name, shape_params):
    """case[param] > group_defaults[group] > default."""
    if param_name in case:
        return case[param_name]
    sp = shape_params.get(param_name, {})
    grp = case.get("_group")
    gd = sp.get("group_defaults", {})
    if grp in gd:
        return gd[grp]
    return sp.get("default")


def _sample_attr(case, name, spec, rng):
    if spec.get("param") in case:
        return case[spec["param"]]
    if name in case:
        return case[name]
    sampling = spec.get("sampling")
    if sampling:
        strategy = sampling.get("strategy")
        if strategy == "log_uniform":
            lo, hi = sampling["range"]
            return 10 ** rng.uniform(math.log10(lo), math.log10(hi))
        if strategy == "uniform":
            lo, hi = sampling["range"]
            return rng.uniform(lo, hi)
        if strategy == "choice":
            return rng.choice(sampling["values"])
        if strategy == "default":
            return spec.get("default", 0)
    return spec.get("default")


# ---------------------------------------------------------------------------
# dtype resolution per rule
# ---------------------------------------------------------------------------
def _dtype_for_input(name, spec, dtype_str, dtypes):
    rule = spec.get("rule")
    if rule == "decompose":
        return dtype_str
    if rule == "sync_with":
        tgt = spec["sync_with"]
        return dtypes.get(tgt, dtype_str)
    if rule == "fixed":
        return spec.get("dtype", dtype_str)
    if rule == "optional":
        return dtype_str
    return dtype_str


# ---------------------------------------------------------------------------
# core mapping
# ---------------------------------------------------------------------------
def map_case(case, rng, sm, model):
    dtype_param = sm["dtype"]["param"]
    dtype_str = case[dtype_param]
    shape_params = sm["shape_params"]

    # 1. attrs (sampled / injected)
    attrs = {}
    for aname, aspec in sm.get("attrs", {}).items():
        v = _sample_attr(case, aname, aspec, rng)
        if v is not None:
            attrs[aname] = v

    # 2. resolved shape params (carried into params)
    resolved_shape_params = {}
    for pname in shape_params:
        v = _resolve_param(case, pname, shape_params)
        if v is not None:
            resolved_shape_params[pname] = v

    in_specs = sm["inputs"]

    # 3. determine ndim for the main decompose tensor.
    base_lo, base_hi = sm["ndim"]["range"]

    # locate main decompose tensor (the one with decompose.leading)
    main_name = None
    for name, spec in in_specs.items():
        if spec.get("rule") == "decompose" and "leading" in spec.get("decompose", {}):
            main_name = name
            break

    ndims = {}
    if main_name is not None:
        spec = in_specs[main_name]
        dec = spec["decompose"]
        trailing = dec.get("trailing", [])
        product = _resolve_param(case, dec["leading"]["param"], shape_params)
        lo = base_lo
        hi = base_hi
        # leading present & product > 1 needs at least len(trailing)+1 dims.
        if product is not None and product > 1:
            lo = max(lo, len(trailing) + 1)
        # empty tensor (product == 0) needs at least one dim to carry the 0.
        if product == 0:
            lo = max(lo, len(trailing) + 1)
        if lo > hi:
            lo = hi
        ndims[main_name] = rng.choice(range(lo, hi + 1))

    # 4. build inputs
    inputs = {}
    dtypes = {}  # resolved dtype per input (for sync_with chaining)

    # First pass: decompose / fixed (independent of other tensors)
    for name, spec in in_specs.items():
        rule = spec.get("rule")
        if rule == "decompose":
            dec = spec["decompose"]
            trailing = dec.get("trailing", [])
            trailing_shape = tuple(_resolve_param(case, t, shape_params) for t in trailing)
            ndim = ndims[name]
            if "leading" in dec:
                product = _resolve_param(case, dec["leading"]["param"], shape_params)
                parts_expr = dec.get("parts_expr", "ndim")
                leading_dims_count = int(eval(  # noqa: S307 - controlled local scope
                    parts_expr, {"__builtins__": {}},
                    {"ndim": ndim, "trailing": trailing_shape, "len": len},
                ))
                if leading_dims_count == 0:
                    leading_shape = ()
                else:
                    if product == 0:
                        leading_shape = _balanced_decompose(0, leading_dims_count)
                    else:
                        leading_shape = _balanced_decompose(product, leading_dims_count)
            else:
                leading_shape = ()
            shape = list(leading_shape) + list(trailing_shape)
            dt = _dtype_for_input(name, spec, dtype_str, dtypes)
            dtypes[name] = dt
            inputs[name] = {"shape": [int(x) for x in shape], "dtype": dt}
        elif rule == "fixed":
            shape = list(spec.get("shape", []))
            dt = _dtype_for_input(name, spec, dtype_str, dtypes)
            dtypes[name] = dt
            inputs[name] = {"shape": [int(x) for x in shape], "dtype": dt}
        elif rule == "optional":
            cond_param = spec.get("param")
            present = bool(case.get(cond_param)) if cond_param else False
            if present:
                shape = list(spec.get("shape", []))
                dt = _dtype_for_input(name, spec, dtype_str, dtypes)
                dtypes[name] = dt
                inputs[name] = {"shape": [int(x) for x in shape], "dtype": dt}
            else:
                inputs[name] = None

    # Second pass: sync_with (depends on already-built tensors)
    for name, spec in in_specs.items():
        if spec.get("rule") != "sync_with":
            continue
        tgt = spec["sync_with"]
        tgt_cfg = inputs[tgt]
        dt = _dtype_for_input(name, spec, dtype_str, dtypes)
        dtypes[name] = dt
        inputs[name] = {"shape": list(tgt_cfg["shape"]), "dtype": dt}

    # 5. build outputs
    outputs = {}
    for name, spec in sm.get("outputs", {}).items():
        rule = spec.get("rule")
        if rule == "same_as":
            tgt = spec["same_as"]
            ref = inputs.get(tgt)
            if ref is None:
                outputs[name] = None
                continue
            dt = spec.get("dtype_override", dtypes.get(tgt, dtype_str))
            outputs[name] = {"shape": list(ref["shape"]), "dtype": dt}
        elif rule == "fixed":
            outputs[name] = {
                "shape": [int(x) for x in spec.get("shape", [])],
                "dtype": spec.get("dtype", dtype_str),
            }
        elif rule == "derived":
            # not used by apply_ftrl; minimal AST-free fallback
            outputs[name] = None

    return {
        "params": {**case, **resolved_shape_params, **attrs},
        "tensors": {"inputs": inputs, "outputs": outputs},
    }


# ---------------------------------------------------------------------------
# validation
# ---------------------------------------------------------------------------
def validate_config(cfg, case, sm, model):
    errors = []
    in_models = {m["name"]: m for m in model["inputs"]}
    out_models = {m["name"]: m for m in model["outputs"]}
    inputs = cfg["tensors"]["inputs"]
    outputs = cfg["tensors"]["outputs"]

    # input dtype membership + rank range
    top_values = None
    for m in model["inputs"]:
        if "values" in m.get("dtype", {}):
            top_values = m["dtype"]["values"]
            break
    for name, c in inputs.items():
        if c is None:
            continue
        mm = in_models.get(name, {})
        dv = mm.get("dtype", {})
        allowed = dv.get("values")
        if allowed is None and "sync_with" in dv and top_values is not None:
            allowed = top_values
        if allowed is not None and c["dtype"] not in allowed:
            errors.append(f"input {name} dtype {c['dtype']} not in {allowed}")
        rk = mm.get("rank", {})
        if "min" in rk and len(c["shape"]) < rk["min"]:
            errors.append(f"input {name} ndim {len(c['shape'])} < min {rk['min']}")
        if "max" in rk and len(c["shape"]) > rk["max"]:
            errors.append(f"input {name} ndim {len(c['shape'])} > max {rk['max']}")

    # align_trailing_with constraints
    for name, spec in sm["inputs"].items():
        atw = spec.get("align_trailing_with") or spec.get("decompose", {}).get("align_trailing_with")
        if atw and inputs.get(name) and inputs.get(atw):
            src = inputs[name]["shape"]
            tgt = inputs[atw]["shape"]
            if len(src) > len(tgt):
                errors.append(f"{name} ndim > {atw} ndim")
            elif src != tgt[-len(src):] if src else False:
                errors.append(f"{name} trailing not aligned with {atw}")

    # sync_with shape equality (apply_ftrl: var/accum/linear/grad identical)
    for name, spec in sm["inputs"].items():
        if spec.get("rule") == "sync_with":
            tgt = spec["sync_with"]
            if inputs.get(name) and inputs.get(tgt):
                if inputs[name]["shape"] != inputs[tgt]["shape"]:
                    errors.append(f"sync_with shape mismatch {name} vs {tgt}")
                if inputs[name]["dtype"] != inputs[tgt]["dtype"]:
                    errors.append(f"sync_with dtype mismatch {name} vs {tgt}")

    # output dtype fixed check
    for name, c in outputs.items():
        if c is None:
            continue
        om = out_models.get(name, {})
        fixed = om.get("dtype", {}).get("fixed")
        if fixed is not None and c["dtype"] != fixed:
            errors.append(f"output {name} dtype {c['dtype']} != fixed {fixed}")

    # decompose product invariant (leading product matches var_totalElements)
    for name, spec in sm["inputs"].items():
        if spec.get("rule") == "decompose" and "leading" in spec.get("decompose", {}):
            if inputs.get(name) is None:
                continue
            product = _resolve_param(case, spec["decompose"]["leading"]["param"], sm["shape_params"])
            shp = inputs[name]["shape"]
            prod = math.prod(shp) if shp else 1
            expected = product if product is not None else 1
            if expected == 0:
                if prod != 0:
                    errors.append(f"{name} expected 0 elements, got {prod}")
            else:
                if prod != expected:
                    errors.append(f"{name} product {prod} != var_totalElements {expected}")
    return errors


# ---------------------------------------------------------------------------
# batch driver
# ---------------------------------------------------------------------------
def load_mapped_configs(cases_file=_CASES_FILE, model_file=_MODEL_FILE, seed=42):
    sm, model = load_schema(model_file)
    with open(cases_file, encoding="utf-8") as f:
        cases = json.load(f)
    if isinstance(cases, dict) and "cases" in cases:
        cases = cases["cases"]
    rng = random.Random(seed)
    out = []
    all_errors = []
    for i, case in enumerate(cases):
        cfg = map_case(case, rng, sm, model)
        cfg["id"] = f"case{i:05d}"
        errs = validate_config(cfg, case, sm, model)
        if errs:
            all_errors.append((cfg["id"], errs))
        # reorder for readability: id, params, tensors
        out.append({"id": cfg["id"], "params": cfg["params"], "tensors": cfg["tensors"]})
    return out, all_errors


# ---------------------------------------------------------------------------
# empty-tensor supplementation (5c)
# ---------------------------------------------------------------------------
def supplement_empty_cases(sm, path_cases, seed=42):
    """Generate empty-tensor variants from one random path-case template,
    maximizing dimension diversity. Returns a list of case dicts."""
    rng = random.Random(seed)
    if not path_cases:
        return []

    in_specs = sm["inputs"]
    shape_params = sm["shape_params"]

    # Phase 1 — scenario discovery by role.
    # leading_product roles affect the leading region of decompose tensors.
    leading_params = [p for p, s in shape_params.items() if s.get("role") == "leading_product"]
    trailing_params = [p for p, s in shape_params.items() if s.get("role") == "trailing_size"]

    # decompose tensors and their sync followers.
    decompose_tensors = [n for n, s in in_specs.items()
                         if s.get("rule") == "decompose" and "leading" in s.get("decompose", {})]
    # tensors that follow a decompose tensor (var/accum/linear/grad family)
    followers = {}
    for n, s in in_specs.items():
        if s.get("rule") == "sync_with" and s["sync_with"] in decompose_tensors:
            followers.setdefault(s["sync_with"], []).append(n)

    # choose a template path-case with a non-empty leading region.
    candidates = [c for c in path_cases
                  if any(c["tensors"]["inputs"].get(t) and len(c["tensors"]["inputs"][t]["shape"]) >= 1
                         for t in decompose_tensors)]
    template = rng.choice(candidates) if candidates else rng.choice(path_cases)

    def _propagate(case):
        """Re-sync followers + outputs after shape edits, and sync params."""
        inputs = case["tensors"]["inputs"]
        # sync_with followers
        for tgt, fols in followers.items():
            if inputs.get(tgt) is None:
                continue
            for f in fols:
                if inputs.get(f) is not None:
                    inputs[f]["shape"] = list(inputs[tgt]["shape"])
        # generic sync_with (any)
        for n, s in in_specs.items():
            if s.get("rule") == "sync_with" and inputs.get(n) is not None:
                t = s["sync_with"]
                if inputs.get(t) is not None:
                    inputs[n]["shape"] = list(inputs[t]["shape"])
        # outputs same_as
        for name, ospec in sm.get("outputs", {}).items():
            if ospec.get("rule") == "same_as":
                ref = inputs.get(ospec["same_as"])
                if case["tensors"]["outputs"].get(name) is not None and ref is not None:
                    case["tensors"]["outputs"][name]["shape"] = list(ref["shape"])
        # sync shape-derived params (leading_product -> product of decompose shape)
        for tgt in decompose_tensors:
            if inputs.get(tgt) is None:
                continue
            shp = inputs[tgt]["shape"]
            prod = math.prod(shp) if shp else 1
            for lp in leading_params:
                if lp in case["params"]:
                    case["params"][lp] = prod
        return case

    import copy
    variants = []
    seen = set()

    def _signature(case):
        return tuple(
            (n, tuple(s["shape"])) for n, s in sorted(case["tensors"]["inputs"].items())
            if s is not None
        )

    # Phase 2 — single_zero variants per scenario (one zero in the region).
    # leading region scenario: zero one leading dim of decompose tensors.
    for tgt in decompose_tensors:
        base = inputs_shape = template["tensors"]["inputs"].get(tgt)
        if base is None or len(base["shape"]) == 0:
            continue
        nc = copy.deepcopy(template)
        # leading region = all dims (no trailing params in apply_ftrl); zero dim 0.
        ntrail = len(in_specs[tgt].get("decompose", {}).get("trailing", []))
        leading_len = len(nc["tensors"]["inputs"][tgt]["shape"]) - ntrail
        zero_pos = 0 if leading_len > 0 else 0
        nc["tensors"]["inputs"][tgt]["shape"][zero_pos] = 0
        _propagate(nc)
        sig = _signature(nc)
        if sig not in seen:
            seen.add(sig)
            variants.append((nc, "leading"))

    # trailing region scenarios (none for apply_ftrl, but generic-safe).
    for tgt in decompose_tensors:
        base = template["tensors"]["inputs"].get(tgt)
        if base is None:
            continue
        ntrail = len(in_specs[tgt].get("decompose", {}).get("trailing", []))
        if ntrail == 0:
            continue
        nc = copy.deepcopy(template)
        shp = nc["tensors"]["inputs"][tgt]["shape"]
        shp[len(shp) - 1] = 0
        _propagate(nc)
        sig = _signature(nc)
        if sig not in seen:
            seen.add(sig)
            variants.append((nc, "trailing"))

    # all_zero fallback: zero every dim of every decompose tensor.
    nc = copy.deepcopy(template)
    for tgt in decompose_tensors:
        if nc["tensors"]["inputs"].get(tgt) is None:
            continue
        nc["tensors"]["inputs"][tgt]["shape"] = [0 for _ in nc["tensors"]["inputs"][tgt]["shape"]]
        if len(nc["tensors"]["inputs"][tgt]["shape"]) == 0:
            nc["tensors"]["inputs"][tgt]["shape"] = [0]
    _propagate(nc)
    sig = _signature(nc)
    if sig not in seen:
        seen.add(sig)
        variants.append((nc, "all"))

    # finalize empty cases: id, _group, _data_range normal.
    out = []
    for i, (nc, kind) in enumerate(variants):
        inputs = nc["tensors"]["inputs"]
        empty_inputs = [n for n, s in inputs.items()
                        if s is not None and (math.prod(s["shape"]) == 0 if s["shape"] else False)]
        group = "_".join(empty_inputs) + "_empty" if empty_inputs else "empty"
        nc["id"] = f"empty{i:05d}"
        nc["params"]["_group"] = group
        for n, s in inputs.items():
            if s is None:
                continue
            s["_data_range"] = "normal"
        out.append(nc)
    return out


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main():
    configs, errors = load_mapped_configs()
    with open(_OUT_FILE, "w", encoding="utf-8") as f:
        json.dump({"cases": configs}, f, ensure_ascii=False, indent=2)
    print(f"wrote {len(configs)} cases -> {_OUT_FILE}")
    if errors:
        print(f"VALIDATION ERRORS: {len(errors)}")
        for cid, errs in errors:
            print(f"  {cid}: {errs}")
        return 1
    print("0 validation errors")
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
