#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""5c + 5d — merge path + network + empty -> low; data_range expand -> high.

5c: filter (>1e8 elems) + empty-tensor supplement + merge -> S5_mapped_cases_low.json (all normal)
5d: expand low's path/network cases across data_range -> S5_mapped_cases_high.json

Final normalization enforces the downstream-required schema:
  - top-level {"cases": [...]}
  - case: case_id, params (dtype, var_totalElements, l1_value, use_locking),
          tensors.inputs.{8 inputs}.{shape,dtype,_data_range},
          tensors.outputs.{var,accum,linear}.{shape,dtype},
          path / group / tiling_key carried through.
"""
import os
import re
import json
import copy
import math
import random

from S5_case_mapper import supplement_empty_cases

_HERE = os.path.dirname(os.path.abspath(__file__))
_MODEL_FILE = os.path.join(_HERE, "S2P1_operator_model.json")
_PARAM_DEF_FILE = os.path.join(_HERE, "S2P2_param_def.json")
_PATH_FILE = os.path.join(_HERE, "S5_mapped_cases_path.json")
_NET_FILE = os.path.join(_HERE, "S5_mapped_cases_network.json")
_LOW_FILE = os.path.join(_HERE, "S5_mapped_cases_low.json")
_HIGH_FILE = os.path.join(_HERE, "S5_mapped_cases_high.json")

NON_NORMAL = ["zero", "extreme", "negative", "tiny_pos",
              "all_ones", "near_zero", "with_inf", "with_nan"]

# inputs that carry data_range (element tensors); scalars stay normal.
_ELEMENT_INPUTS = {"var", "accum", "linear", "grad"}
_SCALAR_INPUTS = {"lr", "l1", "l2", "lr_power"}


# ---------------------------------------------------------------------------
# data_range helpers
# ---------------------------------------------------------------------------
def set_all_data_range(case, dr):
    """Set element tensors to `dr`; scalar tensors always normal."""
    for name, spec in case["tensors"]["inputs"].items():
        if spec is None:
            continue
        if name in _SCALAR_INPUTS:
            spec["_data_range"] = "normal"
        else:
            spec["_data_range"] = dr
    return case


def expand_high(cases):
    """one-hot + all-uniform expansion. Element tensors get the data_range;
    scalars stay normal."""
    expanded = []
    for c in cases:
        input_names = [n for n, s in c["tensors"]["inputs"].items()
                       if s is not None and n in _ELEMENT_INPUTS]
        # all-normal baseline
        nc = copy.deepcopy(c)
        nc["id"] = f"{c['id']}_all_normal"
        set_all_data_range(nc, "normal")
        expanded.append(nc)
        # all-uniform non-normal
        for dr in NON_NORMAL:
            nc = copy.deepcopy(c)
            nc["id"] = f"{c['id']}_all_{dr}"
            set_all_data_range(nc, dr)
            expanded.append(nc)
        # one-hot per element input
        for inp in input_names:
            for dr in NON_NORMAL:
                nc = copy.deepcopy(c)
                nc["id"] = f"{c['id']}_{inp}_{dr}"
                for name, spec in nc["tensors"]["inputs"].items():
                    if spec is None:
                        continue
                    if name in _SCALAR_INPUTS:
                        spec["_data_range"] = "normal"
                    else:
                        spec["_data_range"] = dr if name == inp else "normal"
                expanded.append(nc)
    return expanded


# ---------------------------------------------------------------------------
# path / group / tiling_key enrichment
# ---------------------------------------------------------------------------
def _build_route_table(param_def):
    """dtype -> {'empty': (path,key), 'main': (path,key)} from S2P2_param_def."""
    table = {}
    for grp in param_def.get("groups", []):
        gid = grp["id"]
        for dt, info in grp.get("per_dtype", {}).items():
            table.setdefault(dt, {})[gid] = (info.get("path"), info.get("key"))
    return table


def _enrich(case, route_table):
    """Add path / group / tiling_key based on _group + dtype + emptiness."""
    params = case["params"]
    dt = params.get("dtype")
    grp = params.get("_group", "")
    vte = params.get("var_totalElements", 0)
    # group classification
    is_empty = (vte == 0) or grp.endswith("_empty") or grp == "empty"
    route_grp = "empty_noop" if is_empty else "elementwise_main"
    case["group"] = grp or route_grp
    routes = route_table.get(dt, {})
    pk = routes.get(route_grp)
    if pk:
        case["path"], case["tiling_key"] = pk[0], pk[1]
    return case


# ---------------------------------------------------------------------------
# final schema normalization
# ---------------------------------------------------------------------------
def _normalize(case):
    """Ensure required fields/shape. Adds case_id; keeps id too."""
    cid = case.get("id")
    case["case_id"] = cid
    # ensure params subset present
    params = case.setdefault("params", {})
    # strip any leaked metadata defensively
    for bad in ("source", "reason", "config"):
        params.pop(bad, None)
    # ensure every element input has _data_range (default normal)
    for name, spec in case["tensors"]["inputs"].items():
        if spec is None:
            continue
        if "_data_range" not in spec:
            spec["_data_range"] = "normal"
    return case


# ---------------------------------------------------------------------------
# compact json formatting for the low file
# ---------------------------------------------------------------------------
_COMPACT_KEYS = ("shape", "dtype", "id", "case_id", "_group", "group",
                 "path", "_data_range")


def _compact_json(text):
    for key in _COMPACT_KEYS:
        text = re.sub(
            rf'("{key}"): \[\s*\n((?:\s+[^\n]+,\n)*\s+[^\n]+\n\s*)\]',
            lambda m: f'{m.group(1)}: [{", ".join(l.strip().rstrip(",") for l in m.group(2).strip().splitlines() if l.strip())}]',
            text, flags=re.MULTILINE,
        )
        text = re.sub(
            rf'("{key}"): ("[^"]*"|\d+(?:\.\d+)?(?:e[+-]?\d+)?)',
            rf'\1: \2',
            text, flags=re.MULTILINE,
        )
    return text


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main():
    with open(_MODEL_FILE, encoding="utf-8") as f:
        sm = json.load(f)["shape_mapping"]
    with open(_PARAM_DEF_FILE, encoding="utf-8") as f:
        param_def = json.load(f)
    with open(_PATH_FILE, encoding="utf-8") as f:
        path_cases = json.load(f)["cases"]
    with open(_NET_FILE, encoding="utf-8") as f:
        net_cases = json.load(f)["cases"]

    route_table = _build_route_table(param_def)

    # 5c: filter (any input tensor element count > 1e8)
    def _ok(c):
        for v in c["tensors"]["inputs"].values():
            if v is None:
                continue
            if v["shape"] and math.prod(v["shape"]) > 100_000_000:
                return False
        return True

    path_cases = [c for c in path_cases if _ok(c)]
    net_cases = [c for c in net_cases if _ok(c)]

    # 5c: empty tensor supplement (from path cases)
    empty_cases = supplement_empty_cases(sm, path_cases, seed=42)

    # enrich all with path/group/tiling_key
    for c in path_cases + net_cases + empty_cases:
        _enrich(c, route_table)

    # 5c: merge -> low (all normal)
    combined = (
        [copy.deepcopy(c) for c in path_cases]
        + [copy.deepcopy(c) for c in net_cases]
        + [copy.deepcopy(c) for c in empty_cases]
    )
    low = [set_all_data_range(c, "normal") for c in combined]
    low = [_normalize(c) for c in low]
    with open(_LOW_FILE, "w", encoding="utf-8") as f:
        raw = json.dumps({"cases": low}, indent=2, ensure_ascii=False)
        f.write(_compact_json(raw))

    # 5d: high — path/network expanded across data_range + empty (normal)
    high = (
        expand_high(path_cases)
        + [copy.deepcopy(c) for c in empty_cases]
        + expand_high(net_cases)
    )
    high = [_normalize(c) for c in high]
    with open(_HIGH_FILE, "w", encoding="utf-8") as f:
        json.dump({"cases": high}, f, ensure_ascii=False)

    print(f"low cases : {len(low)}  -> {_LOW_FILE}")
    print(f"high cases: {len(high)} -> {_HIGH_FILE}")
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
