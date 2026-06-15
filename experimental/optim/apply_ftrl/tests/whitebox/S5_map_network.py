#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""5b — map network configs (S2P1_low_configs.json) into mapped cases.

Network configs use {"dim": N, "dtype": ...} where `dim` is the network
semantic dim that maps to the shared var shape leading_product
(var_totalElements). Only operator params defined in shape_mapping are kept;
source/reason metadata is NEVER passed through.

Produces: S5_mapped_cases_network.json  {"cases": [...]}
"""
import os
import json
import random

from S5_case_mapper import load_schema, map_case, validate_config

_HERE = os.path.dirname(os.path.abspath(__file__))
_NET_FILE = os.path.join(_HERE, "S2P1_low_configs.json")
_OUT_FILE = os.path.join(_HERE, "S5_mapped_cases_network.json")

# l1_value is a mode_switch with no `default`; pick a representative non-zero
# value so network cases exercise the L1 gate path (the common FTRL setting).
_DEFAULT_L1 = 0.001


def _build_case(cfg):
    """Translate a network config dict -> abstract case dict (operator params
    only). `dim` -> var_totalElements (leading_product)."""
    c = dict(cfg.get("config", cfg))
    case = {"_group": "network"}
    case["dtype"] = c["dtype"]
    case["var_totalElements"] = int(c["dim"])
    case["l1_value"] = c.get("l1_value", _DEFAULT_L1)
    case["use_locking"] = c.get("use_locking", 0)
    return case


def main():
    sm, model = load_schema()
    with open(_NET_FILE, encoding="utf-8") as f:
        net = json.load(f)
    if isinstance(net, dict) and "configs" in net:
        net = net["configs"]
    rng = random.Random(42)
    out = []
    all_errors = []
    for i, cfg in enumerate(net):
        case = _build_case(cfg)
        mapped = map_case(case, rng, sm, model)
        mapped_id = f"network{i:05d}"
        errs = validate_config(mapped, case, sm, model)
        if errs:
            all_errors.append((mapped_id, errs))
        out.append({"id": mapped_id, "params": mapped["params"], "tensors": mapped["tensors"]})
    with open(_OUT_FILE, "w", encoding="utf-8") as f:
        json.dump({"cases": out}, f, ensure_ascii=False, indent=2)
    print(f"wrote {len(out)} network cases -> {_OUT_FILE}")
    if all_errors:
        print(f"VALIDATION ERRORS: {len(all_errors)}")
        for cid, errs in all_errors:
            print(f"  {cid}: {errs}")
        return 1
    print("0 validation errors")
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
