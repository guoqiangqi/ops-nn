#!/usr/bin/env python3
"""Build a deterministic 1000-case on-device generalization suite.

The existing 59-case low suite remains the white-box baseline. This script
keeps those cases and adds stratified shape/scalar combinations around the
arch35 tiling boundaries documented by S2P3_test_design.md.
"""

import argparse
import copy
import csv
import hashlib
import json
import math
import os
import random
import subprocess
import sys
from collections import Counter

import S5_case_mapper as mapper


OP_NAME = "apply_adam_with_amsgrad"
TOTAL_CASES = 1000
BASE_CASES_FILE = "S5_mapped_cases_low.json"
MODEL_FILE = "S2P1_operator_model.json"
MAPPED_FILE = "S5_mapped_cases_1000.json"
CSV_FILE = "ttk_apply_adam_with_amsgrad_cases_1000.csv"
MANIFEST_FILE = "S5_1000_case_manifest.json"

CLAMP_BOUNDARIES = [
    1, 2, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65,
    71, 72, 73, 127, 128, 129, 255, 256, 257, 511, 512, 513,
    3519, 3520, 3521, 4095, 4096, 4097, 8191, 8192, 8193,
    131071, 131072, 131073, 252863, 252864,
]
BOUND_BOUNDARIES = [
    252865, 252866, 253439, 253440, 253441, 253442, 253447,
    253448, 253449, 256959, 256960, 256961, 499999, 500000,
    500001, 786431, 786432, 786433, 999999, 1000000,
]

BETA1_POWER_VALUES = [0.1, 0.5, 0.9, 1.0]
BETA2_POWER_VALUES = [0.1, 0.5, 0.9, 0.99, 0.999, 0.9999]
LR_VALUES = [1e-5, 1e-4, 1e-3, 1e-2, 0.1]
BETA1_VALUES = [0.1, 0.5, 0.9, 0.99]
BETA2_VALUES = [0.5, 0.9, 0.99, 0.999]
EPSILON_VALUES = [1e-8, 1e-7, 1e-6, 1e-5, 1e-4]


def _sample_unique(lo, hi, count, boundaries, seed):
    values = list(dict.fromkeys(v for v in boundaries if lo <= v <= hi))
    seen = set(values)
    rng = random.Random(seed)
    while len(values) < count:
        value = rng.randint(lo, hi)
        if value not in seen:
            seen.add(value)
            values.append(value)
    return values


def _load_domains(model_path):
    with open(model_path, encoding="utf-8") as f:
        model = json.load(f)
    return {item["name"]: item.get("value_domain") for item in model["inputs"]}


def _decorate_case(mapped, domains):
    for name, spec in mapped["tensors"]["inputs"].items():
        spec["_data_range"] = "normal"
        domain = domains.get(name)
        if domain is not None:
            spec["_value_domain"] = copy.deepcopy(domain)
    return mapped


def _raw_case(total_num, index, group):
    beta1_power = BETA1_POWER_VALUES[index % len(BETA1_POWER_VALUES)]
    path_prefix = "T3" if group == "ub_clamp_single_tile" else "T4"
    path = path_prefix + ("K2" if beta1_power == 1.0 else "K1")
    rank = index % 8 + 1
    return {
        "_group": group,
        "var_dtype": "float32",
        "path": path,
        "key": 0,
        "totalNum": total_num,
        "var_shape": list(mapper._decompose(total_num, rank)),
        "beta1_power": beta1_power,
        "beta2_power": BETA2_POWER_VALUES[(index // 2) % len(BETA2_POWER_VALUES)],
        "lr": LR_VALUES[(index // 3) % len(LR_VALUES)],
        "beta1": BETA1_VALUES[(index // 5) % len(BETA1_VALUES)],
        "beta2": BETA2_VALUES[(index // 7) % len(BETA2_VALUES)],
        "epsilon": EPSILON_VALUES[(index // 11) % len(EPSILON_VALUES)],
    }


def _signature(case):
    params = case["params"]
    shape = tuple(case["tensors"]["inputs"]["var"]["shape"])
    scalars = tuple(params[name] for name in (
        "beta1_power", "beta2_power", "lr", "beta1", "beta2", "epsilon"
    ))
    return shape, scalars


def _build_cases(script_dir):
    with open(os.path.join(script_dir, BASE_CASES_FILE), encoding="utf-8") as f:
        base_cases = json.load(f)["cases"]
    domains = _load_domains(os.path.join(script_dir, MODEL_FILE))

    cases = copy.deepcopy(base_cases)
    seen = {_signature(case) for case in cases}
    needed = TOTAL_CASES - len(cases)
    clamp_count = needed // 2
    bound_count = needed - clamp_count
    totals = [
        (value, "ub_clamp_single_tile")
        for value in _sample_unique(1, 252864, clamp_count, CLAMP_BOUNDARIES, 4201)
    ]
    totals += [
        (value, "ub_bound_multi_loop")
        for value in _sample_unique(252865, 1000000, bound_count, BOUND_BOUNDARIES, 4202)
    ]

    rng = random.Random(42)
    next_id = 10000
    for index, (total_num, group) in enumerate(totals):
        raw = _raw_case(total_num, index, group)
        mapped = mapper.map_case(raw, rng)
        errors = mapper.validate_config(mapped, raw)
        if errors:
            raise ValueError("invalid generated case %d: %s" % (index, errors))
        mapped = _decorate_case(mapped, domains)
        signature = _signature(mapped)
        if signature in seen:
            raise ValueError("duplicate execution signature at generated case %d" % index)
        seen.add(signature)
        mapped["id"] = "case%05d_generalization" % next_id
        next_id += 1
        cases.append(mapped)

    if len(cases) != TOTAL_CASES:
        raise AssertionError("expected %d cases, got %d" % (TOTAL_CASES, len(cases)))
    if len({case["id"] for case in cases}) != TOTAL_CASES:
        raise AssertionError("testcase ids are not unique")
    if len({_signature(case) for case in cases}) != TOTAL_CASES:
        raise AssertionError("execution signatures are not unique")
    return cases, len(base_cases)


def _csv_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_manifest(path, csv_path, cases, base_count):
    groups = Counter(case["params"].get("_group", "unknown") for case in cases)
    paths = Counter(case["params"].get("path", "unknown") for case in cases)
    ranks = Counter(len(case["tensors"]["inputs"]["var"]["shape"]) for case in cases)
    total_nums = [math.prod(case["tensors"]["inputs"]["var"]["shape"]) for case in cases]
    manifest = {
        "op_name": OP_NAME,
        "seed": 42,
        "case_count": len(cases),
        "baseline_case_count": base_count,
        "generated_case_count": len(cases) - base_count,
        "all_ids_unique": len({case["id"] for case in cases}) == len(cases),
        "all_execution_signatures_unique": len({_signature(case) for case in cases}) == len(cases),
        "groups": dict(sorted(groups.items())),
        "paths": dict(sorted(paths.items())),
        "var_ranks": {str(k): v for k, v in sorted(ranks.items())},
        "total_num_min": min(total_nums),
        "total_num_max": max(total_nums),
        "required_boundaries": sorted(set(CLAMP_BOUNDARIES + BOUND_BOUNDARIES)),
        "required_boundaries_covered": all(value in total_nums for value in CLAMP_BOUNDARIES + BOUND_BOUNDARIES),
        "scalar_values": {
            name: sorted({case["params"][name] for case in cases})
            for name in ("beta1_power", "beta2_power", "lr", "beta1", "beta2", "epsilon")
        },
        "csv_sha256": _csv_sha256(csv_path),
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default=os.path.dirname(os.path.abspath(__file__)))
    args = parser.parse_args()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    output_dir = os.path.abspath(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)
    cases, base_count = _build_cases(script_dir)

    mapped_path = os.path.join(output_dir, MAPPED_FILE)
    csv_path = os.path.join(output_dir, CSV_FILE)
    manifest_path = os.path.join(output_dir, MANIFEST_FILE)
    with open(mapped_path, "w", encoding="utf-8") as f:
        json.dump({"cases": cases}, f, indent=2, ensure_ascii=False)

    subprocess.run([
        sys.executable,
        os.path.join(script_dir, "ttk_extract_case_info.py"),
        mapped_path,
        "--csv",
        csv_path,
    ], check=True)
    _write_manifest(manifest_path, csv_path, cases, base_count)

    with open(csv_path, newline="", encoding="utf-8") as f:
        csv_count = sum(1 for _ in csv.DictReader(f))
    if csv_count != TOTAL_CASES:
        raise AssertionError("expected %d CSV rows, got %d" % (TOTAL_CASES, csv_count))
    print("wrote %d cases -> %s" % (TOTAL_CASES, output_dir))


if __name__ == "__main__":
    main()
