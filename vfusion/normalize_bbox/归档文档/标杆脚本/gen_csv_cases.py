#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under the CANN Open Software License Agreement Version 2.0.
#
# Preprocessor for the CSV-driven full-set ST runner.
# Parses the authoritative black-box test-case CSVs under tests/st/testcases/
# (aclnnNormalizeBBox_l{0,1,2}_test_cases.csv) and emits a C++ header with
# compile-time case tables consumed by test_aclnn_normalize_bbox_csv.cpp.
#
# This does NOT synthesize any pass/fail evidence; it only translates the CSV
# design rows (case_id + shapes + dtypes + ranges + attributes) into runnable
# case definitions. The runner executes every case on the real NPU and the
# result JSONs are derived from that real run log.
import ast
import csv
import json
import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TESTCASES = HERE / "testcases"
OUT = HERE / "csv_cases_generated.h"

CSV_FILES = {
    "L0": TESTCASES / "aclnnNormalizeBBox_l0_test_cases.csv",
    "L1": TESTCASES / "aclnnNormalizeBBox_l1_test_cases.csv",
    "L2": TESTCASES / "aclnnNormalizeBBox_l2_test_cases.csv",
}

# acl dtype enum values (mirror op_api / acl_base_rt.h and the ST cpp literals)
ACLDT = {
    "float32": (0, 4), "float": (0, 4),
    "float16": (1, 2), "half": (1, 2),
    "int32": (3, 4),
    "int64": (9, 8),
    "float64": (11, 8), "double": (11, 8),
    "bfloat16": (27, 2), "bf16": (27, 2),
}
THRESHOLD = {"float32": 1e-4, "float": 1e-4, "float16": 1e-3, "half": 1e-3}
DTYPE_ENUM_RUNNER = {"float32": 0, "float": 0, "float16": 1, "half": 1}
EXPECT_PARAM_INVALID = 161002


def parse_tuple(text):
    """ast.literal_eval a tuple string, tolerating trailing commas and inf/nan."""
    text = (text or "").strip()
    if not text:
        return ()
    # Replace bare inf/nan tokens with quoted sentinels so literal_eval succeeds,
    # then map back to floats.
    def repl(m):
        tok = m.group(0)
        return f"'__{tok.lower()}__'"
    safe = re.sub(r"(?<![\w.])[-+]?(?:inf|nan)(?![\w.])", repl, text, flags=re.I)
    val = ast.literal_eval(safe)
    return val


def to_num(v):
    if isinstance(v, str):
        s = v.strip().lower()
        if s in ("__inf__", "__+inf__", "inf", "+inf"):
            return math.inf
        if s in ("__-inf__", "-inf"):
            return -math.inf
        if s in ("__nan__", "nan"):
            return math.nan
        return float(s)
    return float(v)


def cpp_double(x):
    if math.isnan(x):
        return "NAN_"
    if math.isinf(x):
        return "INF_" if x > 0 else "(-INF_)"
    return repr(float(x))


def load_rows(level, path):
    rows = []
    with path.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            cid = (row.get("testcase_name") or row.get("case_id") or "").strip()
            if not cid:
                continue
            rows.append((cid, row))
    return rows


def reversed_of(row):
    attr = (row.get("attributes") or "").strip()
    if not attr:
        return False
    try:
        return bool(json.loads(attr).get("reversed_box", False))
    except Exception:
        return "true" in attr.lower()


def build_compute(level, path):
    out = []
    for cid, row in load_rows(level, path):
        shapes = parse_tuple(row["tensor_view_shapes"])
        dtypes = parse_tuple(row["tensor_dtypes"])
        boxes_shape = [int(x) for x in shapes[0]]
        boxes_dt = str(dtypes[0]).lower()
        if boxes_dt not in DTYPE_ENUM_RUNNER:
            raise ValueError(f"{cid}: unexpected compute boxes dtype {boxes_dt}")
        if len(boxes_shape) != 3:
            raise ValueError(f"{cid}: compute boxes must be 3D, got {boxes_shape}")
        rng = parse_tuple(row.get("input_data_ranges") or "")
        box_lo, box_hi = (to_num(rng[0][0]), to_num(rng[0][1])) if rng else (0.01, 1.0)
        hw_lo, hw_hi = (to_num(rng[1][0]), to_num(rng[1][1])) if len(rng) > 1 else (1.0, 100.0)
        out.append({
            "case_id": cid, "level": level,
            "dtype": DTYPE_ENUM_RUNNER[boxes_dt],
            "reversed": reversed_of(row),
            "B": boxes_shape[0], "d1": boxes_shape[1], "d2": boxes_shape[2],
            "box_lo": box_lo, "box_hi": box_hi, "hw_lo": hw_lo, "hw_hi": hw_hi,
            "threshold": THRESHOLD[boxes_dt],
        })
    return out


def build_error(level, path):
    out = []
    for cid, row in load_rows(level, path):
        shapes = parse_tuple(row["tensor_view_shapes"])
        dtypes = parse_tuple(row["tensor_dtypes"])
        boxes_shape = [int(x) for x in shapes[0]]
        hw_shape = [int(x) for x in shapes[1]]
        boxes_dt = str(dtypes[0]).lower()
        hw_dt = str(dtypes[1]).lower()
        if boxes_dt not in ACLDT or hw_dt not in ACLDT:
            raise ValueError(f"{cid}: unknown dtype {boxes_dt}/{hw_dt}")
        b_enum, b_elem = ACLDT[boxes_dt]
        h_enum, h_elem = ACLDT[hw_dt]
        out.append({
            "case_id": cid, "level": level, "reversed": reversed_of(row),
            "boxes_dims": boxes_shape, "hw_dims": hw_shape,
            "boxes_acl_dt": b_enum, "boxes_elem": b_elem,
            "hw_acl_dt": h_enum, "hw_elem": h_elem,
            "expected_err": EXPECT_PARAM_INVALID,
        })
    return out


def dims_literal(dims):
    padded = list(dims) + [0] * (4 - len(dims))
    return "{" + ",".join(str(int(x)) for x in padded[:4]) + "}", len(dims)


def main():
    compute = build_compute("L0", CSV_FILES["L0"]) + build_compute("L1", CSV_FILES["L1"])
    error = build_error("L2", CSV_FILES["L2"])

    lines = []
    lines.append("// AUTO-GENERATED by gen_csv_cases.py from tests/st/testcases/*.csv")
    lines.append("// Do not edit by hand. Compile-time case tables for the CSV-driven ST runner.")
    lines.append("#pragma once")
    lines.append("#include <cstdint>")
    lines.append("#include <cstddef>")
    lines.append("#include <limits>")
    lines.append("static const double INF_ = std::numeric_limits<double>::infinity();")
    lines.append("static const double NAN_ = std::numeric_limits<double>::quiet_NaN();")
    lines.append("")
    lines.append("struct CsvComputeCase {")
    lines.append("    const char* case_id; const char* level; int dtype; bool reversed_box;")
    lines.append("    int64_t B, d1, d2; double box_lo, box_hi, hw_lo, hw_hi; double threshold;")
    lines.append("};")
    lines.append("static const CsvComputeCase kCsvComputeCases[] = {")
    for c in compute:
        lines.append(
            '    {{"{cid}","{lvl}",{dt},{rev},{B},{d1},{d2},{blo},{bhi},{hlo},{hhi},{th}}},'.format(
                cid=c["case_id"], lvl=c["level"], dt=c["dtype"],
                rev="true" if c["reversed"] else "false",
                B=c["B"], d1=c["d1"], d2=c["d2"],
                blo=cpp_double(c["box_lo"]), bhi=cpp_double(c["box_hi"]),
                hlo=cpp_double(c["hw_lo"]), hhi=cpp_double(c["hw_hi"]),
                th=repr(c["threshold"]),
            )
        )
    lines.append("};")
    lines.append(f"static const int kCsvComputeCount = {len(compute)};")
    lines.append("")
    lines.append("struct CsvErrorCase {")
    lines.append("    const char* case_id; const char* level; bool reversed_box;")
    lines.append("    int64_t boxes_dims[4]; int boxes_rank; int64_t hw_dims[4]; int hw_rank;")
    lines.append("    int boxes_acl_dt; size_t boxes_elem; int hw_acl_dt; size_t hw_elem; int expected_err;")
    lines.append("};")
    lines.append("static const CsvErrorCase kCsvErrorCases[] = {")
    for e in error:
        blit, brank = dims_literal(e["boxes_dims"])
        hlit, hrank = dims_literal(e["hw_dims"])
        lines.append(
            '    {{"{cid}","{lvl}",{rev},{blit},{brank},{hlit},{hrank},{bdt},{belem},{hdt},{helem},{err}}},'.format(
                cid=e["case_id"], lvl=e["level"],
                rev="true" if e["reversed"] else "false",
                blit=blit, brank=brank, hlit=hlit, hrank=hrank,
                bdt=e["boxes_acl_dt"], belem=e["boxes_elem"],
                hdt=e["hw_acl_dt"], helem=e["hw_elem"], err=e["expected_err"],
            )
        )
    lines.append("};")
    lines.append(f"static const int kCsvErrorCount = {len(error)};")
    lines.append("")

    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"generated {OUT}")
    print(f"compute cases: {len(compute)} (L0={sum(1 for c in compute if c['level']=='L0')}, "
          f"L1={sum(1 for c in compute if c['level']=='L1')})")
    print(f"error cases:   {len(error)} (L2)")


if __name__ == "__main__":
    sys.exit(main())
