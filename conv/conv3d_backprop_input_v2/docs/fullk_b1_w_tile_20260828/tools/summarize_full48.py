#!/usr/bin/env python3
"""Join frozen pristine and library-candidate TTK results."""

from __future__ import annotations

import argparse
import ast
import csv
import json
import math
import re
from pathlib import Path


FULLK_CASES = {
    "Conv3DTransposeV2_007_g1_bias",
    "Conv3DTransposeV2_009_g1_bias",
    "Conv3DTransposeV2_011_g1_bias",
    "Conv3DTransposeV2_019_g1_bias",
    "Conv3DTransposeV2_021_g1_bias",
    "Conv3DTransposeV2_023_g1_bias",
    "Conv3DTransposeV2_031_g1_bias",
    "Conv3DTransposeV2_033_g1_bias",
    "Conv3DTransposeV2_035_g1_bias",
    "Conv3DTransposeV2_043_g1_bias",
    "Conv3DTransposeV2_045_g1_bias",
    "Conv3DTransposeV2_047_g1_bias",
}

CANONICAL20 = {
    "Conv3DTransposeV2_001_g1_bias",
    "Conv3DTransposeV2_002_g768_nobias",
    "Conv3DTransposeV2_004_g384_nobias",
    "Conv3DTransposeV2_007_g1_bias",
    "Conv3DTransposeV2_008_g96_nobias",
    "Conv3DTransposeV2_013_g1_bias",
    "Conv3DTransposeV2_014_g768_nobias",
    "Conv3DTransposeV2_015_g1_bias",
    "Conv3DTransposeV2_016_g384_nobias",
    "Conv3DTransposeV2_017_g1_bias",
    "Conv3DTransposeV2_018_g192_nobias",
    "Conv3DTransposeV2_025_g1_bias",
    "Conv3DTransposeV2_027_g1_bias",
    "Conv3DTransposeV2_029_g1_bias",
    "Conv3DTransposeV2_038_g768_nobias",
    "Conv3DTransposeV2_040_g384_nobias",
    "Conv3DTransposeV2_042_g192_nobias",
    "Conv3DTransposeV2_044_g96_nobias",
    "Conv3DTransposeV2_045_g1_bias",
    "Conv3DTransposeV2_046_g48_nobias",
}

KEY_NAMES = {
    0x01000001: "OSW_ORIGIN",
    0x01000002: "FULL_LOAD",
    0x01010002: "GROUP_ENLARGE",
    0x03000000: "SMALL_SHAPE",
    0x05000001: "KERNEL_SPLIT",
    0x05000002: "KERNEL_SPLIT_FULL_LOAD",
    0x07000001: "NO_HK_WK_SCALAR",
    0x07000002: "NO_HK_WK_OTHER",
    0x09000002: "SMALL_KERNEL",
    0x0B000002: "1D_W_TILE",
}


def case_name(raw: str) -> str:
    match = re.search(r"Conv3DTransposeV2_\d{3}_[^,]+", raw)
    if not match:
        raise ValueError(f"cannot normalize testcase name: {raw!r}")
    return match.group(0)


def read_rows(path: Path) -> dict[str, dict[str, str]]:
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    result = {case_name(row["testcase_name"]): row for row in rows}
    if len(result) != len(rows):
        raise ValueError(f"duplicate normalized testcase in {path}")
    return result


def parse_key(value: str) -> int:
    match = re.search(r"0x[0-9a-fA-F]+|\d+", value or "")
    return int(match.group(0), 0) if match else -1


def parse_float(value: str) -> float:
    return float((value or "").strip().rstrip("%"))


def geomean(values: list[float]) -> float | None:
    return math.exp(sum(math.log(value) for value in values) / len(values)) if values else None


def dense_fallback_reason(row: dict[str, str]) -> str:
    shapes = ast.literal_eval(row["input_ori_shapes"])
    attrs = ast.literal_eval(row["attributes"])
    cout = int(shapes[1][1])
    kernel_w = int(shapes[2][-1])
    full_k = ((cout + 15) // 16) * 16 * kernel_w
    if full_k > 4095:
        return f"FullK={full_k}>4095，保留原库分支"
    if attrs.get("groups") != 1:
        return "非 dense group=1，保留原库分支"
    return "FullK 片上容量/并行搜索不可行，保留原库分支"


def route_and_reason(name: str, row: dict[str, str], key: int) -> tuple[str, str]:
    if key == 0x0B000002 and name in FULLK_CASES:
        return "1D_W_TILE_DENSE_FULLK_BIAS", "命中新 FullK+bias 子分支"
    if key == 0x0B000002:
        return "1D_W_TILE_LEGACY_GROUP", "原 group/no-bias W-tile 分支"
    route = KEY_NAMES.get(key, f"KEY_{key:#x}" if key >= 0 else "NOT_RUN")
    if "_g1_bias" in name:
        return route, dense_fallback_reason(row)
    return route, "不在 dense+bias 新准入，保留原库分支"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()

    baseline = read_rows(args.baseline)
    candidate = read_rows(args.candidate)
    if set(baseline) != set(candidate) or len(candidate) != 48:
        raise SystemExit(
            f"case identity mismatch: baseline={len(baseline)}, candidate={len(candidate)}, "
            f"missing={sorted(set(baseline) - set(candidate))}, extra={sorted(set(candidate) - set(baseline))}"
        )

    output_rows: list[dict[str, object]] = []
    for name in sorted(candidate, key=lambda value: int(re.search(r"_(\d{3})_", value).group(1))):
        base = baseline[name]
        cand = candidate[name]
        base_us = parse_float(base["dyn_perf_us"])
        candidate_us = parse_float(cand["dyn_perf_us"])
        speedup = base_us / candidate_us
        key = parse_key(cand["dyn_tiling_key"])
        route, reason = route_and_reason(name, cand, key)
        close_ratio = parse_float(cand.get("dyn_precision", "0")) / 100.0
        precision_pass = close_ratio >= 0.999
        memory_pass = cand.get("memory_oob_status") == "PASS"
        performance_pass = cand.get("perf_status") == "PASS"
        output_rows.append(
            {
                "case": name,
                "route": route,
                "fallback_or_selection_reason": reason,
                "tiling_key": f"0x{key:08x}" if key >= 0 else "NOT_RUN",
                "used_cores": cand.get("dyn_block_dim", ""),
                "baseline_us": f"{base_us:.6f}",
                "candidate_us": f"{candidate_us:.6f}",
                "speedup": f"{speedup:.6f}",
                "precision": cand.get("dyn_precision", ""),
                "ttk_precision_status": cand.get("precision_status", ""),
                "frozen_precision_gate": "PASS" if precision_pass else "FAIL",
                "memory_status": cand.get("dyn_oob_result", ""),
                "valid": precision_pass and memory_pass and performance_pass,
                "canonical20": name in CANONICAL20,
                "fullk_selected": name in FULLK_CASES,
            }
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "comparison.csv"
    with csv_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(output_rows[0]))
        writer.writeheader()
        writer.writerows(output_rows)

    valid_rows = [row for row in output_rows if row["valid"]]
    all_speedups = [float(row["speedup"]) for row in valid_rows]
    fullk_speedups = [float(row["speedup"]) for row in valid_rows if row["fullk_selected"]]
    fallback_speedups = [float(row["speedup"]) for row in valid_rows if not row["fullk_selected"]]
    canonical_rows = [row for row in output_rows if row["canonical20"]]
    summary = {
        "case_count": len(output_rows),
        "valid_count": len(valid_rows),
        "precision_pass_count": sum(row["frozen_precision_gate"] == "PASS" for row in output_rows),
        "ttk_native_precision_pass_count": sum(row["ttk_precision_status"] == "PASS" for row in output_rows),
        "memory_pass_count": sum(row["memory_status"] == "OK,OK" for row in output_rows),
        "fullk_selected_count": sum(bool(row["fullk_selected"]) for row in output_rows),
        "fallback_count": sum(not bool(row["fullk_selected"]) for row in output_rows),
        "geomean_speedup_all48": geomean(all_speedups),
        "geomean_speedup_fullk12": geomean(fullk_speedups),
        "geomean_speedup_fallback36": geomean(fallback_speedups),
        "canonical20_valid_count": sum(bool(row["valid"]) for row in canonical_rows),
        "canonical20_at_least_1_5x_count": sum(
            bool(row["valid"]) and float(row["speedup"]) >= 1.5 for row in canonical_rows
        ),
        "overall_3x_gate": len(valid_rows) == 48 and geomean(all_speedups) >= 3.0,
        "canonical20_1_5x_gate": len(canonical_rows) == 20
        and all(bool(row["valid"]) and float(row["speedup"]) >= 1.5 for row in canonical_rows),
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
