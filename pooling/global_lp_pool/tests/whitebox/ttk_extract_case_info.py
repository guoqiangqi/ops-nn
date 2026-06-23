#!/usr/bin/env python3
"""TTK Case Info Extractor — from S5_mapped_cases_*.json to TTK CSV format.

Usage:
    python ttk_extract_case_info.py S5_mapped_cases_low.json
    python ttk_extract_case_info.py S5_mapped_cases_low.json --csv ttk_global_lp_pool_cases_low.csv
    python ttk_extract_case_info.py S5_mapped_cases_high.json --csv ttk_global_lp_pool_cases_full.csv
"""

import json
import random
import sys
import os

# ─── Dtype max values for 'extreme' data_range ───
DTYPE_MAX = {"float16": 65504.0, "bfloat16": 3.3895e38, "float32": 3.4e38}
DTYPE_BYTES = {"float16": 2, "float32": 4, "bfloat16": 2, "int8": 1, "int4": 0.5, "int32": 4}

# ─── Fixed seed for reproducibility ───
_rng = random.Random(42)


def _data_range_to_ttk(data_range, dtype_str):
    """Map _data_range string to (min, max) numeric range."""
    if data_range == "normal":
        a, b = _rng.uniform(-10, 10), _rng.uniform(-10, 10)
        return (round(min(a, b), 2), round(max(a, b), 2))
    elif data_range == "zero":
        return (0, 0)
    elif data_range == "extreme":
        mx = DTYPE_MAX.get(dtype_str, 3.4e38)
        return (mx * 0.9, mx)
    elif data_range == "negative":
        a, b = _rng.uniform(-100, -0.01), _rng.uniform(-100, -0.01)
        return (round(min(a, b), 2), round(max(a, b), 2))
    elif data_range == "tiny_pos":
        return (1e-7, 1e-5)
    elif data_range == "all_ones":
        return (1, 1)
    elif data_range == "near_zero":
        return (-0.01, 0.01)
    elif data_range == "with_inf":
        return (1, float('inf'))
    elif data_range == "with_nan":
        return (float('nan'), float('nan'))
    return (-2, 2)


def build_input_data_ranges(tensors):
    """Traverse inputs, map each tensor's _data_range to numeric range."""
    inputs = tensors.get("inputs", {})
    ranges = []
    for name, spec in inputs.items():
        dr = spec.get("_data_range", "normal")
        dt = spec["dtype"]
        ranges.append(_data_range_to_ttk(dr, dt))
    return tuple(ranges)


def _get_precision_tolerances(dtype_str):
    """Get (rtol, atol) for a given output dtype."""
    if dtype_str in ("float16", "bfloat16"):
        return (0.001, 0.001)
    return (0.0001, 0.0001)  # float32


def build_precision_tolerances(tensors):
    """Build precision tolerances tuple from output dtypes."""
    outputs = tensors.get("outputs", {})
    tols = []
    for name, spec in outputs.items():
        tols.append(_get_precision_tolerances(spec["dtype"]))
    return tuple(tols)


# ─── Attribute names from S2P1_operator_model.json ───
def load_attr_names(operator_model_path):
    """Load attribute names from S2P1_operator_model.json."""
    with open(operator_model_path) as f:
        model = json.load(f)
    return {a["name"] for a in model.get("attributes", [])}


# ═══════════════════════════════════════════════════
# CSV column order (Kernel mode, 26 columns)
# ═══════════════════════════════════════════════════
KERNEL_CSV_COLUMNS = [
    "testcase_name", "network_name", "op_name",
    "input_shapes", "input_dtypes", "input_formats",
    "output_shapes", "output_dtypes", "output_formats",
    "input_ori_shapes", "input_ori_formats",
    "output_ori_shapes", "output_ori_formats",
    "attributes", "input_data_ranges", "precision_tolerances",
    "absolute_precision",
    "output_inplace_indexes", "output_shape_unknown_indexes",
    "is_enabled", "remark", "soc_series", "priority",
    "dump_file_prefix", "manual_input_binaries", "manual_golden_binaries",
]


def extract_case_info(case, index, attr_names, op_name="global_lp_pool"):
    """Extract flat dict from a single case, mapping S5 fields to TTK CSV columns.

    Args:
        case: A single case dict from the S5 JSON.
        index: Case index (for auto-naming).
        attr_names: Set of attribute names to extract from params.
        op_name: Operator name string.

    Returns:
        Flat dict keyed by KERNEL_CSV_COLUMNS.
    """
    params = case.get("params", {})
    tensors = case.get("tensors", {})
    inputs = tensors.get("inputs", {})
    outputs = tensors.get("outputs", {})
    case_id = case.get("id", f"case{index:05d}")

    # input_shapes / input_dtypes
    input_shapes = []
    input_dtypes = []
    for name, spec in inputs.items():
        if spec is None:
            input_shapes.append(None)
            input_dtypes.append(None)
        else:
            input_shapes.append(tuple(spec["shape"]))
            input_dtypes.append(spec["dtype"])

    # output_shapes / output_dtypes
    output_shapes = []
    output_dtypes = []
    for name, spec in outputs.items():
        output_shapes.append(tuple(spec["shape"]))
        output_dtypes.append(spec["dtype"])

    n_inputs = len(input_shapes)
    n_outputs = len(output_shapes)

    # input_formats / output_formats
    input_formats = tuple(["ND"] * n_inputs)
    output_formats = tuple(["ND"] * n_outputs)

    # attributes: filter params by attr_names
    attributes = {}
    for k, v in params.items():
        if k in attr_names:
            attributes[k] = v

    # input_data_ranges
    input_data_ranges = build_input_data_ranges(tensors)

    # precision_tolerances
    precision_tolerances = build_precision_tolerances(tensors)

    # remark: group + data_range suffix
    group = params.get("_group", "unknown")
    # Extract data_range suffix from case ID (after last '_')
    if "_" in case_id:
        suffix = case_id.split("_", 1)[1]
        remark = f"group={group}, data_range={suffix}"
    else:
        remark = f"group={group}"

    return {
        "testcase_name": case_id,
        "network_name": params.get("_network", ""),
        "op_name": op_name,
        "input_shapes": tuple(input_shapes),
        "input_dtypes": tuple(input_dtypes),
        "input_formats": input_formats,
        "output_shapes": tuple(output_shapes),
        "output_dtypes": tuple(output_dtypes),
        "output_formats": output_formats,
        "input_ori_shapes": "",
        "input_ori_formats": "",
        "output_ori_shapes": "",
        "output_ori_formats": "",
        "attributes": attributes,
        "input_data_ranges": input_data_ranges,
        "precision_tolerances": precision_tolerances,
        "absolute_precision": 1e-8,
        "output_inplace_indexes": (),
        "output_shape_unknown_indexes": (),
        "is_enabled": True,
        "remark": remark,
        "soc_series": "",
        "priority": 0,
        "dump_file_prefix": "",
        "manual_input_binaries": (),
        "manual_golden_binaries": (),
    }


def _format_value(v):
    """Format a single CSV cell value according to TTK conventions.

    Rules:
    - None → "None"
    - int/float/bool → plain str
    - str (top-level field like op_name) → plain str
    - str inside tuple → must be single-quoted (TTK eval requirement)
    - tuple/list → comma-separated, parenthesized
    - dict → {"key": value, ...}
    """
    if v is None or v == "None":
        return "None"
    if isinstance(v, bool):
        return "True" if v else "False"
    if isinstance(v, (int, float)):
        return str(v)
    if isinstance(v, dict):
        # dict → {"key": value, ...}
        items = ", ".join(
            f'"{k}": {_format_value(val)}' for k, val in v.items()
        )
        return "{" + items + "}"
    if isinstance(v, str):
        # Top-level strings (like op_name): quote only if needed for CSV
        return v
    if isinstance(v, (list, tuple)):
        inner_items = []
        for e in v:
            if isinstance(e, str):
                # Strings inside tuples must be single-quoted for TTK eval
                inner_items.append(repr(e))
            else:
                inner_items.append(_format_value(e))
        inner = ", ".join(inner_items)
        if len(v) == 1:
            return "(" + inner + ",)"
        return "(" + inner + ")"
    return str(v)


def _format_cell(value):
    """Format a cell for CSV output. Wrap in double quotes if needed."""
    s = _format_value(value)
    # Wrap in double quotes if contains special characters
    if any(c in s for c in (',', '"', '(', ')', '{', '}', '[', ']', '\n')):
        s = '"' + s.replace('"', '""') + '"'
    return s


def format_csv_row(flat_dict):
    """Format a flat dict as a CSV row string (26 columns, fixed order)."""
    cells = [_format_cell(flat_dict[col]) for col in KERNEL_CSV_COLUMNS]
    return ",".join(cells)


def generate_csv_header():
    """Generate CSV header row."""
    return ",".join(KERNEL_CSV_COLUMNS)


# ═══════════════════════════════════════════════════

def main():
    if len(sys.argv) < 2:
        print("Usage: python ttk_extract_case_info.py <S5_JSON_PATH> [--csv <OUTPUT_CSV>]")
        sys.exit(1)

    json_path = sys.argv[1]
    csv_output = None
    if "--csv" in sys.argv:
        idx = sys.argv.index("--csv")
        if idx + 1 < len(sys.argv):
            csv_output = sys.argv[idx + 1]

    # Load S5 JSON
    with open(json_path) as f:
        data = json.load(f)

    cases = data.get("cases", [])
    if not cases:
        print("ERROR: No cases found in JSON")
        sys.exit(1)

    # Load operator model for attr names
    script_dir = os.path.dirname(os.path.abspath(__file__))
    op_model_path = os.path.join(script_dir, "S2P1_operator_model.json")
    if not os.path.exists(op_model_path):
        print(f"WARNING: operator model not found at {op_model_path}, using empty attr set")
        attr_names = set()
    else:
        attr_names = load_attr_names(op_model_path)
        print(f"Loaded {len(attr_names)} attribute names: {attr_names}")

    # Extract all cases
    extracted = []
    for i, case in enumerate(cases):
        info = extract_case_info(case, i, attr_names, op_name="global_lp_pool")
        extracted.append(info)

    # Print case[0] info for verification (if --csv not given, just print)
    if csv_output:
        # Write CSV
        with open(csv_output, "w", encoding="utf-8") as f:
            f.write(generate_csv_header() + "\n")
            for info in extracted:
                f.write(format_csv_row(info) + "\n")
        print(f"Written {len(extracted)} cases to {csv_output}")
    else:
        # Print case 0 info
        print(json.dumps(extracted[0], indent=2, default=str))
        print(f"\nTotal: {len(extracted)} cases")

    # Print summary
    print(f"\n--- Summary ---")
    print(f"Cases: {len(extracted)}")
    groups = set(info["remark"] for info in extracted)
    print(f"Groups: {len(groups)}")


if __name__ == "__main__":
    main()
