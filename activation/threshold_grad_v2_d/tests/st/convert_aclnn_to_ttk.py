#!/usr/bin/env python3
"""
Convert aclnn L1 CSV test cases to TTK kernel direct-call format.

Source: aclnnThresholdBackward L1 functional CSV (502 cases)
Target: TTK kernel direct-call CSV for threshold_grad_v2_d

Key mappings:
  aclnn tensors: (gradOutput, self, out) with output_tensor_indexes=(2,)
  kernel params: (input_gradient, input_feature, output_backprops)
  gradOutput -> input_gradient, self -> input_feature, out -> output_backprops

Broadcast filtering:
  Kernel does NOT support broadcast. Cases where gradOutput shape != self shape
  (after broadcast) are filtered out. The kernel requires all three shapes to be
  identical: input_gradient = input_feature = output_backprops.

  Exception: scalar tensors shape=() are broadcast by aclnn to match the other
  tensor's shape. The kernel cannot handle this, so these cases are also filtered.

Precision standard (community, "dual-thousand dual-ten-thousand"):
  float16:  (0.001, 0.001)
  bfloat16: (0.004, 0.004)
  float32:  (0.0001, 0.0001)
  int8/int32/uint8: (0, 0) -- exact match
"""

import csv
import ast
import json
import re
import math
import sys
import os


# ---------------------------------------------------------------------------
# Precision tolerances per dtype (community standard)
# ---------------------------------------------------------------------------
PRECISION_MAP = {
    'float16':  '(0.001, 0.001)',
    'bfloat16': '(0.004, 0.004)',
    'float32':  '(0.0001, 0.0001)',
    'int8':     '(0, 0)',
    'int32':    '(0, 0)',
    'uint8':    '(0, 0)',
}

# TTK kernel CSV header columns (matching abs/population_count reference format)
TTK_COLUMNS = [
    'testcase_name',
    'op_name',
    'input_shapes',
    'output_shapes',
    'attributes',
    'input_data_ranges',
    'precision_tolerances',
    'input_dtypes',
    'output_dtypes',
    'input_formats',
    'output_formats',
    'multicore_tail',
    'ub_tail',
    'ub_cal_num',
    'full_core',
    'one_core',
    'inf_nan',
    'align16',
    'shape_size',
    'empty_tensor',
]


def parse_shape_tuple(s):
    """
    Parse a shape string like '(3,)', '(1,1,3,)', '()' into a list of ints.
    Returns a list of ints (empty list for scalar '()').
    """
    s = s.strip()
    if s == '()':
        return []
    # Remove outer parens
    inner = s.strip('()')
    # Split by comma, filter empties
    parts = [p.strip() for p in inner.split(',') if p.strip()]
    return [int(p) for p in parts]


def parse_tensor_view_shapes(raw):
    """
    Parse tensor_view_shapes like "((3,),(1,1,1,),(1,1,3,),)"
    Returns list of shape lists.
    """
    raw = raw.strip()
    # Remove outer parens: ((3,),(1,1,1,),(1,1,3,),) -> (3,),(1,1,1,),(1,1,3,),
    if raw.startswith('(') and raw.endswith(')'):
        raw = raw[1:-1].strip()
    if raw.endswith(','):
        raw = raw[:-1]

    shapes = []
    depth = 0
    current = ''
    for ch in raw:
        if ch == '(':
            depth += 1
            current += ch
        elif ch == ')':
            depth -= 1
            current += ch
            if depth == 0:
                shapes.append(parse_shape_tuple(current.strip()))
                current = ''
        elif depth > 0:
            current += ch
        # skip commas between shapes at depth 0

    return shapes


def parse_dtypes(raw):
    """
    Parse dtype string like "('float16','float16','float16',)"
    Returns list of dtype strings.
    """
    raw = raw.strip()
    # Remove outer parens
    if raw.startswith('(') and raw.endswith(')'):
        raw = raw[1:-1].strip()
    if raw.endswith(','):
        raw = raw[:-1]

    dtypes = []
    for part in raw.split(','):
        part = part.strip().strip("'\"")
        if part:
            dtypes.append(part)
    return dtypes


def parse_data_ranges(raw):
    """
    Parse input_data_ranges like "((-100,100,),(-1,-0.01,),)"
    Returns list of (min, max) tuples.
    Handles float("nan"), float("inf"), float("-inf").
    """
    raw = raw.strip()
    if not raw:
        return []

    # Replace Python float expressions
    raw = raw.replace('float("nan")', 'float("nan")')
    raw = raw.replace('float("inf")', 'float("inf")')
    raw = raw.replace('float("-inf")', 'float("-inf")')
    raw = raw.replace("float('nan')", "float('nan')")
    raw = raw.replace("float('inf')", "float('inf')")
    raw = raw.replace("float('-inf')", "float('-inf')")

    try:
        result = eval(raw)
    except Exception:
        return []

    ranges = []
    for item in result:
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            ranges.append((item[0], item[1]))
        else:
            ranges.append(item)
    return ranges


def parse_attributes(raw):
    """
    Parse attributes like '{"threshold":0.5024938594264773}'
    Returns dict.
    """
    raw = raw.strip()
    if not raw:
        return {}
    # Handle double-quoted JSON keys
    raw = raw.replace('""', '"')
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        # Try ast.literal_eval
        try:
            return ast.literal_eval(raw)
        except Exception:
            return {}


def shapes_equal(s1, s2):
    """Check if two shapes are equal."""
    return s1 == s2


def is_broadcast_case(grad_shape, self_shape, out_shape):
    """
    Determine if this is a broadcast case.
    Kernel requires: input_gradient_shape == input_feature_shape == output_shape
    If any shapes differ, it's a broadcast case.
    """
    if not shapes_equal(grad_shape, self_shape):
        return True
    if not shapes_equal(grad_shape, out_shape):
        return True
    return False


def compute_total_elements(shape):
    """Compute total number of elements from shape."""
    if not shape:
        return 1  # scalar
    result = 1
    for d in shape:
        result *= d
    return result


def classify_shape_size(shape):
    """
    Classify shape size as 'small', 'mid', or 'large'.
    Based on total elements.
    """
    total = compute_total_elements(shape)
    if total <= 1024:
        return 'small'
    elif total <= 10 * 1024 * 1024:  # 10M
        return 'mid'
    else:
        return 'large'


def is_empty_tensor(shape):
    """Check if shape contains a zero dimension (empty tensor)."""
    return any(d == 0 for d in shape)


def is_inf_nan_case(data_ranges):
    """Check if data ranges contain inf or nan values."""
    for r in data_ranges:
        if isinstance(r, (list, tuple)):
            for v in r:
                if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
                    return True
    return False


def is_align16(shape):
    """
    Check if the innermost dimension is aligned to 16.
    """
    if not shape:
        return False
    return shape[-1] % 16 == 0


def is_one_core(shape):
    """
    Estimate if this would run on one core (very small total elements).
    """
    total = compute_total_elements(shape)
    return total <= 256


def is_full_core(shape):
    """
    Estimate if this would use full cores (large enough workload).
    """
    total = compute_total_elements(shape)
    return total > 1024


def format_shape_for_ttk(shape):
    """
    Format a shape as TTK format: [3, 4, 5]
    """
    return str(shape)


def format_data_range_for_ttk(data_range):
    """
    Format a single data range tuple for TTK.
    Handles nan/inf specially.
    """
    lo, hi = data_range
    if isinstance(lo, float):
        if math.isnan(lo):
            lo_str = "float('nan')"
        elif math.isinf(lo):
            lo_str = "float('-inf')" if lo < 0 else "float('inf')"
        else:
            lo_str = repr(lo)
    else:
        lo_str = repr(lo)

    if isinstance(hi, float):
        if math.isnan(hi):
            hi_str = "float('nan')"
        elif math.isinf(hi):
            hi_str = "float('-inf')" if hi < 0 else "float('inf')"
        else:
            hi_str = repr(hi)
    else:
        hi_str = repr(hi)

    return f"({lo_str}, {hi_str})"


def convert_row(row, idx):
    """
    Convert a single aclnn CSV row to TTK kernel format.

    Returns:
        (ttk_row_dict, skip_reason) -- if skip_reason is not None, this case was filtered out.
    """
    # Parse source fields
    testcase_name = row.get('testcase_name', '').strip()
    shapes = parse_tensor_view_shapes(row.get('tensor_view_shapes', ''))
    dtypes = parse_dtypes(row.get('tensor_dtypes', ''))
    attributes_raw = row.get('attributes', '').strip()
    data_ranges_raw = row.get('input_data_ranges', '').strip()

    if len(shapes) != 3 or len(dtypes) != 3:
        return None, f"Unexpected tensor count: shapes={len(shapes)}, dtypes={len(dtypes)}"

    # aclnn order: (gradOutput, self, out) -> kernel: (input_gradient, input_feature, output_backprops)
    grad_shape = shapes[0]   # gradOutput -> input_gradient
    self_shape = shapes[1]   # self -> input_feature
    out_shape = shapes[2]    # out -> output_backprops

    grad_dtype = dtypes[0]
    self_dtype = dtypes[1]
    out_dtype = dtypes[2]

    # Check broadcast: kernel requires all shapes identical
    if is_broadcast_case(grad_shape, self_shape, out_shape):
        return None, f"broadcast: grad={grad_shape}, self={self_shape}, out={out_shape}"

    # Parse attributes
    attrs = parse_attributes(attributes_raw)

    # Parse data ranges
    data_ranges = parse_data_ranges(data_ranges_raw)

    # Construct TTK testcase name
    ttk_name = testcase_name.replace('aclnnThresholdBackward', 'ThresholdGradV2D')

    # Input shapes: [input_gradient_shape, input_feature_shape]
    input_shapes_str = f"[{format_shape_for_ttk(grad_shape)}, {format_shape_for_ttk(self_shape)}]"

    # Output shapes: [output_backprops_shape]
    output_shapes_str = f"[{format_shape_for_ttk(out_shape)}]"

    # Attributes: {'threshold': value}
    attrs_str = json.dumps(attrs) if attrs else '{}'

    # Input data ranges: map from aclnn ranges
    # aclnn has 2 input data ranges: (range_for_gradOutput, range_for_self)
    if len(data_ranges) >= 2:
        range_grad = data_ranges[0]
        range_self = data_ranges[1]
        input_data_ranges_str = f"({format_data_range_for_ttk(range_grad)}, {format_data_range_for_ttk(range_self)})"
    elif len(data_ranges) == 1:
        input_data_ranges_str = f"({format_data_range_for_ttk(data_ranges[0])},)"
    else:
        input_data_ranges_str = "((-10, 10), (-10, 10))"

    # Precision tolerances based on output dtype (community standard: dual-thousand dual-ten-thousand)
    prec = PRECISION_MAP.get(out_dtype, '(0.001, 0.001)')
    precision_tolerances_str = f"({prec},)"

    # Dtypes
    input_dtypes_str = f"['{grad_dtype}', '{self_dtype}']"
    output_dtypes_str = f"['{out_dtype}']"

    # Formats (always ND)
    input_formats_str = "['ND', 'ND']"
    output_formats_str = "['ND']"

    # Feature classification columns
    shape_for_classification = out_shape  # use output shape for classification
    total_elems = compute_total_elements(shape_for_classification)
    empty = is_empty_tensor(shape_for_classification)

    inf_nan = is_inf_nan_case(data_ranges)
    align16 = is_align16(shape_for_classification)
    shape_size = classify_shape_size(shape_for_classification)
    one_core = is_one_core(shape_for_classification)
    full_core = is_full_core(shape_for_classification) and not one_core

    # multicore_tail: TRUE if multiple cores and total not evenly divisible
    # We estimate: if total > 1024 and not one_core
    multicore_tail = total_elems > 1024 and not empty
    # ub_tail: TRUE if total elements don't align to typical UB size
    ub_tail = (total_elems > 0) and (total_elems < 256 or total_elems % 256 != 0) and not empty
    # ub_cal_num: always TRUE (we have data to process)
    ub_cal_num = not empty

    ttk_row = {
        'testcase_name': ttk_name,
        'op_name': 'threshold_grad_v2_d',
        'input_shapes': input_shapes_str,
        'output_shapes': output_shapes_str,
        'attributes': attrs_str,
        'input_data_ranges': input_data_ranges_str,
        'precision_tolerances': precision_tolerances_str,
        'input_dtypes': input_dtypes_str,
        'output_dtypes': output_dtypes_str,
        'input_formats': input_formats_str,
        'output_formats': output_formats_str,
        'multicore_tail': str(multicore_tail).upper(),
        'ub_tail': str(ub_tail).upper(),
        'ub_cal_num': str(ub_cal_num).upper(),
        'full_core': str(full_core).upper(),
        'one_core': str(one_core).upper(),
        'inf_nan': str(inf_nan).upper(),
        'align16': str(align16).upper(),
        'shape_size': shape_size,
        'empty_tensor': str(empty).upper(),
    }

    return ttk_row, None


def main():
    src_csv = '/workspace/skills/plugins-official/ops-registry-invoke/operators/threshold_grad_v2d/tests/st/testcases/aclnnThresholdBackward_l1_functional.csv'
    dst_dir = '/workspace/cann_code_0525/ops-nn/activation/threshold_grad_v2_d/tests/st'

    os.makedirs(dst_dir, exist_ok=True)

    dst_csv = os.path.join(dst_dir, 'ttk_kernel_threshold_grad_v2_d_st.csv')
    broadcast_log = os.path.join(dst_dir, 'broadcast_filtered.log')

    converted = []
    filtered = []
    errors = []

    with open(src_csv, 'r', newline='') as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader):
            ttk_row, skip_reason = convert_row(row, idx)
            if skip_reason:
                filtered.append((row.get('testcase_name', f'row_{idx}'), skip_reason))
            elif ttk_row is None:
                errors.append((row.get('testcase_name', f'row_{idx}'), 'conversion error'))
            else:
                converted.append(ttk_row)

    # Write converted TTK CSV
    with open(dst_csv, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=TTK_COLUMNS)
        writer.writeheader()
        writer.writerows(converted)

    # Write broadcast filter log
    with open(broadcast_log, 'w') as f:
        f.write(f"# Broadcast-filtered cases from aclnn L1 CSV\n")
        f.write(f"# Total source cases: {len(converted) + len(filtered) + len(errors)}\n")
        f.write(f"# Converted: {len(converted)}\n")
        f.write(f"# Filtered (broadcast): {len(filtered)}\n")
        f.write(f"# Errors: {len(errors)}\n\n")
        for name, reason in filtered:
            f.write(f"{name}: {reason}\n")
        if errors:
            f.write(f"\n# Errors:\n")
            for name, reason in errors:
                f.write(f"{name}: {reason}\n")

    # Print summary
    print(f"=== Conversion Summary ===")
    print(f"Source:    {src_csv}")
    print(f"Target:    {dst_csv}")
    print(f"Total source cases:  {len(converted) + len(filtered) + len(errors)}")
    print(f"Converted:           {len(converted)}")
    print(f"Filtered (broadcast): {len(filtered)}")
    print(f"Errors:              {len(errors)}")

    # Dtype distribution
    dtype_counts = {}
    for row in converted:
        # Extract first input dtype
        dtypes_str = row['input_dtypes']
        dtype = dtypes_str.split("'")[1] if "'" in dtypes_str else 'unknown'
        dtype_counts[dtype] = dtype_counts.get(dtype, 0) + 1

    print(f"\nDtype distribution in converted cases:")
    for dtype, count in sorted(dtype_counts.items()):
        print(f"  {dtype}: {count}")

    # Feature distribution
    feature_counts = {
        'inf_nan': sum(1 for r in converted if r['inf_nan'] == 'TRUE'),
        'empty_tensor': sum(1 for r in converted if r['empty_tensor'] == 'TRUE'),
        'one_core': sum(1 for r in converted if r['one_core'] == 'TRUE'),
        'align16': sum(1 for r in converted if r['align16'] == 'TRUE'),
    }
    print(f"\nFeature distribution:")
    for feat, count in feature_counts.items():
        print(f"  {feat}: {count}")

    print(f"\nBroadcast filter log: {broadcast_log}")

    return 0


if __name__ == '__main__':
    sys.exit(main())
