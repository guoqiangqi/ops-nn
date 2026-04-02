"""
SoftplusV2 Test Case Loader

Parses L0/L1 test case CSV files and generates test parameters.
Handles the specific CSV format used by the test design phase.
"""
import ast
import csv
import os
from dataclasses import dataclass, field
from typing import List, Optional, Tuple


@dataclass
class TestCase:
    """Represents a single SoftplusV2 test case."""

    aclnn_name: str
    case_name: str
    input_shape: List[int]
    input_range: List[float]  # [low, high]
    input_dtype: str  # 'fp16', 'fp32', 'bf16'
    input_format: str  # 'ND'
    output_shape: List[int]
    output_dtype: str
    output_format: str
    beta: float
    threshold: float
    precision_tolerance: str = ""
    # Parsed precision values
    atol: float = 0.0
    rtol: float = 0.0

    def __post_init__(self):
        """Parse precision tolerance after init."""
        if self.precision_tolerance and not self.atol:
            self._parse_precision()
        if not self.atol:
            self._set_default_precision()
        # Apply dtype-specific minimum tolerance floor.
        # BF16 has only 7-bit mantissa (step size ~0.0078 around 1.0), so the
        # generic CSV tolerance of 0.001/0.001 is too tight for bf16-vs-fp32
        # golden comparisons.  Use 0.004 as the floor.
        self._apply_dtype_tolerance_floor()

    def _parse_precision(self):
        """Parse precision_tolerance field like '((0.001,0.001,999999,0.001,0),)'."""
        try:
            parsed = ast.literal_eval(self.precision_tolerance)
            if isinstance(parsed, tuple) and len(parsed) > 0:
                inner = parsed[0]
                if isinstance(inner, tuple) and len(inner) >= 2:
                    self.atol = float(inner[0])
                    self.rtol = float(inner[1])
        except (ValueError, SyntaxError):
            self._set_default_precision()

    def _set_default_precision(self):
        """Set default precision based on dtype."""
        dtype_precision = {
            "fp16": (0.001, 0.001),
            "fp32": (0.0001, 0.0001),
            "bf16": (0.004, 0.004),
        }
        self.atol, self.rtol = dtype_precision.get(self.input_dtype, (0.001, 0.001))

    def _apply_dtype_tolerance_floor(self):
        """Apply minimum tolerance floor based on dtype.

        BF16 has 7-bit mantissa (vs FP16's 10-bit), giving a quantization step
        of ~0.0078 near 1.0.  When comparing bf16 NPU output against fp32
        golden, errors up to ~0.004 are expected from quantization alone.
        """
        dtype_floor = {
            "bf16": (0.004, 0.004),
        }
        if self.input_dtype in dtype_floor:
            floor_atol, floor_rtol = dtype_floor[self.input_dtype]
            self.atol = max(self.atol, floor_atol)
            self.rtol = max(self.rtol, floor_rtol)


def _parse_shape(shape_str: str) -> List[int]:
    """Parse shape string like '[[4, 331, 13, 4]]' to list of ints."""
    try:
        parsed = ast.literal_eval(shape_str)
        if isinstance(parsed, list) and len(parsed) > 0:
            if isinstance(parsed[0], list):
                return parsed[0]
            return parsed
        return parsed
    except (ValueError, SyntaxError):
        return []


def _parse_range(range_str: str) -> List[float]:
    """Parse range string like '[[-1, 1]]' or \"[['inf', 'inf']]\" to [low, high]."""
    try:
        parsed = ast.literal_eval(range_str)
        if isinstance(parsed, list) and len(parsed) > 0:
            inner = parsed[0] if isinstance(parsed[0], list) else parsed
            low = inner[0]
            high = inner[1] if len(inner) > 1 else inner[0]
            # Handle string special values
            if isinstance(low, str):
                low = float(low)
            if isinstance(high, str):
                high = float(high)
            return [float(low), float(high)]
    except (ValueError, SyntaxError):
        pass
    return [0.0, 1.0]


def _parse_dtype(dtype_str: str) -> str:
    """Parse dtype string like \"['fp32']\" to 'fp32'."""
    try:
        parsed = ast.literal_eval(dtype_str)
        if isinstance(parsed, list) and len(parsed) > 0:
            return parsed[0]
    except (ValueError, SyntaxError):
        pass
    return dtype_str


def _parse_format(format_str: str) -> str:
    """Parse format string like \"['ND']\" to 'ND'."""
    try:
        parsed = ast.literal_eval(format_str)
        if isinstance(parsed, list) and len(parsed) > 0:
            return parsed[0]
    except (ValueError, SyntaxError):
        pass
    return format_str


def load_test_cases(csv_path: str) -> List[TestCase]:
    """
    Load test cases from CSV file.

    Args:
        csv_path: Path to CSV file (L0_test_cases.csv or L1_test_cases.csv).

    Returns:
        List of TestCase objects.
    """
    cases = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                tc = TestCase(
                    aclnn_name=row.get("aclnn_name", ""),
                    case_name=row.get("case_name", ""),
                    input_shape=_parse_shape(row.get("input_tensor_shape", "[]")),
                    input_range=_parse_range(row.get("input_tensor_range", "[[0,1]]")),
                    input_dtype=_parse_dtype(row.get("input_tensor_dtype", "fp32")),
                    input_format=_parse_format(row.get("input_tensor_format", "ND")),
                    output_shape=_parse_shape(row.get("output_tensor_shape", "[]")),
                    output_dtype=_parse_dtype(row.get("output_tensor_dtype", "fp32")),
                    output_format=_parse_format(row.get("output_tensor_format", "ND")),
                    beta=float(row.get("attr_value", "1.0")),
                    threshold=float(row.get("attr_value.1", "20.0")),
                    precision_tolerance=row.get("precision_tolerance", ""),
                )
                cases.append(tc)
            except (ValueError, KeyError) as e:
                print(f"Warning: Failed to parse row {row.get('case_name', 'unknown')}: {e}")
                continue
    return cases


def filter_cases_by_dtype(cases: List[TestCase], dtypes: List[str]) -> List[TestCase]:
    """Filter test cases by dtype."""
    return [c for c in cases if c.input_dtype in dtypes]


def filter_cases_by_iteration(cases: List[TestCase], iteration: int) -> List[TestCase]:
    """
    Filter test cases based on iteration requirements.

    Iteration 1: fp32 only (basic shape + single dtype)
    Iteration 2: fp32 + fp16 + bf16, multiple shapes
    Iteration 3: All cases (full coverage)
    """
    if iteration == 1:
        return filter_cases_by_dtype(cases, ["fp32"])
    elif iteration == 2:
        return cases  # All dtypes from L0
    else:
        return cases  # Full coverage


def get_testcases_dir() -> str:
    """Get the path to the testcases directory."""
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "testcases")


def load_l0_cases() -> List[TestCase]:
    """Load L0 test cases."""
    csv_path = os.path.join(get_testcases_dir(), "L0_test_cases.csv")
    return load_test_cases(csv_path)


def load_l1_cases() -> List[TestCase]:
    """Load L1 test cases."""
    csv_path = os.path.join(get_testcases_dir(), "L1_test_cases.csv")
    return load_test_cases(csv_path)
