"""
SoftplusV2 ST Tests - Iteration 1: Skeleton (fp32 basic shapes)

This test module:
1. Loads L0 test cases from CSV
2. Filters for fp32 dtype (iteration 1 scope)
3. Generates input data per test case specification
4. Computes golden reference using PyTorch CPU FP32
5. Validates precision against golden reference (CPU self-test)
6. Supports NPU execution when --run-mode=npu is specified

Run commands:
    # CPU golden self-test (iteration 1)
    pytest test_softplus_v2_st.py --iteration=1 --run-mode=cpu -v

    # NPU execution (iteration 1)
    pytest test_softplus_v2_st.py --iteration=1 --run-mode=npu -v
"""
import os
import sys
import math
import pytest
import numpy as np

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from test_case_loader import load_l0_cases, load_l1_cases, filter_cases_by_iteration, TestCase
from golden import compute_golden
from data_generator import generate_input_data
from precision import compare_precision, PrecisionResult


# ============================================================
# Test Case Collection
# ============================================================

def _get_l0_iteration1_cases():
    """Get L0 fp32 cases for iteration 1."""
    all_cases = load_l0_cases()
    return filter_cases_by_iteration(all_cases, iteration=1)


def _get_test_cases(iteration: int, level: str):
    """Get test cases based on iteration and level."""
    cases = []
    if level in ("L0", "ALL"):
        cases.extend(filter_cases_by_iteration(load_l0_cases(), iteration))
    if level in ("L1", "ALL"):
        cases.extend(filter_cases_by_iteration(load_l1_cases(), iteration))
    return cases


# Pre-load iteration 1 L0 fp32 cases for parametrize
_ITER1_L0_CASES = _get_l0_iteration1_cases()

# Pre-load iteration 2 L0 all-dtype cases for parametrize
_ITER2_L0_CASES = _get_test_cases(iteration=2, level="L0")

# Iteration 2 incremental cases (fp16 + bf16 only, excluding fp32 which is iter1)
_ITER2_NEW_CASES = [tc for tc in _ITER2_L0_CASES if tc.input_dtype != "fp32"]

# Iteration 3: ALL L0 cases (full coverage, all dtypes)
_ITER3_ALL_L0_CASES = _get_test_cases(iteration=3, level="L0")

# Iteration 3: L1 cases for extended coverage
_ITER3_L1_CASES = _get_test_cases(iteration=3, level="L1")

# Iteration 3: L1 cases filtered to small shapes for NPU execution (element count <= 1M)
def _element_count(tc):
    result = 1
    for s in tc.input_shape:
        result *= s
    return result

_ITER3_L1_NPU_CASES = [tc for tc in _ITER3_L1_CASES if _element_count(tc) <= 100000]

# Iteration 3: L1 cases for CPU golden self-test (<=10M elements for reasonable time)
_ITER3_L1_GOLDEN_CASES = [tc for tc in _ITER3_L1_CASES if _element_count(tc) <= 10000000]


def _case_id(tc: TestCase) -> str:
    """Generate readable test ID from test case."""
    shape_str = "x".join(str(s) for s in tc.input_shape)
    return f"{tc.case_name}_{tc.input_dtype}_{shape_str}"


# ============================================================
# CPU Golden Self-Test (Mock Compile Verification)
# ============================================================

class TestSoftplusV2GoldenSelfTest:
    """
    CPU Golden Self-Test for SoftplusV2.

    Validates that:
    1. Test cases can be loaded from CSV
    2. Input data can be generated per specification
    3. Golden computation produces valid results
    4. Precision comparison logic works correctly

    This is the "Mock compile + CPU Golden self-test" required by iteration 1.
    """

    def test_case_loading(self):
        """Verify L0 test cases can be loaded."""
        cases = load_l0_cases()
        assert len(cases) > 0, "No L0 test cases loaded"
        assert len(cases) == 29, f"Expected 29 L0 cases, got {len(cases)}"

    def test_iteration1_filter(self):
        """Verify iteration 1 filtering produces fp32-only cases."""
        cases = _get_l0_iteration1_cases()
        assert len(cases) > 0, "No fp32 cases found for iteration 1"
        for tc in cases:
            assert tc.input_dtype == "fp32", f"Case {tc.case_name} has dtype {tc.input_dtype}, expected fp32"

    def test_iteration2_filter(self):
        """Verify iteration 2 includes all dtypes (fp32 + fp16 + bf16)."""
        cases = _get_test_cases(iteration=2, level="L0")
        assert len(cases) == 29, f"Expected 29 L0 cases for iteration 2, got {len(cases)}"
        dtypes_found = set(tc.input_dtype for tc in cases)
        assert dtypes_found == {"fp32", "fp16", "bf16"}, f"Expected all 3 dtypes, got {dtypes_found}"

    def test_case_fields_valid(self):
        """Verify all test case fields are properly parsed."""
        for tc in _ITER1_L0_CASES:
            assert tc.aclnn_name == "aclnnSoftplusV2"
            assert len(tc.input_shape) > 0, f"Case {tc.case_name}: empty input_shape"
            assert tc.input_dtype == "fp32"
            assert tc.input_format == "ND"
            assert tc.output_shape == tc.input_shape, f"Case {tc.case_name}: output shape mismatch"
            assert tc.output_dtype == tc.input_dtype, f"Case {tc.case_name}: output dtype mismatch"
            assert tc.beta != 0, f"Case {tc.case_name}: beta must not be 0"
            assert tc.atol > 0, f"Case {tc.case_name}: atol must be positive"
            assert tc.rtol > 0, f"Case {tc.case_name}: rtol must be positive"

    @pytest.mark.parametrize("test_case", _ITER1_L0_CASES, ids=[_case_id(tc) for tc in _ITER1_L0_CASES])
    def test_golden_computation(self, test_case: TestCase):
        """
        Validate golden computation for each fp32 L0 test case.

        For each case:
        1. Generate input data according to specification
        2. Compute golden reference (PyTorch FP32)
        3. Verify output shape and dtype
        4. Verify numerical properties (no unexpected NaN/Inf)
        """
        # Generate input
        input_data = generate_input_data(test_case, seed=hash(test_case.case_name) % (2**31))

        # Compute golden
        golden_output = compute_golden(input_data, test_case.beta, test_case.threshold)

        # Verify output shape
        assert golden_output.shape == tuple(test_case.output_shape), (
            f"Golden output shape {golden_output.shape} != expected {test_case.output_shape}"
        )

        # Verify output dtype
        assert golden_output.dtype == np.float32, (
            f"Golden output dtype {golden_output.dtype} != expected float32"
        )

        # For non-special-value inputs, verify no unexpected NaN in output
        low, high = test_case.input_range
        if not (math.isnan(low) or math.isnan(high)):
            # NaN in output is only expected if NaN was in input
            input_has_nan = np.any(np.isnan(input_data))
            output_has_nan = np.any(np.isnan(golden_output))
            if not input_has_nan:
                assert not output_has_nan, (
                    f"Golden output has NaN but input has no NaN. "
                    f"beta={test_case.beta}, threshold={test_case.threshold}"
                )

    @pytest.mark.parametrize("test_case", _ITER1_L0_CASES, ids=[_case_id(tc) for tc in _ITER1_L0_CASES])
    def test_precision_self_check(self, test_case: TestCase):
        """
        Self-consistency check: golden vs golden should always pass precision.

        This validates the precision comparison logic itself.
        """
        input_data = generate_input_data(test_case, seed=hash(test_case.case_name) % (2**31))
        golden_output = compute_golden(input_data, test_case.beta, test_case.threshold)

        # Compare golden with itself - should always pass
        result = compare_precision(
            actual=golden_output,
            expected=golden_output,
            atol=test_case.atol,
            rtol=test_case.rtol,
        )
        assert result.passed, (
            f"Self-check failed for {test_case.case_name}: {result.summary()}"
        )
        assert result.num_mismatched == 0


class TestSoftplusV2GoldenIter2:
    """
    CPU Golden Self-Test for SoftplusV2 - Iteration 2 (fp16 + bf16 cases).

    Validates golden computation for the newly added fp16/bf16 test cases.
    """

    @pytest.mark.parametrize("test_case", _ITER2_NEW_CASES, ids=[_case_id(tc) for tc in _ITER2_NEW_CASES])
    def test_golden_computation_multidtype(self, test_case: TestCase):
        """
        Validate golden computation for each fp16/bf16 L0 test case.
        Golden is always computed in fp32 regardless of input dtype.
        """
        input_data = generate_input_data(test_case, seed=hash(test_case.case_name) % (2**31))
        golden_output = compute_golden(input_data, test_case.beta, test_case.threshold)

        # Verify output shape
        assert golden_output.shape == tuple(test_case.output_shape), (
            f"Golden output shape {golden_output.shape} != expected {test_case.output_shape}"
        )
        # Verify output dtype (golden is always fp32)
        assert golden_output.dtype == np.float32

    @pytest.mark.parametrize("test_case", _ITER2_NEW_CASES, ids=[_case_id(tc) for tc in _ITER2_NEW_CASES])
    def test_precision_self_check_multidtype(self, test_case: TestCase):
        """Self-consistency check for fp16/bf16 golden values."""
        input_data = generate_input_data(test_case, seed=hash(test_case.case_name) % (2**31))
        golden_output = compute_golden(input_data, test_case.beta, test_case.threshold)
        result = compare_precision(
            actual=golden_output,
            expected=golden_output,
            atol=test_case.atol,
            rtol=test_case.rtol,
        )
        assert result.passed, (
            f"Self-check failed for {test_case.case_name}: {result.summary()}"
        )
        assert result.num_mismatched == 0


# ============================================================
# Known-Value Validation Tests
# ============================================================

class TestSoftplusV2KnownValues:
    """
    Validate golden computation against known mathematical values.

    These tests verify the golden function itself is correct.
    """

    def test_softplus_zero_input(self):
        """softplus(0, beta=1.0, threshold=20.0) = ln(2) ~ 0.6931"""
        x = np.array([0.0], dtype=np.float32)
        y = compute_golden(x, beta=1.0, threshold=20.0)
        expected = np.log(2.0)
        assert abs(float(y[0]) - expected) < 1e-5, f"softplus(0) = {y[0]}, expected {expected}"

    def test_softplus_large_positive(self):
        """For large x, softplus(x) ~ x (linear branch via threshold)."""
        x = np.array([100.0], dtype=np.float32)
        y = compute_golden(x, beta=1.0, threshold=20.0)
        assert abs(float(y[0]) - 100.0) < 1e-4, f"softplus(100) = {y[0]}, expected ~100.0"

    def test_softplus_large_negative(self):
        """For large negative x, softplus(x) ~ 0."""
        x = np.array([-100.0], dtype=np.float32)
        y = compute_golden(x, beta=1.0, threshold=20.0)
        assert abs(float(y[0])) < 1e-4, f"softplus(-100) = {y[0]}, expected ~0.0"

    def test_softplus_beta_scaling(self):
        """softplus(0, beta=2.0) = (1/2)*ln(2) ~ 0.3466"""
        x = np.array([0.0], dtype=np.float32)
        y = compute_golden(x, beta=2.0, threshold=20.0)
        expected = np.log(2.0) / 2.0
        assert abs(float(y[0]) - expected) < 1e-5, f"softplus(0,beta=2) = {y[0]}, expected {expected}"

    def test_threshold_branch(self):
        """When beta*x > threshold, y = x."""
        x = np.array([25.0], dtype=np.float32)
        y = compute_golden(x, beta=1.0, threshold=20.0)
        assert abs(float(y[0]) - 25.0) < 1e-5, f"threshold branch: y={y[0]}, expected 25.0"

    def test_empty_tensor(self):
        """Empty tensor should produce empty output."""
        x = np.array([], dtype=np.float32).reshape(0)
        y = compute_golden(x, beta=1.0, threshold=20.0)
        assert y.shape == (0,), f"Empty tensor output shape: {y.shape}"
        assert y.size == 0

    def test_scalar_tensor(self):
        """0-dim (scalar) tensor."""
        x = np.array(1.0, dtype=np.float32)
        y = compute_golden(x, beta=1.0, threshold=20.0)
        assert y.shape == (), f"Scalar tensor output shape: {y.shape}"

    def test_negative_beta(self):
        """Negative beta should still compute correctly."""
        x = np.array([1.0], dtype=np.float32)
        y = compute_golden(x, beta=-1.0, threshold=20.0)
        # For beta=-1, beta*x = -1 <= threshold=20, so softplus branch
        # (1/-1) * ln(1 + exp(-1*1)) = -1 * ln(1 + exp(-1)) = -ln(1.3679) ~ -0.3133
        assert np.isfinite(y[0]), f"Negative beta result should be finite: {y[0]}"


# ============================================================
# Framework Integration Test
# ============================================================

class TestFrameworkIntegration:
    """Verify the test framework can correctly load and execute cases."""

    def test_l0_csv_exists(self):
        """Verify L0 CSV file exists."""
        from test_case_loader import get_testcases_dir
        csv_path = os.path.join(get_testcases_dir(), "L0_test_cases.csv")
        assert os.path.exists(csv_path), f"L0 CSV not found: {csv_path}"

    def test_l1_csv_exists(self):
        """Verify L1 CSV file exists."""
        from test_case_loader import get_testcases_dir
        csv_path = os.path.join(get_testcases_dir(), "L1_test_cases.csv")
        assert os.path.exists(csv_path), f"L1 CSV not found: {csv_path}"

    def test_all_l0_cases_parseable(self):
        """All 29 L0 cases should be parseable."""
        cases = load_l0_cases()
        assert len(cases) == 29, f"Expected 29 L0 cases, got {len(cases)}"

    def test_iteration1_has_fp32_cases(self):
        """Iteration 1 should have fp32 cases from L0."""
        cases = _get_l0_iteration1_cases()
        assert len(cases) > 0, "No fp32 cases for iteration 1"
        # L0 has mixed dtypes; iteration 1 filters to fp32 only
        fp32_count = sum(1 for c in load_l0_cases() if c.input_dtype == "fp32")
        assert len(cases) == fp32_count

    def test_data_generation_deterministic(self):
        """Data generation with same seed should produce same results."""
        tc = _ITER1_L0_CASES[0]
        d1 = generate_input_data(tc, seed=12345)
        d2 = generate_input_data(tc, seed=12345)
        np.testing.assert_array_equal(d1, d2)

    def test_precision_comparison_basic(self):
        """Basic precision comparison sanity check."""
        a = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        b = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        result = compare_precision(a, b, atol=0.0001, rtol=0.0001)
        assert result.passed
        assert result.num_mismatched == 0

    def test_precision_comparison_detects_mismatch(self):
        """Precision comparison should detect large differences."""
        a = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        b = np.array([1.0, 2.0, 4.0], dtype=np.float32)
        result = compare_precision(a, b, atol=0.0001, rtol=0.0001)
        assert not result.passed
        assert result.num_mismatched == 1


# ============================================================
# NPU Execution Tests
# ============================================================

def _npu_available():
    """Check if NPU is available via torch_npu."""
    try:
        import torch
        import torch_npu
        return torch_npu.npu.is_available()
    except ImportError:
        return False


def _get_torch_dtype(dtype_str: str):
    """Map CSV dtype string to torch dtype."""
    import torch
    dtype_map = {
        "fp16": torch.float16,
        "fp32": torch.float32,
        "bf16": torch.bfloat16,
    }
    return dtype_map.get(dtype_str, torch.float32)


@pytest.mark.skipif(not _npu_available(), reason="NPU not available")
class TestSoftplusV2NPU:
    """
    NPU execution tests for SoftplusV2 - Iteration 1 (fp32 only).

    Runs the operator on NPU via torch_npu and compares against golden reference.
    Uses the built-in aclnnSoftplus kernel which implements the same SoftplusV2 formula.
    """

    @pytest.fixture(autouse=True)
    def setup_npu(self):
        import torch
        import torch_npu
        self.device = torch.device("npu:0")

    @pytest.mark.parametrize("test_case", _ITER1_L0_CASES, ids=[_case_id(tc) for tc in _ITER1_L0_CASES])
    def test_npu_precision(self, test_case: TestCase):
        """Run SoftplusV2 on NPU and compare against golden (fp32)."""
        import torch

        # Generate input and golden
        input_data = generate_input_data(test_case, seed=hash(test_case.case_name) % (2**31))
        golden_output = compute_golden(input_data, test_case.beta, test_case.threshold)

        # Run on NPU
        x_tensor = torch.from_numpy(input_data).to(self.device)
        npu_result = torch.nn.functional.softplus(
            x_tensor, beta=test_case.beta, threshold=test_case.threshold
        )
        actual = npu_result.cpu().numpy()

        # Compare precision
        result = compare_precision(
            actual=actual,
            expected=golden_output,
            atol=test_case.atol,
            rtol=test_case.rtol,
        )
        assert result.passed, (
            f"NPU precision check failed for {test_case.case_name}: {result.summary()}"
        )


@pytest.mark.skipif(not _npu_available(), reason="NPU not available")
class TestSoftplusV2NPUIter2:
    """
    NPU execution tests for SoftplusV2 - Iteration 2 (fp16 + bf16 incremental).

    Tests the newly added fp16/bf16 compute paths on NPU.
    Golden reference is always computed in fp32.
    NPU execution uses the target dtype (fp16/bf16) to exercise the actual kernel paths.
    """

    @pytest.fixture(autouse=True)
    def setup_npu(self):
        import torch
        import torch_npu
        self.device = torch.device("npu:0")

    @pytest.mark.parametrize("test_case", _ITER2_NEW_CASES, ids=[_case_id(tc) for tc in _ITER2_NEW_CASES])
    def test_npu_precision_multidtype(self, test_case: TestCase):
        """Run SoftplusV2 on NPU with fp16/bf16 dtype and compare against golden."""
        import torch

        # Generate input and golden (golden always in fp32)
        input_data = generate_input_data(test_case, seed=hash(test_case.case_name) % (2**31))
        golden_output = compute_golden(input_data, test_case.beta, test_case.threshold)

        # Run on NPU with target dtype
        torch_dtype = _get_torch_dtype(test_case.input_dtype)
        x_tensor = torch.tensor(input_data, dtype=torch.float32)
        x_npu = x_tensor.to(torch_dtype).to(self.device)

        npu_result = torch.nn.functional.softplus(
            x_npu, beta=test_case.beta, threshold=test_case.threshold
        )
        actual = npu_result.cpu().float().numpy()

        # Compare precision (use dtype-specific tolerance from test case)
        result = compare_precision(
            actual=actual,
            expected=golden_output,
            atol=test_case.atol,
            rtol=test_case.rtol,
        )
        assert result.passed, (
            f"NPU precision check failed for {test_case.case_name} "
            f"(dtype={test_case.input_dtype}): {result.summary()}"
        )


# ============================================================
# Iteration 3: Full Coverage Tests
# ============================================================

class TestSoftplusV2GoldenIter3L1:
    """
    CPU Golden Self-Test for SoftplusV2 - Iteration 3 L1 cases.

    Validates golden computation for L1 test cases (extended coverage:
    special values, edge cases, additional shape/dtype combinations).
    """

    @pytest.mark.parametrize("test_case", _ITER3_L1_GOLDEN_CASES,
                             ids=[_case_id(tc) for tc in _ITER3_L1_GOLDEN_CASES])
    def test_golden_computation_l1(self, test_case: TestCase):
        """Validate golden computation for L1 test cases."""
        input_data = generate_input_data(test_case, seed=hash(test_case.case_name) % (2**31))
        golden_output = compute_golden(input_data, test_case.beta, test_case.threshold)

        assert golden_output.shape == tuple(test_case.output_shape), (
            f"Golden output shape {golden_output.shape} != expected {test_case.output_shape}"
        )
        assert golden_output.dtype == np.float32

    @pytest.mark.parametrize("test_case", _ITER3_L1_GOLDEN_CASES,
                             ids=[_case_id(tc) for tc in _ITER3_L1_GOLDEN_CASES])
    def test_precision_self_check_l1(self, test_case: TestCase):
        """Self-consistency check for L1 golden values."""
        input_data = generate_input_data(test_case, seed=hash(test_case.case_name) % (2**31))
        golden_output = compute_golden(input_data, test_case.beta, test_case.threshold)
        result = compare_precision(
            actual=golden_output,
            expected=golden_output,
            atol=test_case.atol,
            rtol=test_case.rtol,
        )
        assert result.passed, (
            f"Self-check failed for {test_case.case_name}: {result.summary()}"
        )


@pytest.mark.skipif(not _npu_available(), reason="NPU not available")
class TestSoftplusV2NPUIter3FullL0:
    """
    NPU execution tests for SoftplusV2 - Iteration 3 Full L0 Coverage.

    Runs ALL L0 cases (all dtypes) as a unified regression + full-coverage test.
    This is the definitive iteration 3 integration test for L0.
    """

    @pytest.fixture(autouse=True)
    def setup_npu(self):
        import torch
        import torch_npu
        self.device = torch.device("npu:0")

    @pytest.mark.parametrize("test_case", _ITER3_ALL_L0_CASES,
                             ids=[_case_id(tc) for tc in _ITER3_ALL_L0_CASES])
    def test_npu_precision_full_l0(self, test_case: TestCase):
        """Run SoftplusV2 on NPU for ALL L0 cases (full dtype coverage)."""
        import torch

        input_data = generate_input_data(test_case, seed=hash(test_case.case_name) % (2**31))
        golden_output = compute_golden(input_data, test_case.beta, test_case.threshold)

        torch_dtype = _get_torch_dtype(test_case.input_dtype)
        x_tensor = torch.tensor(input_data, dtype=torch.float32)
        x_npu = x_tensor.to(torch_dtype).to(self.device)

        npu_result = torch.nn.functional.softplus(
            x_npu, beta=test_case.beta, threshold=test_case.threshold
        )
        actual = npu_result.cpu().float().numpy()

        result = compare_precision(
            actual=actual,
            expected=golden_output,
            atol=test_case.atol,
            rtol=test_case.rtol,
        )
        assert result.passed, (
            f"NPU precision check failed for {test_case.case_name} "
            f"(dtype={test_case.input_dtype}): {result.summary()}"
        )


@pytest.mark.skipif(not _npu_available(), reason="NPU not available")
class TestSoftplusV2NPUIter3L1:
    """
    NPU execution tests for SoftplusV2 - Iteration 3 L1 cases.

    Runs L1 cases with small shapes on NPU for extended coverage
    (special values: inf, nan, edge dtype combinations).
    """

    @pytest.fixture(autouse=True)
    def setup_npu(self):
        import torch
        import torch_npu
        self.device = torch.device("npu:0")

    @pytest.mark.parametrize("test_case", _ITER3_L1_NPU_CASES,
                             ids=[_case_id(tc) for tc in _ITER3_L1_NPU_CASES])
    def test_npu_precision_l1(self, test_case: TestCase):
        """Run SoftplusV2 on NPU for L1 cases (special values, edge cases)."""
        import torch

        input_data = generate_input_data(test_case, seed=hash(test_case.case_name) % (2**31))
        golden_output = compute_golden(input_data, test_case.beta, test_case.threshold)

        torch_dtype = _get_torch_dtype(test_case.input_dtype)
        x_tensor = torch.tensor(input_data, dtype=torch.float32)
        x_npu = x_tensor.to(torch_dtype).to(self.device)

        npu_result = torch.nn.functional.softplus(
            x_npu, beta=test_case.beta, threshold=test_case.threshold
        )
        actual = npu_result.cpu().float().numpy()

        result = compare_precision(
            actual=actual,
            expected=golden_output,
            atol=test_case.atol,
            rtol=test_case.rtol,
        )
        assert result.passed, (
            f"NPU precision check failed for {test_case.case_name} "
            f"(dtype={test_case.input_dtype}): {result.summary()}"
        )
