"""
SoftplusV2 Precision Comparison Utility

Provides precision validation against golden reference values.
"""
import numpy as np
from dataclasses import dataclass
from typing import Optional


@dataclass
class PrecisionResult:
    """Result of precision comparison."""

    passed: bool
    max_abs_diff: float
    max_rel_diff: float
    num_mismatched: int
    total_elements: int
    atol_used: float
    rtol_used: float
    mismatch_indices: Optional[np.ndarray] = None

    @property
    def match_rate(self) -> float:
        if self.total_elements == 0:
            return 1.0
        return 1.0 - (self.num_mismatched / self.total_elements)

    def summary(self) -> str:
        status = "PASS" if self.passed else "FAIL"
        return (
            f"[{status}] match_rate={self.match_rate:.6f} "
            f"max_abs_diff={self.max_abs_diff:.8e} "
            f"max_rel_diff={self.max_rel_diff:.8e} "
            f"mismatched={self.num_mismatched}/{self.total_elements} "
            f"atol={self.atol_used} rtol={self.rtol_used}"
        )


def compare_precision(
    actual: np.ndarray,
    expected: np.ndarray,
    atol: float = 0.0001,
    rtol: float = 0.0001,
) -> PrecisionResult:
    """
    Compare actual output against golden expected values.

    Uses numpy.allclose logic with detailed reporting.

    Args:
        actual: Actual output array.
        expected: Golden reference array.
        atol: Absolute tolerance.
        rtol: Relative tolerance.

    Returns:
        PrecisionResult with detailed comparison info.
    """
    if actual.shape != expected.shape:
        raise ValueError(
            f"Shape mismatch: actual={actual.shape}, expected={expected.shape}"
        )

    # Both to fp32 for comparison
    actual_f32 = actual.astype(np.float32).flatten()
    expected_f32 = expected.astype(np.float32).flatten()

    total = actual_f32.size

    if total == 0:
        return PrecisionResult(
            passed=True,
            max_abs_diff=0.0,
            max_rel_diff=0.0,
            num_mismatched=0,
            total_elements=0,
            atol_used=atol,
            rtol_used=rtol,
        )

    # Handle NaN: NaN in both is considered a match
    both_nan = np.isnan(actual_f32) & np.isnan(expected_f32)
    either_nan = np.isnan(actual_f32) | np.isnan(expected_f32)
    nan_mismatch = either_nan & ~both_nan

    # Handle Inf: same inf sign is a match
    both_inf = np.isinf(actual_f32) & np.isinf(expected_f32)
    same_sign_inf = both_inf & (np.sign(actual_f32) == np.sign(expected_f32))
    either_inf = np.isinf(actual_f32) | np.isinf(expected_f32)
    inf_mismatch = either_inf & ~same_sign_inf

    # Compute differences for finite elements
    finite_mask = ~either_nan & ~either_inf
    abs_diff = np.zeros_like(actual_f32)
    rel_diff = np.zeros_like(actual_f32)

    if np.any(finite_mask):
        abs_diff[finite_mask] = np.abs(actual_f32[finite_mask] - expected_f32[finite_mask])
        with np.errstate(divide="ignore", invalid="ignore"):
            denominator = np.abs(expected_f32[finite_mask])
            rel_diff[finite_mask] = np.where(
                denominator > 0,
                abs_diff[finite_mask] / denominator,
                0.0,
            )

    # allclose check: |actual - expected| <= atol + rtol * |expected|
    within_tol = abs_diff <= (atol + rtol * np.abs(expected_f32))

    # Combine: finite elements within tolerance, nan matches, inf matches
    element_pass = np.zeros(total, dtype=bool)
    element_pass[finite_mask] = within_tol[finite_mask]
    element_pass[both_nan] = True
    element_pass[same_sign_inf] = True

    mismatch_mask = ~element_pass
    num_mismatched = int(np.sum(mismatch_mask))

    max_abs = float(np.max(abs_diff)) if np.any(finite_mask) else 0.0
    max_rel = float(np.max(rel_diff)) if np.any(finite_mask) else 0.0

    return PrecisionResult(
        passed=(num_mismatched == 0),
        max_abs_diff=max_abs,
        max_rel_diff=max_rel,
        num_mismatched=num_mismatched,
        total_elements=total,
        atol_used=atol,
        rtol_used=rtol,
        mismatch_indices=np.where(mismatch_mask)[0] if num_mismatched > 0 else None,
    )
