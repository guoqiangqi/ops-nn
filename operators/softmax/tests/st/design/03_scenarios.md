# Softmax Test Scenario Enumeration

## Overview

This document enumerates all test scenarios for the Softmax operator based on the parameter specifications and functional requirements.

## Parameter Summary

| Parameter | Type | Range | Notes |
|-----------|------|-------|-------|
| x | aclTensor | ND format, dim 1-8 | float16/float32/bfloat16 |
| dim | int64_t | [-rank, rank-1] | Normalization dimension |
| y | aclTensor | Same shape/dtype as x | Output tensor |

## Test Scenarios

### S1: Basic Functionality

**Description**: Verify softmax produces correct probability distribution

**Scenarios**:
- S1.1: Simple 2D tensor, dim=-1 (default)
- S1.2: Simple 2D tensor, dim=0
- S1.3: Simple 2D tensor, dim=1
- S1.4: 3D tensor, different dim values
- S1.5: Output sum to 1 along specified dimension

### S2: Data Type Coverage

**Description**: Verify all supported data types work correctly

**Scenarios**:
- S2.1: float16 input/output
- S2.2: float32 input/output
- S2.3: bfloat16 input/output

### S3: Dimension Coverage

**Description**: Verify different tensor ranks and dimension values

**Scenarios**:
- S3.1: 1D tensor (vector)
- S3.2: 2D tensor (matrix)
- S3.3: 3D tensor
- S3.4: 4D tensor
- S3.5: 5D tensor
- S3.6: 8D tensor (maximum rank)
- S3.7: dim = -1 (last dimension)
- S3.8: dim = -rank (first dimension via negative indexing)
- S3.9: dim = 0 (first dimension)
- S3.10: dim = rank-1 (last dimension)

### S4: Special Values

**Description**: Verify handling of special floating-point values

**Scenarios**:
- S4.1: Input contains +inf
  - Expected: exp(+inf) dominates, other values become 0
- S4.2: Input contains -inf
  - Expected: exp(-inf) = 0
- S4.3: Input contains NaN
  - Expected: Output contains NaN (propagation)
- S4.4: All elements are +inf
  - Expected: All outputs are NaN (inf/inf)
- S4.5: All elements are -inf
  - Expected: All outputs are NaN (0/0 after exp)
- S4.6: All elements are 0
  - Expected: All outputs are 1/N (uniform distribution)
- S4.7: Very large positive values (near fp16/bf16 max)
  - Expected: max-shift handles overflow correctly
- S4.8: Very large negative values (near fp16/bf16 min)
  - Expected: exp values become 0, output becomes uniform or sparse

### S5: Numerical Stability

**Description**: Verify max-shift numerical stability technique

**Scenarios**:
- S5.1: Large value range (e.g., [-1000, 1000])
  - Expected: No overflow in exp calculation
- S5.2: Mixed positive and negative values
  - Expected: Correct probability distribution
- S5.3: All values identical
  - Expected: Uniform distribution (1/N)
- S5.4: One value much larger than others
  - Expected: Dominant probability near 1.0

### S6: Boundary Conditions

**Description**: Verify edge cases and boundary conditions

**Scenarios**:
- S6.1: Single element tensor (dim_size = 1)
  - Expected: Output is 1.0
- S6.2: Empty tensor (if supported)
  - Expected: Error or empty output
- S6.3: Very large tensor dimensions
  - Expected: Correct computation without memory issues
- S6.4: Tensor with many dimensions (rank = 8)
  - Expected: Correct computation

### S7: Error Cases

**Description**: Verify error handling for invalid inputs

**Scenarios**:
- S7.1: dim out of range (dim >= rank)
  - Expected: ACLNN_ERR_PARAM_INVALID
- S7.2: dim out of range (dim < -rank)
  - Expected: ACLNN_ERR_PARAM_INVALID
- S7.3: Null pointer for x
  - Expected: ACLNN_ERR_PARAM_NULLPTR
- S7.4: Null pointer for y
  - Expected: ACLNN_ERR_PARAM_NULLPTR
- S7.5: Mismatched input/output shapes
  - Expected: ACLNN_ERR_PARAM_INVALID
- S7.6: Mismatched input/output dtypes
  - Expected: ACLNN_ERR_PARAM_INVALID
- S7.7: Unsupported data type (e.g., int32)
  - Expected: ACLNN_ERR_PARAM_INVALID

### S8: Performance and Resource

**Description**: Verify resource usage and performance characteristics

**Scenarios**:
- S8.1: Large reduce_size (> UB capacity)
  - Expected: Streaming processing works correctly
- S8.2: Small reduce_size (fits in UB)
  - Expected: Non-streaming processing works
- S8.3: Workspace size calculation
  - Expected: Correct workspace size returned
- S8.4: Multiple concurrent softmax operations
  - Expected: No interference, correct results

### S9: Comparison with Reference

**Description**: Verify results match torch.nn.functional.softmax

**Scenarios**:
- S9.1: Compare with PyTorch float32 results
  - Expected: MERE < 2^-10, MARE < 10 * 2^-10
- S9.2: Compare with PyTorch float16 results
  - Expected: MERE < 2^-10, MARE < 10 * 2^-10
- S9.3: Compare with PyTorch bfloat16 results
  - Expected: MERE < 2^-7, MARE < 10 * 2^-7
- S9.4: Verify special value handling matches PyTorch
  - Expected: Same NaN/inf behavior

### S10: cann-bench Integration

**Description**: Verify compatibility with cann-bench 20 test cases

**Scenarios**:
- S10.1: Run all 20 cann-bench level2/softmax cases
  - Expected: All cases pass precision requirements
- S10.2: Verify precision metrics (MERE/MARE)
  - Expected: Within specified thresholds
- S10.3: Verify numerical stability for extreme values
  - Expected: No overflow, correct handling

## Scenario Priority

| Priority | Scenarios | Rationale |
|----------|-----------|-----------|
| P0 | S1, S2, S7 | Core functionality and error handling |
| P1 | S4, S5, S6 | Special values and numerical stability |
| P2 | S3, S8 | Dimension coverage and performance |
| P3 | S9, S10 | Reference comparison and integration |

## Test Case Generation Strategy

1. **L0 (Basic)**: Cover P0 scenarios with representative cases
2. **L1 (Comprehensive)**: Cover P0+P1+P2 scenarios with extensive parameter combinations
3. **L2 (Edge Cases)**: Cover all P3 scenarios and additional boundary conditions
