/**
 * \file foreach_div_scalar_tiling_data.h
 * \brief ForeachDivScalar TilingData structure definition
 */

#ifndef _FOREACH_DIV_SCALAR_TILING_DATA_H_
#define _FOREACH_DIV_SCALAR_TILING_DATA_H_

// Maximum supported TensorList length
constexpr uint32_t MAX_TENSOR_NUM = 128;

struct ForeachDivScalarTilingData {
    // ---- Global info ----
    uint32_t tensorNum = 0;           // Number of tensors in TensorList

    // ---- Scalar info ----
    uint32_t scalarDtype = 0;         // 0=float, 1=float16, 2=double (kernel reads scalar from GM directly)

    // ---- Multi-core split info ----
    int64_t totalElements = 0;        // Total elements across all tensors
    int64_t blockFactor = 0;          // Tensors per core (tensor-granularity multi-core splitting)

    // ---- UB split info ----
    int64_t ubFactor = 0;             // Elements per UB loop iteration

    // ---- Per-tensor descriptors ----
    int64_t tensorOffsets[MAX_TENSOR_NUM] = {0};  // Element offset of each tensor in GM (relative to x base)
    int64_t tensorLengths[MAX_TENSOR_NUM] = {0};  // Element count of each tensor
};

#endif
