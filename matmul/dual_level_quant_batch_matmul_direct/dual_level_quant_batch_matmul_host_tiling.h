/**
 * dual_level_quant_batch_matmul_host_tiling.h
 *
 * Standalone host-side tiling computation for dual_level_quant_batch_matmul.
 * Extracts the Adaptive Sliding Window (ASW) tiling algorithm from the
 * registry-invoke framework version, with all framework dependencies removed.
 *
 * Math logic is preserved zero-modification from the original.
 */
#ifndef DUAL_LEVEL_QUANT_BATCH_MATMUL_HOST_TILING_H
#define DUAL_LEVEL_QUANT_BATCH_MATMUL_HOST_TILING_H

#include <cstdint>
#include "kernel/dual_level_quant_batch_matmul_tilingdata.h"

/**
 * Compute tiling parameters for dual_level_quant_batch_matmul <<<>>> launch.
 *
 * @param mSize     M dimension of the matrix
 * @param kSize     K dimension (inner axis)
 * @param nSize     N dimension
 * @param transA    Whether x1 is transposed (currently only false supported)
 * @param transB    Whether x2 is transposed (currently only true supported)
 * @param hasBias   Whether bias input is present
 * @param level0GroupSize  Level-0 quantization group size (typically 512)
 * @param blockDim  [out] Number of cores to launch
 * @return          TilingData struct for kernel consumption
 */
DualLevelQuantBatchMatmulBasicTilingData ComputeDualLevelQuantBatchMatmulTiling(
    uint64_t mSize, uint64_t kSize, uint64_t nSize,
    bool transA, bool transB, bool hasBias,
    uint64_t level0GroupSize,
    uint64_t& blockDim);

#endif // DUAL_LEVEL_QUANT_BATCH_MATMUL_HOST_TILING_H
