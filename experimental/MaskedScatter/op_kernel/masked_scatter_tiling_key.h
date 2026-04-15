/**
 * MaskedScatter tiling key definitions
 * CANN 8.5.0 standalone build
 */
#ifndef __MASKED_SCATTER_TILING_KEY_H__
#define __MASKED_SCATTER_TILING_KEY_H__

#include <cstdint>

// ============================================================================
// Tiling Key Definitions
// schMode: scheduling mode
//   0 = SCALAR mode: updates has 1 element, use it as scalar fill value
//   1 = TENSOR mode: updates has N elements, scatter them sequentially
// ============================================================================
#define MASKED_SCATTER_TPL_SCH_MODE_SCALAR  0
#define MASKED_SCATTER_TPL_SCH_MODE_TENSOR  1

// Tiling key format for CANN framework:
// Format: "coreType/opMode,dtypeIdx/formatIdx,schMode,implMode,reserved"
//   coreType: 0=MIX, 1=AiCore, 2=VectorCore
//   dtypeIdx:  0=float32, 1=float16, 3=int32, ...
//   formatIdx: 2=ND
//   schMode:   0=scalar, 1=tensor

// Generate simplified key for float32 + ND + scalar mode
// dtype=float32(0), format=ND(2), schMode=scalar(0), implMode=0, coreType=0
#define MASKED_SCATTER_KEY_FP32_SCALAR "0/0,0/2,0,0,0"
#define MASKED_SCATTER_KEY_FP32_TENSOR  "0/0,0/2,1,0,0"
#define MASKED_SCATTER_KEY_FP16_SCALAR  "0/0,1/2,0,0,0"
#define MASKED_SCATTER_KEY_FP16_TENSOR  "0/0,1/2,1,0,0"
#define MASKED_SCATTER_KEY_I32_SCALAR   "0/0,3/2,0,0,0"
#define MASKED_SCATTER_KEY_I32_TENSOR   "0/0,3/2,1,0,0"

#endif  // __MASKED_SCATTER_TILING_KEY_H__
