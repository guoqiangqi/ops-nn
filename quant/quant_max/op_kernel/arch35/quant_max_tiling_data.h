/**
 * @file quant_max_tiling_data.h
 * @brief QuantMax TilingData structure definition
 */

#ifndef _QUANT_MAX_TILING_DATA_H_
#define _QUANT_MAX_TILING_DATA_H_

struct QuantMaxTilingData {
    uint64_t totalLength = 0;   // Total number of elements in input x
    uint64_t blockFactor = 0;   // Number of elements per core
    uint64_t ubFactor = 0;      // Number of elements per UB iteration (FP32 aligned)
    uint32_t coreNum = 0;       // Actual number of cores used
    uint32_t dstType = 0;       // Output FP8 type: 0=HIFLOAT8, 1=E5M2, 2=E4M3
    uint32_t roundMode = 0;     // Rounding mode (maps to RoundMode enum)
};

#endif // _QUANT_MAX_TILING_DATA_H_
