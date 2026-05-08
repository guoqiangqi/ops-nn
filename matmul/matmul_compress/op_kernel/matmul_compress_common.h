/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file matmul_compress_common.h
 * \brief
 */

#ifndef MATMUL_COMPRESS_COMMON_H
#define MATMUL_COMPRESS_COMMON_H

#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"
#include "utils/kernel/common.h"
#include "utils/kernel/hardware.h"
#include "utils/kernel/iterator.h"
#include "utils/kernel/mma.h"
#include "utils/kernel/simd.h"
#include "utils/kernel/utils.h"

using namespace PpMatMulNS;

namespace PpMatmulW8A8NS {
enum class QuantMode : uint32_t
{
    PER_CHANNEL_SYMM = 0,
    PER_CHANNEL_ASYMM,
    PER_TOKEN_SYMM
};

constexpr uint64_t CONST_3 = 3;
constexpr uint64_t CONST_4 = 4;
constexpr uint64_t CONST_8 = 8;
constexpr uint32_t CONST_16 = 16;
constexpr uint64_t CONST_32 = 32;
constexpr uint64_t CONST_62 = 62;
constexpr uint64_t CONST_64 = 64;
constexpr uint64_t CONST_128 = 128;
constexpr uint64_t CONST_192 = 192;
constexpr uint32_t CONST_256 = 256;
constexpr uint32_t CONST_512 = 512;
constexpr uint32_t CONST_768 = 768;
constexpr uint32_t CONST_1024 = 1024;
constexpr uint32_t L0_PINGPONG_BUFFER_SIZE = 16384;
constexpr uint32_t L1_PINGPONG_BUFFER_SIZE = 131072;
constexpr uint32_t L1_DOUBLE_BUFFER_SIZE = 131072;
constexpr uint32_t CONST_UB_ADDRESS_KB_129 = 129;
constexpr uint32_t CONST_UB_ADDRESS_KB_130 = 130;
constexpr uint64_t ND2NZ_STRIDE_LIMIT = 65536;
constexpr uint32_t NEXT_TWO_EVENT = 2;
constexpr uint32_t NEXT_TWO_IDX = 2;

constexpr uint32_t L0AB_PINGPONG_BUFFER_LEN_INT8 = 32768; // 32 KB
constexpr uint32_t L0AB_DOUBLE_BUFFER_LEN_INT8 = 32768; // 32 KB
constexpr uint32_t BLOCK_SIZE_16 = 16;
constexpr uint32_t BLOCK_SIZE_32 = 32;
constexpr uint32_t CUBE_MATRIX_SIZE_512 = 16 * 32;       // 16 * 23
constexpr uint64_t L1_PINGPONG_BUFFER_LEN_FP16 = 131072; // 256 KB
#if __CCE_AICORE__ < 220
constexpr uint32_t L1_PINGPONG_BUFFER_LEN_INT8 = 131072;    //310p
constexpr uint32_t L1_DOUBLE_BUFFER_LEN_INT8 = 131072;    
#else
constexpr uint64_t L1_PINGPONG_BUFFER_LEN_INT8 = 262144; // 256 KB   //910b
constexpr uint64_t L1_DOUBLE_BUFFER_LEN_INT8 = 262144; 
#endif
constexpr uint64_t SCALE_L1_LEN = 4096;
constexpr uint64_t BIAS_L1_LEN = 2048;

constexpr uint32_t AIC_WRITE_FINISH_FLAG_ID = 1;
constexpr uint32_t AIV_READ_FINISH_FLAG_ID = 2;
constexpr uint32_t MAX_HW_SYNC_COUNTER = 15;
constexpr uint32_t SYNC_MODE = 2;

constexpr uint32_t L0AB_PINGPONG_BUFFER_LEN_FP16 = 16384; // 32 KB
constexpr uint32_t CUBE_MATRIX_SIZE_256 = 256;           // 16 * 16

constexpr uint32_t FB_BUFF_SIZE = 1024 * 7;
constexpr uint32_t L1_DESCALE_BUFFER_LEN = 40960;
constexpr uint32_t L1_BIAS_BUFFER_LEN = 20480;
constexpr uint32_t CONST_1 = 1;
#if __CCE_AICORE__ == 100
constexpr uint32_t MAX_NUMEL_INST_B32 = 255 * 64;
constexpr uint32_t UB_SCALE_BLOCK_SIZE = 8;
#else
constexpr uint32_t UB_SCALE_BLOCK_SIZE = 4;
#endif

constexpr uint32_t CUBE_BLOCK_SIZE_INT8 = 512;
constexpr uint32_t BLOCK_SIZE_K = 32;
constexpr uint32_t M_TILE_LIMIT = 64;
constexpr uint32_t K_TILE_LIMIT = 256;
constexpr uint32_t L0AB_PINGPONG_BUFFER_LEN = 32 * 1024;

constexpr uint32_t VCONV_MAX_REP_STRIDE_FP16 = 8;
constexpr uint32_t VCONV_MAX_REP_STRIDE_FP32 = 4;

constexpr uint8_t UNIT_FLAG_MODE_2 = 2;
constexpr uint8_t UNIT_FLAG_MODE_3 = 3;

__aicore__ FORCE_INLINE uint64_t RoundUp16(const uint64_t val)
{
    return (val + CONST_16 - 1) / CONST_16 * CONST_16;
}

__aicore__ FORCE_INLINE uint64_t RoundUp256(const uint64_t val)
{
    return (val + CONST_256 - 1) / CONST_256 * CONST_256;
}

__aicore__ FORCE_INLINE uint32_t CeilDiv64(const uint32_t val) { 
    return (val + CONST_64 - 1) / CONST_64; 
}

__aicore__ FORCE_INLINE uint32_t RoundUp512(const uint32_t val)
{
    return (val + CUBE_MATRIX_SIZE_512 - 1) / CUBE_MATRIX_SIZE_512 * CUBE_MATRIX_SIZE_512;
}

__aicore__ FORCE_INLINE uint32_t RoundUp32(const uint32_t val)
{
    return (val + BLOCK_SIZE_32 - 1) / BLOCK_SIZE_32 * BLOCK_SIZE_32;
}

__aicore__ FORCE_INLINE uint32_t RoundUp8(const uint32_t val) { return (val + CONST_8 - 1) / CONST_8 * CONST_8; }

__aicore__ FORCE_INLINE uint32_t RoundUp(const uint32_t val, const uint32_t align)
{
    if (align == 0) {
        return UINT32_MAX;
    }
    return (val + align - 1) / align * align;
}

__aicore__ FORCE_INLINE uint32_t Min(const uint32_t a, const uint32_t b) { return a < b ? a : b; }

}
#endif // __PP_MATMUL_W8A8_COMMON_H__