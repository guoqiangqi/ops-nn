/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file apply_power_sign_tiling_data.h
 * \brief TilingData structure for ApplyPowerSign operator (arch35 / DAV_3510)
 *
 * Pure elementwise operator, no architecture-specific differences in TilingData.
 */

#ifndef _APPLY_POWER_SIGN_TILING_DATA_H_
#define _APPLY_POWER_SIGN_TILING_DATA_H_

struct ApplyPowerSignTilingData {
    // Basic info
    int64_t dim0;              // Total element count (all dims product)
    int32_t dtypeSize;         // Element byte size (2=FP16/BF16, 4=FP32)

    // Multi-core split params
    int32_t coreNum;           // Actual core count used
    int64_t blockFormer;       // Elements per core (512-aligned)
    int64_t blockNum;          // Virtual block count

    // UB split params
    int64_t ubFormer;          // Elements per UB block (256B-aligned)
    int64_t ubLoopOfFormerBlock;  // First block UB loop count
    int64_t ubTailOfFormerBlock;  // First block tail element count
    int64_t ubLoopOfTailBlock;    // Tail block UB loop count
    int64_t ubTailOfTailBlock;    // Tail block tail element count

    // Scalar values (read from rank-0 tensors on Host side)
    float lrVal;               // Learning rate (upcast to FP32)
    float logbaseVal;          // Log base
    float signDecayVal;        // Sign decay factor
    float betaVal;             // First moment decay rate

    // Shared temp buffer size (Host-side dynamic via GetSignMaxMinTmpSize/GetExpMaxMinTmpSize)
    uint32_t sharedTmpSize;    // Sign/Exp shared temp space size (bytes)
};

#endif // _APPLY_POWER_SIGN_TILING_DATA_H_
