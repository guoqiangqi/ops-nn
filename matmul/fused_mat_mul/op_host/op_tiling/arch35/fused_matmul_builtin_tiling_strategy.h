/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file fused_matmul_builtin_tiling_strategy.h
 * \brief
 */
#pragma once

#include <map>
#include <vector>
#include <cstdint>
#include <algorithm>

#include "tiling/platform/platform_ascendc.h"
#include "matmul/mat_mul_v3/op_host/op_tiling/arch35/matmul_v3_tiling_strategy.h"
#include "matmul/mat_mul_v3/op_host/op_tiling/arch35/matmul_v3_common_advanced.h"
#include "matmul/batch_mat_mul_v3/op_host/op_tiling/arch35/batch_matmul_v3_tiling_strategy.h"

namespace optiling {
namespace fused_matmul {
namespace strategy {
// ***_INHERITED_FROM_***来标识该strategy继承于MMV3或BMMV3
constexpr int32_t ITER_BATCH_BASICAPI_INHERITED_FROM_BMMV3 = 0;
constexpr int32_t BASIC_STREAM_K_INHERITED_FROM_MMV3 = 1;
constexpr int32_t BASIC_ASWT_INHERITED_FROM_MMV3 = 2;
constexpr int32_t AL1_FULL_LOAD_BASIC_INHERITED_FROM_BMMV3 = 3;
constexpr int32_t BL1_FULL_LOAD_BASIC_INHERITED_FROM_BMMV3 = 4;
constexpr int32_t ASWT_BASIC_INHERITED_FROM_BMMV3 = 5;
constexpr int32_t BASE_INHERITED_FROM_BMMV3 = 6;
constexpr int32_t MERGE_BATCH_BASICAPI_INHERITED_FROM_BMMV3 = 7;
constexpr int32_t BATCH_STREAM_K_INHERITED_FROM_BMMV3 = 8;
constexpr int32_t INPUT_K_EQUAL_ZERO_INHERITED_FROM_BMMV3 = 9;

const static std::map<NpuArch, std::vector<int32_t>> FusedMatMulPrioritiesMap = {
    {NpuArch::DAV_3510,
     {strategy::INPUT_K_EQUAL_ZERO_INHERITED_FROM_BMMV3, strategy::BATCH_STREAM_K_INHERITED_FROM_BMMV3,
      strategy::MERGE_BATCH_BASICAPI_INHERITED_FROM_BMMV3, strategy::ITER_BATCH_BASICAPI_INHERITED_FROM_BMMV3,
      strategy::AL1_FULL_LOAD_BASIC_INHERITED_FROM_BMMV3, strategy::BL1_FULL_LOAD_BASIC_INHERITED_FROM_BMMV3,
      strategy::ASWT_BASIC_INHERITED_FROM_BMMV3, strategy::BASIC_STREAM_K_INHERITED_FROM_MMV3,
      strategy::BASIC_ASWT_INHERITED_FROM_MMV3}},
    {NpuArch::DAV_RESV,
     {strategy::BASIC_ASWT_INHERITED_FROM_MMV3, strategy::ITER_BATCH_BASICAPI_INHERITED_FROM_BMMV3,
      strategy::AL1_FULL_LOAD_BASIC_INHERITED_FROM_BMMV3, strategy::BL1_FULL_LOAD_BASIC_INHERITED_FROM_BMMV3,
      strategy::ASWT_BASIC_INHERITED_FROM_BMMV3, strategy::BASE_INHERITED_FROM_BMMV3}}, // supportMmadS8S4平台
};

inline std::vector<int32_t> GetFusedMatMulPriorities(NpuArch npuArch)
{
    std::vector<int32_t> priorities = {};
    if (FusedMatMulPrioritiesMap.find(npuArch) != FusedMatMulPrioritiesMap.end()) {
        priorities = FusedMatMulPrioritiesMap.at(npuArch);
    }

    return priorities;
};
} // namespace strategy

// Should this add/mul shape be yielded to the Mix StreamK template?
//
// Why this exists: on DAV_3510 the priority vector puts AL1/BL1_FULL_LOAD_BASIC and ASWT_BASIC
// BEFORE BASIC_STREAM_K. Those templates accept add/mul unconditionally and emit MODEL=BASIC, so
// without an explicit yield the Mix StreamK kernel is unreachable for every shape. Every template
// ahead of BASIC_STREAM_K in the vector must consult this predicate and return false when it holds.
//
// The predicate is an EXACT mirror of MatMulV3BasicStreamKTiling::IsCapable() for DAV_3510, which
// is `CheckStreamKSKTilingDav3510() || CheckStreamKDPSKTilingDav3510()`. Yielding a shape the
// receiver then rejects leaves NO template admitting it -> "no general op tiling" at runtime
// (this happened with an earlier draft that required totalMNCnt % aicNum == 0: that case is in
// neither the SK nor the DPSK region, so StreamK refused it). Keep this identical to the receiver.
//
// Two admit regions (both require 256-aligned M/N and K >= threshold, computed on the cube dtype):
//   SK  : mCnt*nCnt <= aicNum/2                              (pure split-K)
//   DPSK: mCnt*nCnt >= aicNum AND totalMNCnt % aicNum in [1, aicNum/2]  (remainder splits K)
// totalMNCnt % aicNum == 0 is NEVER admitted by StreamK, so it must NOT be yielded.
using optiling::matmul_v3_advanced::BASIC_BLOCK_SIZE_256;
using optiling::matmul_v3_advanced::BASIC_BLOCK_K_128_BYTE;
using optiling::matmul_v3_advanced::BASIC_BLOCK_K_256_BYTE;
using optiling::matmul_v3_advanced::NUM_TWO;
constexpr uint64_t STREAM_K_MIN_K_THRESHOLD = 8192UL;

inline bool ShouldYieldToStreamKMix(const optiling::matmul_v3_advanced::MatMulV3Args& args, uint64_t aicNum)
{
    if (aicNum == 0UL || args.aDtypeSize == 0UL) {
        return false;
    }
    // DPSK / SK both require 256-aligned M/N (no tail block) and a K floor. The K floor differs by
    // sub-path (SK uses BASIC_BLOCK_K_256_BYTE, DPSK uses BASIC_BLOCK_K_128_BYTE); take the min so a
    // shape admitted by either sub-path passes here. Mirrors the two CheckStreamK*Dav3510 guards.
    if (args.mValue % BASIC_BLOCK_SIZE_256 != 0UL || args.nValue % BASIC_BLOCK_SIZE_256 != 0UL) {
        return false;
    }
    uint64_t kFloor = std::max(STREAM_K_MIN_K_THRESHOLD, aicNum * BASIC_BLOCK_K_128_BYTE) / args.aDtypeSize;
    if (static_cast<uint64_t>(args.kValue) < kFloor) {
        return false;
    }
    uint64_t mCnt = (args.mValue + BASIC_BLOCK_SIZE_256 - 1UL) / BASIC_BLOCK_SIZE_256;
    uint64_t nCnt = (args.nValue + BASIC_BLOCK_SIZE_256 - 1UL) / BASIC_BLOCK_SIZE_256;
    uint64_t totalMNCnt = mCnt * nCnt;

    // SK region: small MN, pure split-K. (alignValue is BASIC_BLOCK_SIZE_256 for non-fp32; fp32 uses
    // 32, but fp32 fused_matmul is HighPrecision on a different dtype path and not the yield target.)
    bool skAdmit = (totalMNCnt <= aicNum / NUM_TWO);
    // DPSK region: MN fills the cores with a non-zero remainder in the low half.
    uint64_t rem = totalMNCnt % aicNum;
    bool dpskAdmit = (totalMNCnt >= aicNum) && (rem != 0UL) && (rem <= aicNum / NUM_TWO);
    return skAdmit || dpskAdmit;
}
} // namespace fused_matmul
} // namespace optiling
