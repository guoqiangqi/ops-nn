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
 * \file fused_mat_mul_tiling_strategy.h
 * \brief
 */
#pragma once

#include <map>
#include <vector>
#include <cstdint>

#include "tiling/platform/platform_ascendc.h"
#include "matmul/mat_mul_v3/op_host/op_tiling/arch35/matmul_v3_tiling_strategy.h"
#include "matmul/batch_mat_mul_v3/op_host/op_tiling/arch35/batch_matmul_v3_tiling_strategy.h"
#include "op_common/op_host/util/op_const_def.h"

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

const static std::map<NpuArch, std::vector<int32_t>> mmPriorities = {
    {Ops::Base::DAV_3510,
     {INPUT_K_EQUAL_ZERO_INHERITED_FROM_BMMV3, BASIC_STREAM_K_INHERITED_FROM_MMV3, BASIC_ASWT_INHERITED_FROM_MMV3}},
    {NpuArch::DAV_9201,
     {INPUT_K_EQUAL_ZERO_INHERITED_FROM_BMMV3, BASIC_STREAM_K_INHERITED_FROM_MMV3, BASIC_ASWT_INHERITED_FROM_MMV3}},
    {NpuArch::DAV_9202,
     {INPUT_K_EQUAL_ZERO_INHERITED_FROM_BMMV3, BASIC_STREAM_K_INHERITED_FROM_MMV3, BASIC_ASWT_INHERITED_FROM_MMV3}},
    {NpuArch::DAV_RESV, {BASIC_ASWT_INHERITED_FROM_MMV3}}, // supportMmadS8S4平台
};

const static std::map<NpuArch, std::vector<int32_t>> batchPriorities = {
    {Ops::Base::DAV_3510,
     {INPUT_K_EQUAL_ZERO_INHERITED_FROM_BMMV3, BATCH_STREAM_K_INHERITED_FROM_BMMV3,
      MERGE_BATCH_BASICAPI_INHERITED_FROM_BMMV3, ITER_BATCH_BASICAPI_INHERITED_FROM_BMMV3,
      AL1_FULL_LOAD_BASIC_INHERITED_FROM_BMMV3, BL1_FULL_LOAD_BASIC_INHERITED_FROM_BMMV3,
      ASWT_BASIC_INHERITED_FROM_BMMV3}},
    {NpuArch::DAV_9201,
     {INPUT_K_EQUAL_ZERO_INHERITED_FROM_BMMV3, ITER_BATCH_BASICAPI_INHERITED_FROM_BMMV3,
      AL1_FULL_LOAD_BASIC_INHERITED_FROM_BMMV3, BL1_FULL_LOAD_BASIC_INHERITED_FROM_BMMV3,
      ASWT_BASIC_INHERITED_FROM_BMMV3}},
    {NpuArch::DAV_9202,
     {INPUT_K_EQUAL_ZERO_INHERITED_FROM_BMMV3, ITER_BATCH_BASICAPI_INHERITED_FROM_BMMV3,
      AL1_FULL_LOAD_BASIC_INHERITED_FROM_BMMV3, BL1_FULL_LOAD_BASIC_INHERITED_FROM_BMMV3,
      ASWT_BASIC_INHERITED_FROM_BMMV3}},
    {NpuArch::DAV_RESV,
     {ITER_BATCH_BASICAPI_INHERITED_FROM_BMMV3, AL1_FULL_LOAD_BASIC_INHERITED_FROM_BMMV3,
      BL1_FULL_LOAD_BASIC_INHERITED_FROM_BMMV3, ASWT_BASIC_INHERITED_FROM_BMMV3,
      BASE_INHERITED_FROM_BMMV3}}, // supportMmadS8S4平台
};

inline std::vector<int32_t> GetFusedMatMulPriorities(NpuArch arch, bool batched)
{
    const auto& priorities = batched ? batchPriorities : mmPriorities;
    const auto it = priorities.find(arch);
    return it == priorities.end() ? std::vector<int32_t>{} : it->second;
}
} // namespace strategy
} // namespace fused_matmul
} // namespace optiling
