/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*!
 * \file avg_pool_common.h
 * \brief
 */

#ifndef AIR_CXX_RUNTIME_V2_OP_IMPL_AVGPOOL_COMMON_H_
#define AIR_CXX_RUNTIME_V2_OP_IMPL_AVGPOOL_COMMON_H_

#include <array>

#include "register/op_def_registry.h"
#include "tiling/tiling_api.h"
#include "tiling/tiling_base.h"
#include "runtime/runtime2_util.h"
#include "auto_tiling_rt2.h"
#include "register/op_compile_info_base.h"

namespace optiling
{
const int32_t HW_DIMS = 2;
const int32_t PAD_DIMS = 4;

const int32_t ONE_DIMS = 1;
const int32_t NCHW_DIMS = 4;

const uint32_t H_DIM = 0;
const uint32_t W_DIM = 1;

const uint32_t TOP_PAD_INDEX = 0;
const uint32_t BOTTOM_PAD_INDEX = 1;
const uint32_t LEFT_PAD_INDEX = 2;
const uint32_t RIGHT_PAD_INDEX = 3;
const uint32_t WS_SYS_SIZE = 16U * 1024U * 1024U;
const int64_t OP_TYPE_AVG_POOL_V1 = 0;
const int64_t OP_TYPE_AVG_POOL_V2 = 1;

struct AvgPoolInputInfo {
    int64_t batches;
    int64_t channels;
    std::array<int64_t, HW_DIMS> inputShape;
    std::array<int64_t, HW_DIMS> outShape;
    std::array<int64_t, HW_DIMS> kernelSize;
    std::array<int64_t, HW_DIMS> stride;
    std::array<int64_t, PAD_DIMS> pad;
    bool ceilMode = false; 
    bool countIncludePad = false;
    bool globalPooling = false;
    int64_t divisorOverride = 0;
    ge::Format inputFormat;
    int64_t dtypeSize = 0;
};

int64_t AvgPoolDivRtn(const int64_t x, const int64_t y);

}  // namespace optiling

#endif