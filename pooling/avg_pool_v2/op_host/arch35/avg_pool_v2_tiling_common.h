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
 * \file avg_pool_v2_tiling_common.h
 * \brief
 */

#ifndef AIR_CXX_RUNTIME_V2_OP_IMPL_AVG_POOL_V2_TILING_COMMON_H_
#define AIR_CXX_RUNTIME_V2_OP_IMPL_AVG_POOL_V2_TILING_COMMON_H_

#include <array>

#include "register/op_def_registry.h"
#include "tiling/tiling_api.h"
#include "op_host/tiling_base.h"
//#include "runtime/runtime2_util.h"
//#include "auto_tiling_rt2.h"
//#include "register/op_compile_info_base.h"
#include "pooling/avg_pool/op_host/avg_pool_common.h"
//#include "cube_tiling_runtime.h"

namespace optiling
{
using TilingBaseClass = Ops::NN::Optiling::TilingBaseClass;
 
struct AvgPoolV2Common {
    int64_t nDim; 
    int64_t cDim; 
    int64_t hDim; 
    int64_t wDim; 
    std::string padModeStr;
};

ge::graphStatus Tiling4AvgPoolV2RegBase(gert::TilingContext* context);

ge::graphStatus GetAvgPoolV2PlatformInfo(gert::TilingContext *context, uint64_t& ubSize, uint64_t& coreNum);

ge::graphStatus GetAvgPoolV2ShapeAttrsInfo(gert::TilingContext *context, AvgPoolInputInfo& inputData);

}  // namespace optiling
 
#endif