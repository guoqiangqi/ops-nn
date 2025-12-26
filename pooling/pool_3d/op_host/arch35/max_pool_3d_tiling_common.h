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
 * \file max_pool_3d_tiling_common.h
 * \brief
 */

#ifndef AIR_CXX_RUNTIME_V2_OP_IMPL_POOL_3D_TILING_COMMON_H_
#define AIR_CXX_RUNTIME_V2_OP_IMPL_POOL_3D_TILING_COMMON_H_

#include <array>

#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "tiling_base/tiling_base.h"
#include "tiling_base/tiling_util.h"
#include "pool_3d_tiling_common.h"

namespace optiling
{
struct MaxPool3DCommon {
    int64_t nDim;
    int64_t cDim;
    int64_t dDim;
    int64_t hDim;
    int64_t wDim;
    std::string padModeStr;
};

struct MaxPool3DCompileInfo {
    uint64_t coreNum;
    uint64_t ubSize;
};

ge::graphStatus GetMaxPool3DPlatformInfo(gert::TilingContext *context_, uint64_t& ubSize, uint64_t& coreNum);
ge::graphStatus GetMaxPool3DShapeAttrsInfo(gert::TilingContext *context_, Pool3DInputInfo& inputData);

BEGIN_TILING_DATA_DEF(MaxPool3DTilingData)
TILING_DATA_FIELD_DEF(int64_t, dInDim);
TILING_DATA_FIELD_DEF(int64_t, hInDim);
TILING_DATA_FIELD_DEF(int64_t, wInDim);
TILING_DATA_FIELD_DEF(int64_t, nOutDim);
TILING_DATA_FIELD_DEF(int64_t, dOutDim);
TILING_DATA_FIELD_DEF(int64_t, hOutDim);
TILING_DATA_FIELD_DEF(int64_t, wOutDim);
TILING_DATA_FIELD_DEF(int64_t, kD);
TILING_DATA_FIELD_DEF(int64_t, kH);
TILING_DATA_FIELD_DEF(int64_t, kW);
TILING_DATA_FIELD_DEF(int64_t, sD);
TILING_DATA_FIELD_DEF(int64_t, sH);
TILING_DATA_FIELD_DEF(int64_t, sW);
TILING_DATA_FIELD_DEF(int64_t, dD);
TILING_DATA_FIELD_DEF(int64_t, dH);
TILING_DATA_FIELD_DEF(int64_t, dW);
TILING_DATA_FIELD_DEF(int64_t, frontPad);
TILING_DATA_FIELD_DEF(int64_t, backendPad);
TILING_DATA_FIELD_DEF(int64_t, topPad);
TILING_DATA_FIELD_DEF(int64_t, bottomPad);
TILING_DATA_FIELD_DEF(int64_t, leftPad);
TILING_DATA_FIELD_DEF(int64_t, rightPad);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(MaxPool3D, MaxPool3DTilingData);


}  // namespace optiling

#endif