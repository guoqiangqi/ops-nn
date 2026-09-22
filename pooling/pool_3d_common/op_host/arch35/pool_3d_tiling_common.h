/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file pool_3d_tiling_common.h
 * \brief
 */

#ifndef AIR_CXX_RUNTIME_V2_OP_IMPL_POOL_3D_COMMON_H_
#define AIR_CXX_RUNTIME_V2_OP_IMPL_POOL_3D_COMMON_H_

#include <array>
#include "op_common/log/log.h"
#include "op_common/op_host/util/platform_util.h"
#include "register/op_def_registry.h"
#include "tiling/tiling_api.h"
#include "tiling/platform/platform_ascendc.h"
#include "register/op_impl_registry.h"
#include "op_host/tiling_base.h"
#include "op_host/tiling_templates_registry.h"
#include <algorithm>

namespace optiling {
const int32_t DHW_DIMS = 3;
const int32_t PAD_DIMS = 6;

const int32_t ONE_DIMS = 1;
const int32_t NCDHW_DIMS = 5;

const uint32_t D_DIM = 0;
const uint32_t H_DIM = 1;
const uint32_t W_DIM = 2;

const uint32_t FRONT_PAD_INDEX = 0;
const uint32_t BACKEND_PAD_INDEX = 1;
const uint32_t TOP_PAD_INDEX = 2;
const uint32_t BOTTOM_PAD_INDEX = 3;
const uint32_t LEFT_PAD_INDEX = 4;
const uint32_t RIGHT_PAD_INDEX = 5;
const uint32_t WS_SYS_SIZE = 16U * 1024U * 1024U;

// Ascend950 上 kernel wrapper 由工具链无条件生成 `usrWorkspace = workspace + RESERVED_WORKSPACE(16MB)`，
// 该 16MB 即 Host 预留的系统区。复用本 helper 的 arch35 模板（AvgPool3D / MaxPool3D / AvgPool3DGrad）
// 均不绑定、不读写 workspace，
// 故 Ascend950 上返回 0；其余 SoC（含同属 DAV_3510 的 Ascend350）维持原有 16MB 预留，行为不变。
// 注：AvgPool3DV2 仅在 Ascend310P 下发（op_api/avgpool3d.cpp 的 DAV_2002 分支），其 Tiling4AvgPool3D
// 在 is_regbase 为假时不会进入本目录模板，叠加此处 SoC 判定后行为双重保证不变。
inline uint32_t GetPool3dSysWorkspaceSize(gert::TilingContext* context)
{
    if (context == nullptr) {
        return WS_SYS_SIZE;
    }
    auto platformInfo = context->GetPlatformInfo();
    if (platformInfo == nullptr) {
        return WS_SYS_SIZE;
    }
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    return (ascendcPlatform.GetSocVersion() == platform_ascendc::SocVersion::ASCEND950) ? 0U : WS_SYS_SIZE;
}
const int64_t OP_TYPE_MAX_POOL_3D = 0;
const int64_t OP_TYPE_AVG_POOL_3D = 1;
struct Pool3DInputInfo {
    int64_t batches;
    int64_t channels;
    std::array<int64_t, DHW_DIMS> inputShape;
    std::array<int64_t, DHW_DIMS> outShape;
    std::array<int64_t, DHW_DIMS> kernelSize;
    std::array<int64_t, DHW_DIMS> stride;
    std::array<int64_t, PAD_DIMS> pad;
    std::array<int64_t, DHW_DIMS> dilation;
    bool ceilMode = false;
    bool countIncludePad = false;
    int64_t divisorOverride = 0;
    ge::Format inputFormat;
    int64_t poolMode;
    int64_t dtypeSize = 0;
};

int64_t DivRtn(const int64_t x, const int64_t y);

} // namespace optiling

#endif
