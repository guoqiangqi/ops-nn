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

// Ascend950 的 arch35 kernel 不消费系统 workspace：入口（max_pool3_d_apt.cpp、
// avg_pool3_d_apt.cpp、avg_pool3_d_grad.cpp 的 __NPU_ARCH__ == 3510 分支）未透传 workspace，
// pool_3d_common/op_kernel/arch35 与 avg_pool3_d_grad/op_kernel/arch35 下的模板也无
// SyncAll / GetUserWorkspace 等消费点，故系统预留可置 0。其余 SoC 的 arch22 路径仍消费
// workspace（如 avg_pool3d_common.h 的 SyncAll 同步区、avg_pool3_d_grad_cast.h 的无参
// SyncAll()），一律沿用原值；arch35 虽也编给 mc62/ascend350，但本次只核实并只改 950。
inline bool IsPool3dAscend950(const platform_ascendc::PlatformAscendC& ascendcPlatform)
{
    return ascendcPlatform.GetSocVersion() == platform_ascendc::SocVersion::ASCEND950;
}

// 取不到平台信息时返回 false，按“非 950”沿用调用点原有预留，不把平台信息缺失当成 950。
inline bool IsPool3dAscend950(const gert::TilingContext* context)
{
    if (context == nullptr) {
        return false;
    }
    auto platformInfo = context->GetPlatformInfo();
    if (platformInfo == nullptr) {
        return false;
    }
    return IsPool3dAscend950(platform_ascendc::PlatformAscendC(platformInfo));
}

// Ascend950 返回 0，其余 SoC 返回平台接口真实值。调用方负责先校验 PlatformInfo 非空。
inline uint32_t GetPool3dSysWorkspaceSize(const platform_ascendc::PlatformAscendC& ascendcPlatform)
{
    return IsPool3dAscend950(ascendcPlatform) ? 0U : ascendcPlatform.GetLibApiWorkSpaceSize();
}

int64_t DivRtn(const int64_t x, const int64_t y);

} // namespace optiling

#endif
