/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS PROGRAM IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file fused_linear_cross_entropy_loss_grad_tiling.h
 * \brief A5 (arch35) tiling helper: platform detection and TilingKey setting
 *
 * 本头文件提供 A5 平台检测和 TilingKey 设置的辅助函数。
 * A5 arch35 使用 ASCENDC_TPL_SEL_PARAM（模板参数范式）替代 SetTilingKey，
 * 与 A2/A3 的 SetTilingKey 路径运行时分发。
 *
 * Tiling 算法逻辑（MultiCoreMatmulTiling + PlatformAscendC）完全复用现有
 * fused_linear_cross_entropy_loss_grad_tiling.cpp，仅 TilingKey 设置机制不同。
 */
#ifndef FUSED_LINEAR_CROSS_ENTROPY_LOSS_GRAD_ARCH35_TILING_HELPER_H
#define FUSED_LINEAR_CROSS_ENTROPY_LOSS_GRAD_ARCH35_TILING_HELPER_H

#include "tiling/platform/platform_ascendc.h"
#include "platform/platform_infos_def.h"
#include "exe_graph/runtime/tiling_context.h"

namespace optiling {
namespace arch35 {

/// 检测当前平台是否为 A5 (DAV_3510)
inline bool IsArch35(gert::TilingContext* context)
{
    fe::PlatFormInfos* platformInfo = context->GetPlatformInfo();
    if (platformInfo == nullptr) {
        return false;
    }
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    return ascendcPlatform.GetCurNpuArch() == NpuArch::DAV_3510;
}

} // namespace arch35
} // namespace optiling

#endif // FUSED_LINEAR_CROSS_ENTROPY_LOSS_GRAD_ARCH35_TILING_HELPER_H
