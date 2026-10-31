/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OP_HOST_NPU_ARCH_UTIL_TILING_H_
#define OP_HOST_NPU_ARCH_UTIL_TILING_H_

// dav-516r2 (Ascend5162A)：tiling 侧架构能力查询公共接口（仅限 tiling .cpp 包含，
// 依赖 platform_ascendc/gert 头；无 context 场景用 npu_arch_util.h 的无参版本）。
// opbase IsSimtSupported（cann/opbase !1065）合入后可整体切换并删除本文件。

#include "exe_graph/runtime/tiling_context.h"
#include "platform/platform_ascendc.h"

namespace ops {

/**
 * @brief Check if current platform is DAV_5162 arch (Ascend5162A, dav-516r2).
 *
 * @param context tiling context (provides platform info).
 * @return true if current platform is DAV_5162, false otherwise or on failure.
 */
inline bool IsDav5162Arch(const gert::TilingContext* context)
{
    if (context == nullptr) {
        return false;
    }
    auto platformInfo = context->GetPlatformInfo();
    if (platformInfo == nullptr) {
        return false;
    }
    // 部分 toolkit 的 NpuArch 枚举尚未收编 DAV_5162，以数值常量比对，收编后数值一致
    constexpr NpuArch kDavArch5162 = static_cast<NpuArch>(5162);
    return platform_ascendc::PlatformAscendC(platformInfo).GetCurNpuArch() == kDavArch5162;
}

/**
 * @brief Check if current platform supports SIMT programming model.
 *        dav-516r2 (Ascend5162A) has no SIMT unit, returns false.
 *        Tiling 侧应使用本接口（而非手写 arch 判断）来决定是否选择 SIMT 模板。
 *
 * @param context tiling context (provides platform info).
 * @return true if SIMT is supported, false otherwise.
 */
inline bool IsSupportSimt(const gert::TilingContext* context) { return !IsDav5162Arch(context); }

} // namespace ops

#endif // OP_HOST_NPU_ARCH_UTIL_TILING_H_
