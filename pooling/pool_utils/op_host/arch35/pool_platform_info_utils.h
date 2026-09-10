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
 * \file pool_platform_info_utils.h
 * \brief 池化系列算子 op_host 侧获取平台信息 (核数 / UB 大小) 的公共实现。
 */

#ifndef POOL_UTILS_POOL_PLATFORM_INFO_UTILS_H_
#define POOL_UTILS_POOL_PLATFORM_INFO_UTILS_H_

#include <cstdint>

#include "error_util.h"
#include "platform/platform_info.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
namespace PoolTilingUtils {

/*!
 * \brief 取 AI Vector 核数与单核 UB 大小。
 *        平台信息缺失时回退到编译期 CompileInfo, 两者皆不可用则报错。
 * \tparam CompileInfoT 需具备 coreNum / ubSize 两个字段的算子编译信息结构体
 */
template <typename CompileInfoT>
inline ge::graphStatus GetPoolPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, uint64_t& coreNum)
{
    auto platformPtr = context->GetPlatformInfo();
    if (platformPtr == nullptr) {
        auto compileInfoPtr = static_cast<const CompileInfoT*>(context->GetCompileInfo());
        OP_TILING_CHECK(compileInfoPtr == nullptr, CUBE_INNER_ERR_REPORT(context, "compile info is null"),
                        return ge::GRAPH_FAILED);
        coreNum = compileInfoPtr->coreNum;
        ubSize = compileInfoPtr->ubSize;
    } else {
        auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformPtr);
        coreNum = ascendcPlatform.GetCoreNumAiv();

        uint64_t ubSizePlatform;
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizePlatform);
        ubSize = static_cast<int64_t>(ubSizePlatform);
    }

    OP_TILING_CHECK(coreNum == 0, CUBE_INNER_ERR_REPORT(context, "coreNum is 0"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

} // namespace PoolTilingUtils
} // namespace optiling

#endif // POOL_UTILS_POOL_PLATFORM_INFO_UTILS_H_
