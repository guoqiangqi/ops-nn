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
 * \file tbe_tiling_api.cpp
 * \brief
 */
#include "tbe_tiling_api.h"
#include <string>
#include <vector>
#include "op_common/log/log.h"
#include "log/log.h"
#include "legacy_common_manager.h"

// 兼容opp整包场景：整包不编译本文件，仅子包编译
namespace Ops {
namespace NN {
#ifdef NN_ENABLE_DLOPEN_LEGACY
namespace {
void ReportLegacyTilingProviderFailure(const gert::TilingContext* context, const std::string& reason)
{
    const char* opName = context == nullptr ? "Conv3DBackprop" : context->GetNodeName();
    if (opName == nullptr) {
        opName = "Conv3DBackprop";
    }
    OP_LOGE_WITHOUT_REPORT(opName, "%s", reason.c_str());
    const std::vector<const char*> keys = {"opName", "reason"};
    const std::vector<const char*> values = {opName, reason.c_str()};
    REPORT_PREDEFINED_ERR_MSG("EZ1008", keys, values);
}

TbeTilingResult LoadAndCallLegacyTiling(const LegacyCommonMgr& manager, gert::TilingContext* context,
                                        optiling::Conv3dBackpropV2TBETilingData& tiling,
                                        const optiling::OpTypeV2 opType)
{
    if (!manager.IsSupport()) {
        ReportLegacyTilingProviderFailure(
            context, "GetTbeTiling: legacy tiling provider is unsupported for the current build target; "
                     "required provider=libophost_comm_legacy.so. Use a matching CANN operator package");
        return {false, true};
    }
    using FuncType = bool (*)(gert::TilingContext*, optiling::Conv3dBackpropV2TBETilingData&, optiling::OpTypeV2);
    static FuncType func = manager.GetFunc<FuncType>("LegacyGenTbeConvBackwardTiling");
    if (func == nullptr) {
        ReportLegacyTilingProviderFailure(
            context, "GetTbeTiling: required symbol LegacyGenTbeConvBackwardTiling is unavailable in "
                     "libophost_comm_legacy.so; the provider failed to load or the symbol is missing. "
                     "Check the installed CANN operator package and library paths");
        return {false, true};
    }
    // A dynamic provider's false result has no first-report contract here.
    return {func(context, tiling, opType), false};
}
} // namespace

TbeTilingResult GetTbeTilingWithReportStatus(gert::TilingContext* context,
                                             optiling::Conv3dBackpropV2TBETilingData& tiling,
                                             const optiling::OpTypeV2 opType)
{
    return LoadAndCallLegacyTiling(LegacyCommonMgr::GetInstance(), context, tiling, opType);
}

bool GetTbeTiling(gert::TilingContext* context, optiling::Conv3dBackpropV2TBETilingData& tiling,
                  const optiling::OpTypeV2 opType)
{
    return GetTbeTilingWithReportStatus(context, tiling, opType).success;
}
#endif
} // namespace NN
} // namespace Ops
