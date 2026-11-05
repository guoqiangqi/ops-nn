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
 * \file conv3d_backprop_input_v2_tiling.cpp
 * \brief
 */

#include <string>
#include <vector>
#include "op_common/log/log.h"
#include "arch22/conv3d_backprop_input_v2_base_tiling.h"

#include <map>
#include <numeric>
#include <graph/utils/type_utils.h>
#include <register/op_impl_registry.h>
#include "op_host/tiling_templates_registry.h"
#include "conv/common/op_host/op_tiling/conv_platform_util.h"
#include "conv/common/op_host/op_tiling/conv_math_util.h"
#include "error_util.h"

namespace {
void ReportConvolutionTilingFailure(const char* opName, const std::string& reason)
{
    const char* safeOpName = opName == nullptr ? "Convolution" : opName;
    OP_LOGE_WITHOUT_REPORT(safeOpName, "%s", reason.c_str());
    const std::vector<const char*> keys = {"opName", "reason"};
    const std::vector<const char*> values = {safeOpName, reason.c_str()};
    REPORT_PREDEFINED_ERR_MSG("EZ1008", keys, values);
}
} // namespace

namespace Ops {
namespace NN {
namespace Conv {

static ge::graphStatus Conv3DBackpropInputV2TilingFunc(gert::TilingContext* context)
{
    OP_CHECK_IF(
        context == nullptr,
        ReportConvolutionTilingFailure(
            "Conv3DBackpropInputV2", "TilingEntry: context is null; actual=null, required non-null framework context"),
        return ge::GRAPH_FAILED);
    auto compileInfoPtr = context->GetCompileInfo<Ops::NN::Conv::Conv3DBackpropV2CompileInfo>();
    OP_CHECK_IF(compileInfoPtr == nullptr,
                ReportConvolutionTilingFailure(context->GetNodeName(),
                                               "TilingFunc: compileInfo is null; actual=null, required non-null "
                                               "framework resource. Reinitialize platform compile information"),
                return ge::GRAPH_FAILED);
    return TilingRegistry::GetInstance().DoTilingImpl(context);
}

static ge::graphStatus TilingParseForConv3DBackpropInputV2(gert::TilingParseContext* context)
{
    auto platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_IF(platformInfoPtr == nullptr,
                ReportConvolutionTilingFailure(context->GetNodeName(),
                                               "TilingParse: platformInfoPtr is null; actual=null, required non-null "
                                               "framework resource. Reinitialize platform compile information"),
                return ge::GRAPH_FAILED);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    auto compileInfoPtr = context->GetCompiledInfo<Ops::NN::Conv::Conv3DBackpropV2CompileInfo>();
    OP_CHECK_IF(compileInfoPtr == nullptr,
                ReportConvolutionTilingFailure(context->GetNodeName(),
                                               "TilingParse: compileInfo is null; actual=null, required non-null "
                                               "framework resource. Reinitialize platform compile information"),
                return ge::GRAPH_FAILED);
    PlatformUtil::ParseRuntimePlatformInfo(*compileInfoPtr, context->GetNodeName(), *platformInfoPtr);

    compileInfoPtr->core_num = ascendcPlatform.GetCoreNumAic();
    compileInfoPtr->shortSocVersion = ascendcPlatform.GetSocVersion();
    compileInfoPtr->npuArch = ascendcPlatform.GetCurNpuArch();
    OP_LOGD(context->GetNodeName(), "compileInfoPtr npuArch: %d", compileInfoPtr->npuArch);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(Conv3DBackpropInputV2)
    .Tiling(Conv3DBackpropInputV2TilingFunc)
    .TilingParse<Ops::NN::Conv::Conv3DBackpropV2CompileInfo>(TilingParseForConv3DBackpropInputV2);

} // namespace Conv
} // namespace NN
} // namespace Ops
