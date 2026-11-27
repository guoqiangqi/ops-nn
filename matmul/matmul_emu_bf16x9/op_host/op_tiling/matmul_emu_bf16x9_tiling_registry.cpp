/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "arch35/matmul_emu_bf16x9_tiling.h"
#include "arch35/matmul_emu_bf16x9_compile_info.h"

#include "register/op_impl_registry.h"
#include "error_util.h"
#include "matmul/common/op_host/matmul_error_report.h"
#include "op_host/tiling_templates_registry.h"

using optiling::matmul_emu_bf16x9::MatmulEmuBf16x9Tiling;

namespace {
static const int32_t MATMUL_EMU_BF16X9_TILING_PRIORITY = 0;
} // namespace

namespace optiling {

REGISTER_TILING_TEMPLATE("MatmulEmuBf16x9", MatmulEmuBf16x9Tiling, MATMUL_EMU_BF16X9_TILING_PRIORITY);

static ge::graphStatus MatmulEmuBf16x9TilingFunc(gert::TilingContext* context)
{
    OP_TILING_CHECK(
        context == nullptr,
        {
            Ops::NN::ReportMatmulTilingError("MatmulEmuBf16x9",
                                             "Tiling context is null; check the registered tiling invocation.");
        },
        return ge::GRAPH_FAILED);
    auto platformInfo = context->GetPlatformInfo();
    OP_TILING_CHECK(
        platformInfo == nullptr,
        {
            Ops::NN::ReportMatmulTilingError("MatmulEmuBf16x9",
                                             "Platform information is null; check tiling platform initialization.");
        },
        return ge::GRAPH_FAILED);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    // 仅 DAV_3510 (Ascend950/Ascend350)
    auto npuArch = ascendcPlatform.GetCurNpuArch();
    if (npuArch == NpuArch::DAV_3510) {
        return MatmulEmuBf16x9Tiling(context).DoTiling();
    }

    Ops::NN::ReportMatmulTilingError("MatmulEmuBf16x9",
                                     "MatmulEmuBf16x9 only supports Ascend950 and Ascend350, current npuArch is " +
                                         std::to_string(static_cast<uint32_t>(npuArch)) + ".");
    return ge::GRAPH_FAILED;
}

static ge::graphStatus TilingPrepareForMatmulEmuBf16x9(gert::TilingParseContext* context)
{
    OP_TILING_CHECK(
        context == nullptr,
        {
            Ops::NN::ReportMatmulTilingError("MatmulEmuBf16x9",
                                             "Tiling context is null; check the registered tiling invocation.");
        },
        return ge::GRAPH_FAILED);
    fe::PlatFormInfos* platformInfo = context->GetPlatformInfo();
    OP_TILING_CHECK(
        platformInfo == nullptr,
        {
            Ops::NN::ReportMatmulTilingError(
                "MatmulEmuBf16x9", "Platform information is null; check tiling-prepare context initialization.");
        },
        return ge::GRAPH_FAILED);
    auto compileInfoPtr = context->GetCompiledInfo<MatmulEmuBf16x9CompileInfo>();
    OP_TILING_CHECK(
        compileInfoPtr == nullptr,
        {
            Ops::NN::ReportMatmulTilingError(
                "MatmulEmuBf16x9", "Compile-info storage is null; check tiling-prepare context initialization.");
        },
        return ge::GRAPH_FAILED);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    compileInfoPtr->aicNum = ascendcPlatform.GetCoreNumAic();
    compileInfoPtr->aivNum = ascendcPlatform.GetCoreNumAiv();
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(MatmulEmuBf16x9)
    .Tiling(MatmulEmuBf16x9TilingFunc)
    .TilingParse<MatmulEmuBf16x9CompileInfo>(TilingPrepareForMatmulEmuBf16x9);
} // namespace optiling
