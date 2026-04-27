/**
* Copyright (c) 2026 Huawei Technologies Co., Ltd.
* This program is free software, you can redistribute it and/or modify it under the terms and conditions of
* CANN Open Software License Agreement Version 2.0 (the "License").
* Please refer to the License for details. You may not use this file except in compliance with the License.
* THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
* INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
* See LICENSE in the root of the software repository for the full text of the License.
*/

#include "register/op_def_registry.h"
#include "register/op_impl_registry.h"
#include "platform/platform_ascendc.h"
#include "op_common/log/log.h"
#include "op_common/atvoss/elewise/elewise_tiling.h"
#include "activation/hard_swish/op_kernel/arch35/hard_swish_dag.h"

namespace optiling {
using namespace ge;
using namespace Ops::Base;
using namespace HardSwishOp;

namespace {
constexpr uint64_t SYS_WORKSPACE = 16777216;
constexpr uint64_t HARDSWISH_TILING_KEY_FP16 = 0;
constexpr uint64_t HARDSWISH_TILING_KEY_BF16 = 1;
constexpr uint64_t HARDSWISH_TILING_KEY_FP32 = 2;
}

struct HardSwishCompileInfo {
    uint64_t coreNum;
    uint64_t ubSize;
};

class HardSwishTiling {
public:
    explicit HardSwishTiling(gert::TilingContext* context) : tilingContext_(context) {}

    ge::graphStatus RunTiling()
    {
        auto tiling = tilingContext_->GetTilingData<EleBaseTilingData16B>();
        OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, tiling);
        ElewiseBaseTiling elewiseBaseTiling(tilingContext_);
        OP_CHECK_IF(CalcOutputDtype() != ge::GRAPH_SUCCESS,
            OP_LOGE(tilingContext_, "get output dtype failed"),
            return ge::GRAPH_FAILED);

        ge::graphStatus res = ge::GRAPH_FAILED;
        if (outputDtype_ == ge::DT_FLOAT16) {
            res = elewiseBaseTiling.DoTiling<GraphHardSwish<half, float>::OpDag>(*tiling);
            tilingContext_->SetTilingKey(HARDSWISH_TILING_KEY_FP16);
        } else if (outputDtype_ == ge::DT_BF16) {
            res = elewiseBaseTiling.DoTiling<GraphHardSwish<bfloat16_t, float>::OpDag>(*tiling);
            tilingContext_->SetTilingKey(HARDSWISH_TILING_KEY_BF16);
        } else if (outputDtype_ == ge::DT_FLOAT) {
            res = elewiseBaseTiling.DoTiling<GraphHardSwish<float, float>::OpDag>(*tiling);
            tilingContext_->SetTilingKey(HARDSWISH_TILING_KEY_FP32);
        } else {
            OP_LOGE(tilingContext_, "unsupported dtype %d", static_cast<int>(outputDtype_));
            return ge::GRAPH_FAILED;
        }

        OP_CHECK_IF(res != ge::GRAPH_SUCCESS,
            OP_LOGE(tilingContext_, "DoTiling failed"),
            return ge::GRAPH_FAILED);

        size_t* workspace = tilingContext_->GetWorkspaceSizes(1);
        OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, workspace);
        workspace[0] = SYS_WORKSPACE;
        tilingContext_->SetBlockDim(elewiseBaseTiling.GetBlockDim());
        return ge::GRAPH_SUCCESS;
    }

private:
    ge::graphStatus CalcOutputDtype()
    {
        auto inputDesc = tilingContext_->GetInputDesc(0);
        auto outputDesc = tilingContext_->GetOutputDesc(0);
        OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, inputDesc);
        OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, outputDesc);
        auto inputDtype = inputDesc->GetDataType();
        outputDtype_ = outputDesc->GetDataType();
        OP_CHECK_IF(inputDtype != outputDtype_,
            OP_LOGE(tilingContext_, "input/output dtype mismatch"),
            return ge::GRAPH_FAILED);
        return ge::GRAPH_SUCCESS;
    }

    gert::TilingContext* tilingContext_;
    ge::DataType outputDtype_ = ge::DT_UNDEFINED;
};

static ge::graphStatus TilingForHardSwish(gert::TilingContext* context)
{
    OP_CHECK_NULL_WITH_CONTEXT(context, context->GetCompileInfo<HardSwishCompileInfo>());
    HardSwishTiling tiling(context);
    return tiling.RunTiling();
}

static ge::graphStatus TilingParseForHardSwish(gert::TilingParseContext* context)
{
    auto compileInfoPtr = context->GetCompiledInfo<HardSwishCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfoPtr);
    auto platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    compileInfoPtr->coreNum = ascendcPlatform.GetCoreNumAiv();
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfoPtr->ubSize);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(HardSwish)
    .Tiling(TilingForHardSwish)
    .TilingParse<HardSwishCompileInfo>(TilingParseForHardSwish);

} // namespace optiling
