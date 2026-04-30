/**
* Copyright (c) 2026 Huawei Technologies Co., Ltd.
* This program is free software, you can redistribute it and/or modify it under the terms and conditions of
* CANN Open Software License Agreement Version 2.0 (the "License").
* Please refer to the License for details. You may not use this file except in compliance with the License.
* THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
* INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
* See LICENSE in the root of the software repository for the full text of the License.
*/

#include <algorithm>
#include <cstdint>

#include "register/op_def_registry.h"
#include "register/op_impl_registry.h"
#include "platform/platform_ascendc.h"
#include "op_common/log/log.h"
#include "atvoss/elewise/elewise_tiling.h"
#include "activation/hard_swish_v2/op_kernel/arch35/hard_swish_v2_dag.h"
#include "activation/hard_swish_v2/op_kernel/arch35/hard_swish_v2_tiling_data.h"
#include "activation/hard_swish_v2/op_kernel/arch35/hard_swish_v2_tiling_key.h"

namespace optiling {
using namespace ge;
using namespace HardSwishV2Op;
using namespace Ops::Base;

namespace {
constexpr uint64_t SYS_WORKSPACE = 0;
constexpr int64_t UB_RESERVED_BYTES = 8 * 1024;
constexpr int64_t MIN_UB_CHUNKS_PER_CORE = 4;

inline int64_t CeilDiv(int64_t value, int64_t divisor)
{
    return (value + divisor - 1) / divisor;
}

inline int64_t AlignDown(int64_t value, int64_t align)
{
    return (value / align) * align;
}

inline int64_t ComputeNumel(const gert::Shape& shape)
{
    if (shape.GetDimNum() == 0) {
        return 1;
    }
    int64_t total = 1;
    for (size_t i = 0; i < shape.GetDimNum(); ++i) {
        int64_t dim = shape.GetDim(i);
        if (dim == 0) {
            return 0;
        }
        total *= dim;
    }
    return total;
}

inline int64_t ComputeUbFactor(int64_t ubSize, ge::DataType dtype)
{
    int64_t availableUb = std::max<int64_t>(ubSize - UB_RESERVED_BYTES, ubSize / 2);
    int64_t alignElems = (dtype == ge::DT_FLOAT) ? 8 : 16;
    int64_t bytesPerElem = 12;
    if (dtype == ge::DT_FLOAT16) {
        bytesPerElem = 6;
    }
    int64_t ubFactor = AlignDown(availableUb / bytesPerElem, alignElems);
    return std::max<int64_t>(ubFactor, alignElems);
}

inline int64_t ComputeCoreNum(int64_t totalNum, int64_t ubFactor, int64_t maxCoreNum)
{
    if (totalNum == 0) {
        return 1;
    }
    int64_t target = CeilDiv(totalNum, ubFactor * MIN_UB_CHUNKS_PER_CORE);
    target = std::max<int64_t>(target, 1);
    return std::min<int64_t>(target, maxCoreNum);
}
}

struct HardSwishV2CompileInfo {
    uint64_t coreNum;
    uint64_t ubSize;
};

class HardSwishV2Tiling {
public:
    explicit HardSwishV2Tiling(gert::TilingContext* context) : tilingContext_(context) {}

    ge::graphStatus RunTiling()
    {
        auto compileInfo = tilingContext_->GetCompileInfo<HardSwishV2CompileInfo>();
        OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, compileInfo);
        auto inputShape = tilingContext_->GetInputShape(0);
        auto inputDesc = tilingContext_->GetInputDesc(0);
        auto outputDesc = tilingContext_->GetOutputDesc(0);
        auto tiling = tilingContext_->GetTilingData<HardSwishV2TilingData>();
        OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, inputShape);
        OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, inputDesc);
        OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, outputDesc);
        OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, tiling);

        ge::DataType inputDtype = inputDesc->GetDataType();
        ge::DataType outputDtype = outputDesc->GetDataType();
        OP_CHECK_IF(inputDtype != outputDtype,
            OP_LOGE(tilingContext_, "input/output dtype mismatch"),
            return ge::GRAPH_FAILED);
        OP_CHECK_IF(
            inputDtype != ge::DT_FLOAT16 && inputDtype != ge::DT_BF16 && inputDtype != ge::DT_FLOAT,
            OP_LOGE(tilingContext_, "unsupported dtype %d", static_cast<int>(inputDtype)),
            return ge::GRAPH_FAILED);

        int64_t totalNum = ComputeNumel(inputShape->GetStorageShape());
        size_t* workspace = tilingContext_->GetWorkspaceSizes(1);
        OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, workspace);
        workspace[0] = SYS_WORKSPACE;

        if (inputDtype == ge::DT_BF16) {
            ElewiseBaseTiling elewiseBaseTiling(tilingContext_);
            auto status = elewiseBaseTiling.DoTiling<GraphHardSwishV2<bfloat16_t, float>::OpDag>(tiling->elewiseTiling);
            OP_CHECK_IF(status != ge::GRAPH_SUCCESS,
                OP_LOGE(tilingContext_, "bf16 elewise tiling failed"),
                return ge::GRAPH_FAILED);
            tiling->totalNum = totalNum;
            tiling->ubFactor = 0;
            tiling->blockFactor = 0;
            tilingContext_->SetBlockDim(tiling->elewiseTiling.blockNum);
            tilingContext_->SetTilingKey(
                GET_TPL_TILING_KEY(static_cast<uint64_t>(tiling->elewiseTiling.scheMode), HARDSWISH_TPL_DTYPE_BF16));
        } else {
            int64_t ubFactor = ComputeUbFactor(static_cast<int64_t>(compileInfo->ubSize), inputDtype);
            int64_t coreNum = ComputeCoreNum(totalNum, ubFactor, static_cast<int64_t>(compileInfo->coreNum));
            int64_t blockFactor = (totalNum == 0) ? 0 : CeilDiv(totalNum, coreNum);

            tiling->totalNum = totalNum;
            tiling->ubFactor = ubFactor;
            tiling->blockFactor = blockFactor;
            tiling->elewiseTiling = {};
            tilingContext_->SetBlockDim(coreNum);
            if (inputDtype == ge::DT_FLOAT) {
                tilingContext_->SetTilingKey(GET_TPL_TILING_KEY(HARDSWISH_TPL_SCH_MODE_0, HARDSWISH_TPL_DTYPE_FP32));
            } else {
                tilingContext_->SetTilingKey(GET_TPL_TILING_KEY(HARDSWISH_TPL_SCH_MODE_0, HARDSWISH_TPL_DTYPE_FP16));
            }
        }
        return ge::GRAPH_SUCCESS;
    }

private:
    gert::TilingContext* tilingContext_;
};

static ge::graphStatus TilingForHardSwishV2(gert::TilingContext* context)
{
    OP_CHECK_NULL_WITH_CONTEXT(context, context->GetCompileInfo<HardSwishV2CompileInfo>());
    HardSwishV2Tiling tiling(context);
    return tiling.RunTiling();
}

static ge::graphStatus TilingParseForHardSwishV2(gert::TilingParseContext* context)
{
    auto compileInfoPtr = context->GetCompiledInfo<HardSwishV2CompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfoPtr);
    auto platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    compileInfoPtr->coreNum = ascendcPlatform.GetCoreNumAiv();
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfoPtr->ubSize);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(HardSwishV2)
    .Tiling(TilingForHardSwishV2)
    .TilingParse<HardSwishV2CompileInfo>(TilingParseForHardSwishV2);

} // namespace optiling
