/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "fused_gate_matmul_sigmoid_mul_tiling.h"

#include <initializer_list>
#include "../../fused_gate_matmul_sigmoid_mul_shape.h"
#include "error_util.h"
#include "fused_gate_matmul_sigmoid_mul_tiling_strategy.h"
#include "securec.h"

namespace optiling::fused_gate_matmul_sigmoid_mul {
namespace {
using Ops::Base::CeilAlign;
using Ops::Base::CeilDiv;

constexpr size_t X_INDEX = 0;
constexpr size_t WEIGHT_INDEX = 1;
constexpr size_t ATTENTION_INDEX = 2;
constexpr size_t Y_INDEX = 0;
constexpr uint32_t BASE_K = 128;
constexpr uint32_t MAX_K_L1 = 512;
constexpr uint32_t L1_BUFFER_NUM = 2;
constexpr uint32_t L0_BUFFER_NUM = 2;
constexpr uint32_t WORKSPACE_ALIGN = 128 / sizeof(float);

bool IsBf16Nd(const gert::CompileTimeTensorDesc& desc)
{
    return desc.GetDataType() == ge::DT_BF16 && ge::GetPrimaryFormat(desc.GetStorageFormat()) == ge::FORMAT_ND;
}
} // namespace

bool FusedGateMatmulSigmoidMulTiling::IsCapable() { return true; }

ge::graphStatus FusedGateMatmulSigmoidMulTiling::GetPlatformInfo()
{
    auto* platform = context_->GetPlatformInfo();
    if (platform != nullptr) {
        auto ascendcPlatform = platform_ascendc::PlatformAscendC(platform);
        GetFusedGateMatmulSigmoidMulPlatformInfo(ascendcPlatform, platformInfo_);
    } else {
        const auto* compileInfo = context_->GetCompileInfo<FusedGateMatmulSigmoidMulCompileInfo>();
        OPS_CHECK_NULL_WITH_CONTEXT(context_, compileInfo);
        platformInfo_ = *compileInfo;
    }

    OP_TILING_CHECK(platformInfo_.socVersion != platform_ascendc::SocVersion::ASCEND950,
                    OP_LOGE(context_->GetNodeName(), "FusedGateMatmulSigmoidMul only supports Ascend 950."),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(platformInfo_.aicNum == 0 || platformInfo_.aivNum < FGM::AIV_PER_AIC,
                    OP_LOGE(context_->GetNodeName(), "FusedGateMatmulSigmoidMul requires an AIC and two AIVs."),
                    return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus FusedGateMatmulSigmoidMulTiling::GetShapeAttrsInfo()
{
    for (size_t index : {X_INDEX, WEIGHT_INDEX, ATTENTION_INDEX}) {
        const auto* desc = context_->GetInputDesc(index);
        OPS_CHECK_NULL_WITH_CONTEXT(context_, desc);
        OPS_CHECK_NULL_WITH_CONTEXT(context_, context_->GetInputShape(index));
        OP_TILING_CHECK(!IsBf16Nd(*desc), OP_LOGE(context_->GetNodeName(), "Input %zu must be BF16 ND.", index),
                        return ge::GRAPH_FAILED);
    }
    const auto* yDesc = context_->GetOutputDesc(Y_INDEX);
    const auto* yShape = context_->GetOutputShape(Y_INDEX);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, yDesc);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, yShape);
    OP_TILING_CHECK(!IsBf16Nd(*yDesc), OP_LOGE(context_->GetNodeName(), "Output y must be BF16 ND."),
                    return ge::GRAPH_FAILED);

    const auto& x = context_->GetInputShape(X_INDEX)->GetStorageShape();
    const auto& weight = context_->GetInputShape(WEIGHT_INDEX)->GetStorageShape();
    const auto& attention = context_->GetInputShape(ATTENTION_INDEX)->GetStorageShape();
    OP_TILING_CHECK(!FGM::CheckConcreteShapes(x, weight, attention) || yShape->GetStorageShape() != attention,
                    OP_LOGE(context_->GetNodeName(),
                            "Expected x [M,K], weight [N,K], attention and y [M,N,D], with N <= 128 and K <= 65535."),
                    return ge::GRAPH_FAILED);

    auto& params = tilingData_.params;
    params.m = static_cast<uint32_t>(x.GetDim(0));
    params.n = static_cast<uint32_t>(weight.GetDim(0));
    params.k = static_cast<uint32_t>(x.GetDim(1));
    params.d = static_cast<uint32_t>(attention.GetDim(2));
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus FusedGateMatmulSigmoidMulTiling::DoOpTiling()
{
    auto& params = tilingData_.params;
    if (params.m == 0 || params.n == 0 || params.d == 0) {
        return ge::GRAPH_SUCCESS;
    }

    const uint32_t availableCoreNum = std::min(platformInfo_.aicNum, platformInfo_.aivNum / FGM::AIV_PER_AIC);
    const auto coreTiling = strategy::GetCoreTiling(params.m, availableCoreNum);
    params.usedCoreNum = coreTiling.usedCoreNum;
    cvStages_ = coreTiling.cvStages;
    tilingData_.cubeTiling.baseM = coreTiling.baseM;
    if (params.k != 0) {
        auto ret = SetCubeTiling();
        if (ret != ge::GRAPH_SUCCESS) {
            return ret;
        }
    }
    return CheckUbSize();
}

ge::graphStatus FusedGateMatmulSigmoidMulTiling::SetCubeTiling()
{
    auto& params = tilingData_.params;
    auto& cubeTiling = tilingData_.cubeTiling;
    const uint32_t alignedM = CeilAlign(cubeTiling.baseM, FGM::CUBE_ALIGN);
    const uint32_t alignedN = CeilAlign(params.n, FGM::CUBE_ALIGN);
    const uint32_t alignedK = CeilAlign(params.k, FGM::CUBE_ALIGN);
    cubeTiling.baseK = std::min(BASE_K, alignedK);
    cubeTiling.kL1 = std::min(MAX_K_L1, alignedK);
    cubeTiling.l1BufferNum = L1_BUFFER_NUM;

    const uint64_t aL1Bytes = static_cast<uint64_t>(alignedM) * cubeTiling.kL1 * FGM::BF16_BYTES;
    const uint64_t fullWeightBytes = static_cast<uint64_t>(alignedN) * alignedK * FGM::BF16_BYTES;
    fullLoadWeight_ = L1_BUFFER_NUM * aL1Bytes + fullWeightBytes <= platformInfo_.l1Size ? FGM_FULL_LOAD_WEIGHT :
                                                                                           FGM_STREAM_WEIGHT;
    const uint64_t bL1Bytes = static_cast<uint64_t>(alignedN) * cubeTiling.kL1 * FGM::BF16_BYTES;
    const uint64_t aL0Bytes = static_cast<uint64_t>(alignedM) * cubeTiling.baseK * FGM::BF16_BYTES;
    const uint64_t bL0Bytes = static_cast<uint64_t>(alignedN) * cubeTiling.baseK * FGM::BF16_BYTES;
    const uint64_t cL0Bytes = static_cast<uint64_t>(alignedM) * alignedN * sizeof(float);
    OP_TILING_CHECK(
        (fullLoadWeight_ == FGM_STREAM_WEIGHT && L1_BUFFER_NUM * (aL1Bytes + bL1Bytes) > platformInfo_.l1Size) ||
            L0_BUFFER_NUM * aL0Bytes > platformInfo_.l0aSize || L0_BUFFER_NUM * bL0Bytes > platformInfo_.l0bSize ||
            cvStages_ * cL0Bytes > platformInfo_.l0cSize,
        OP_LOGE(context_->GetNodeName(), "FusedGateMatmulSigmoidMul Cube tile exceeds on-chip capacity."),
        return ge::GRAPH_FAILED);

    params.workspaceTileElements = CeilAlign(cubeTiling.baseM * params.n, WORKSPACE_ALIGN);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus FusedGateMatmulSigmoidMulTiling::CheckUbSize() const
{
    const auto& params = tilingData_.params;
    const uint32_t headsPerAiv = CeilDiv(tilingData_.cubeTiling.baseM * params.n, FGM::AIV_PER_AIC);
    const uint64_t gateElements = CeilAlign(headsPerAiv, FGM::FP32_VECTOR_ELEMENTS);
    // Use one FP32 tile and one BF16 tile for gates, and one attention input/output pair per stage.
    const uint64_t gateBytes = params.k == 0 ? 0 : gateElements * (sizeof(float) + FGM::BF16_BYTES);
    const uint64_t attentionBytes = (FGM::UB_ATTENTION_CHUNK + FGM::FP32_VECTOR_ELEMENTS) * FGM::BF16_BYTES;
    OP_TILING_CHECK(gateBytes + 2 * cvStages_ * attentionBytes > platformInfo_.ubSize,
                    OP_LOGE(context_->GetNodeName(), "FusedGateMatmulSigmoidMul epilogue exceeds UB capacity."),
                    return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus FusedGateMatmulSigmoidMulTiling::DoLibApiTiling() { return ge::GRAPH_SUCCESS; }

uint64_t FusedGateMatmulSigmoidMulTiling::GetTilingKey() const
{
    return GET_TPL_TILING_KEY(cvStages_, fullLoadWeight_);
}

ge::graphStatus FusedGateMatmulSigmoidMulTiling::GetWorkspaceSize()
{
    auto* workspace = context_->GetWorkspaceSizes(1);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, workspace);
    const auto& params = tilingData_.params;
    const uint64_t userWorkspace = params.usedCoreNum * cvStages_ * params.workspaceTileElements * sizeof(float);
    workspace[0] = userWorkspace == 0 ? 0 : platformInfo_.sysWorkspaceSize + userWorkspace;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus FusedGateMatmulSigmoidMulTiling::PostTiling()
{
    auto* raw = context_->GetRawTilingData();
    OPS_CHECK_NULL_WITH_CONTEXT(context_, raw);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, raw->GetData());
    static_assert(sizeof(FGM::FusedGateMatmulSigmoidMulTilingData) % sizeof(uint64_t) == 0);
    OP_TILING_CHECK(memcpy_s(raw->GetData(), raw->GetCapacity(), &tilingData_, sizeof(tilingData_)) != EOK,
                    OP_LOGE(context_->GetNodeName(), "Failed to copy FusedGateMatmulSigmoidMul tiling data."),
                    return ge::GRAPH_FAILED);
    raw->SetDataSize(sizeof(tilingData_));
    context_->SetBlockDim(tilingData_.params.usedCoreNum);
    return ge::GRAPH_SUCCESS;
}

} // namespace optiling::fused_gate_matmul_sigmoid_mul
