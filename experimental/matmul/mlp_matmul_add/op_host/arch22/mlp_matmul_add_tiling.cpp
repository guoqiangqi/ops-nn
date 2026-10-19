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
 * \file mlp_matmul_add_tiling.cpp
 * \brief MlpMatmulAdd tiling 实现：y = a @ b + c（kernel 逻辑与源仓保持一致）
 */
#include "mlp_matmul_add_tiling.h"

#include <algorithm>
#include <cmath>

#include "log/log.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling/tiling_api.h"

using namespace ge;

namespace optiling {

// some indexs
constexpr uint32_t A_INDEX = 0;
constexpr uint32_t B_INDEX = 1;
constexpr uint32_t C_INDEX = 2;
constexpr uint32_t TRANS_A_ATTR_INDEX = 0;
constexpr uint32_t TRANS_B_ATTR_INDEX = 1;
constexpr uint32_t AICORE_NUM_ATTR_INDEX = 2;

// some best knows
constexpr int64_t BEST_L1_PARTA = 256 * 1024;
constexpr int64_t BEST_L1_PARTB = 128 * 1024;
constexpr int64_t BEST_BASEN = 256;
constexpr uint64_t DOUBLE_BUFFER_L0A_L0B = 2;
constexpr uint64_t DOUBLE_BUFFER_STEPKA_STEPKB = 2;

// some tools
constexpr uint32_t INVERSE_FIFTEEN = ~15;
constexpr uint32_t FP32_DATATYPE_SIZE = 4;
constexpr uint32_t SYS_WORKSPACE_SIZE = 16 * 1024 * 1024;
constexpr uint32_t ASCENDC_MAMTUL_MAX_STRIDE = 65535;
constexpr uint32_t AIV_AIC_RATIO = 2;

// tiling keys
constexpr uint64_t TILING_KEY_FP16_0_0_C_32 = 0;
constexpr uint64_t TILING_KEY_FP16_0_1_C_32 = 1;
constexpr uint64_t TILING_KEY_FP16_1_0_C_32 = 2;
constexpr uint64_t TILING_KEY_FP16_1_1_C_32 = 3;

constexpr uint64_t TILING_KEY_BF16_0_0_C_32 = 4;
constexpr uint64_t TILING_KEY_BF16_0_1_C_32 = 5;
constexpr uint64_t TILING_KEY_BF16_1_0_C_32 = 6;
constexpr uint64_t TILING_KEY_BF16_1_1_C_32 = 7;

// for tuning:
constexpr int32_t SINGLE_M = 256;
constexpr int32_t SINGLE_N = 256;

inline uint32_t SixteenAlign(uint32_t a)
{
    // 16向下对齐
    return a & INVERSE_FIFTEEN;
}
namespace {
uint64_t MatmulAddGetSizePlatForm(const platform_ascendc::CoreMemType memType,
                                  platform_ascendc::PlatformAscendC ascendcPlatform)
{
    uint64_t size;
    ascendcPlatform.GetCoreMemSize(memType, size);
    return size;
}

struct PlatFormMemSize {
    uint64_t ubSize;
    uint64_t l1Size;
    uint64_t l0CSize;
    uint64_t l0ASize;
    uint64_t l0BSize;

    explicit PlatFormMemSize(platform_ascendc::PlatformAscendC ascendcPlatform)
        : ubSize(MatmulAddGetSizePlatForm(platform_ascendc::CoreMemType::UB, ascendcPlatform)),
          l1Size(MatmulAddGetSizePlatForm(platform_ascendc::CoreMemType::L1, ascendcPlatform)),
          l0CSize(MatmulAddGetSizePlatForm(platform_ascendc::CoreMemType::L0_C, ascendcPlatform)),
          l0ASize(MatmulAddGetSizePlatForm(platform_ascendc::CoreMemType::L0_A, ascendcPlatform)),
          l0BSize(MatmulAddGetSizePlatForm(platform_ascendc::CoreMemType::L0_B, ascendcPlatform))
    {}
};
} // namespace
class MatmulAddTiling {
public:
    MatmulAddTilingData tilingData;
    ge::graphStatus Init(const gert::TilingContext* context, const platform_ascendc::PlatformAscendC& ascendcPlatform);
    ge::graphStatus RunFusionKernelTiling(gert::TilingContext* context,
                                          const platform_ascendc::PlatformAscendC& ascendcPlatform);

protected:
    ge::graphStatus CalMMTiling(const gert::TilingContext* context, PlatFormMemSize platFormMemSize);
    ge::graphStatus SetMMTiling(const gert::TilingContext* context, uint64_t l1Size, uint64_t l0CSize,
                                matmul_tiling::DataType matmulDtype, matmul_tiling::DataType TensorCType);

private:
    int32_t baseM_;
    int32_t baseN_;
    int32_t baseK_;

    int singleM_;
    int singleN_;

    bool transA_;
    bool transB_;
    int32_t inputAicoreNum_;

    int coreNum_;
    int aicNum_;
    int aivNum_;

    ge::DataType AType_;
    ge::DataType BType_;
    ge::DataType CType_;

    uint32_t ATypeSize_;
};

ge::graphStatus MatmulAddTiling::Init(const gert::TilingContext* context,
                                      const platform_ascendc::PlatformAscendC& ascendcPlatform)
{
    const gert::Shape& AShape = context->GetInputShape(A_INDEX)->GetStorageShape();
    const gert::Shape& BShape = context->GetInputShape(B_INDEX)->GetStorageShape();
    const gert::Shape& CShape = context->GetInputShape(C_INDEX)->GetStorageShape();

    transA_ = *(context->GetAttrs()->GetAttrPointer<bool>(TRANS_A_ATTR_INDEX));
    transB_ = *(context->GetAttrs()->GetAttrPointer<bool>(TRANS_B_ATTR_INDEX));
    inputAicoreNum_ = *(context->GetAttrs()->GetAttrPointer<int>(AICORE_NUM_ATTR_INDEX));

    // check dim
    if (AShape.GetDimNum() != 2) {
        OP_LOGE(context->GetNodeName(), "dim of input A is not 2");
        return ge::GRAPH_FAILED;
    }
    if (BShape.GetDimNum() != 2) {
        OP_LOGE(context->GetNodeName(), "dim of input B is not 2");
        return ge::GRAPH_FAILED;
    }
    if (CShape.GetDimNum() != 2) {
        OP_LOGE(context->GetNodeName(), "dim of input & output C is not 2");
        return ge::GRAPH_FAILED;
    }

    // check shape
    auto M = transA_ ? AShape.GetDim(1) : AShape.GetDim(0);
    auto Ka = transA_ ? AShape.GetDim(0) : AShape.GetDim(1);
    auto N = transB_ ? BShape.GetDim(0) : BShape.GetDim(1);
    auto Kb = transB_ ? BShape.GetDim(1) : BShape.GetDim(0);
    if (Ka != Kb) {
        OP_LOGE(context->GetNodeName(), "ka not equal to kb.");
        return ge::GRAPH_FAILED;
    }
    if (M != CShape.GetDim(0)) {
        OP_LOGE(context->GetNodeName(), "M not equal to shape(C)[0].");
        return ge::GRAPH_FAILED;
    }
    if (N != CShape.GetDim(1)) {
        OP_LOGE(context->GetNodeName(), "N not equal to shape(C)[1].");
        return ge::GRAPH_FAILED;
    }

    // check stride
    // from ascendc mamtul api: the stride should be in range [1, 65535] by default.
    auto strideA = transA_ ? M : Ka;
    auto strideB = transB_ ? Ka : N;
    if (strideA > ASCENDC_MAMTUL_MAX_STRIDE) {
        OP_LOGE(context->GetNodeName(), "StrideA is %d, exceeds max stride value limit: %d.", strideA,
                ASCENDC_MAMTUL_MAX_STRIDE);
        return ge::GRAPH_FAILED;
    }
    if (strideB > ASCENDC_MAMTUL_MAX_STRIDE) {
        OP_LOGE(context->GetNodeName(), "StrideB is %d, exceeds max stride value limit: %d.", strideB,
                ASCENDC_MAMTUL_MAX_STRIDE);
        return ge::GRAPH_FAILED;
    }

    // check dtype
    AType_ = context->GetInputDesc(A_INDEX)->GetDataType();
    BType_ = context->GetInputDesc(B_INDEX)->GetDataType();
    CType_ = context->GetInputDesc(C_INDEX)->GetDataType();
    if (AType_ != BType_) {
        OP_LOGE(context->GetNodeName(), "dtype mismatch between A and B");
        return ge::GRAPH_FAILED;
    }
    if (CType_ != ge::DT_FLOAT) {
        OP_LOGE(context->GetNodeName(), "dtype of C is not fp32.");
        return ge::GRAPH_FAILED;
    }
    if (AType_ != ge::DT_FLOAT16 && AType_ != ge::DT_BF16) {
        OP_LOGE(context->GetNodeName(), "Dtype of input is not fp16 or bf16.");
        return ge::GRAPH_FAILED;
    }

    ATypeSize_ = (AType_ == ge::DT_BF16 || AType_ == ge::DT_FLOAT16) ? 2 : 4;

    coreNum_ = ascendcPlatform.GetCoreNumAiv();
    aicNum_ = ascendcPlatform.GetCoreNumAic();
    aivNum_ = ascendcPlatform.GetCoreNumAiv();

    singleM_ = SINGLE_M;
    singleN_ = SINGLE_N;

    tilingData.matmulAddBaseParams.set_M(M);
    tilingData.matmulAddBaseParams.set_N(N);
    tilingData.matmulAddBaseParams.set_K(Ka);
    tilingData.matmulAddBaseParams.set_singleM(singleM_);
    tilingData.matmulAddBaseParams.set_singleN(singleN_);
    tilingData.matmulAddBaseParams.set_transA(transA_);
    tilingData.matmulAddBaseParams.set_transB(transB_);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MatmulAddTiling::RunFusionKernelTiling(gert::TilingContext* context,
                                                       const platform_ascendc::PlatformAscendC& ascendcPlatform)
{
    static const PlatFormMemSize platFormMemSize(ascendcPlatform);

    if (coreNum_ == 0 || platFormMemSize.ubSize == 0 || platFormMemSize.l1Size == 0 || platFormMemSize.l0CSize == 0 ||
        platFormMemSize.l0ASize == 0 || platFormMemSize.l0BSize == 0) {
        OP_LOGE(context->GetNodeName(),
                "platform info is invalid, coreNum_=%u, ubSize=%lu, l1Size=%lu, l0CSize=%lu, l0ASize=%lu, "
                "l0BSize=%lu",
                coreNum_, platFormMemSize.ubSize, platFormMemSize.l1Size, platFormMemSize.l0CSize,
                platFormMemSize.l0ASize, platFormMemSize.l0BSize);
        return ge::GRAPH_FAILED;
    }

    // handle aicore number
    int validAicNum = aicNum_;
    if (inputAicoreNum_ > 0 && inputAicoreNum_ < aicNum_) {
        validAicNum = inputAicoreNum_;
    }
    context->SetBlockDim(validAicNum);
    tilingData.matmulAddBaseParams.set_usedCoreNum(validAicNum * AIV_AIC_RATIO);

    if (CalMMTiling(context, platFormMemSize) != ge::GRAPH_SUCCESS) {
        OP_LOGE(context->GetNodeName(), "MatmulAdd CalMMTiling failed");
        return ge::GRAPH_FAILED;
    }
    if (SetMMTiling(context, platFormMemSize.l1Size, platFormMemSize.l0CSize,
                    static_cast<matmul_tiling::DataType>(AType_),
                    static_cast<matmul_tiling::DataType>(CType_)) != ge::GRAPH_SUCCESS) {
        OP_LOGE(context->GetNodeName(), "MatmulAdd SetMMTiling failed");
        return ge::GRAPH_FAILED;
    }
    // TCubeTiling的used core num还是设成aicNum
    tilingData.mmTilingData.set_usedCoreNum(validAicNum);

    // set workspaces
    size_t* workspaces = context->GetWorkspaceSizes(1);
    // 用户需要48*128*256*4=6MB的空间，每个core 128KB
    // TensorC如果使用bf16类型，不需要这么多workspace，目前这里先不动，申请多一点没什么问题，总量并不大
    workspaces[0] = SYS_WORKSPACE_SIZE + aivNum_ * singleM_ * singleN_ * sizeof(float);

    // set tilingkey
    if (AType_ == ge::DT_FLOAT16) {
        if (transA_ == false && transB_ == false) {
            context->SetTilingKey(TILING_KEY_FP16_0_0_C_32);
        } else if (transA_ == false && transB_ == true) {
            context->SetTilingKey(TILING_KEY_FP16_0_1_C_32);
        } else if (transA_ == true && transB_ == false) {
            context->SetTilingKey(TILING_KEY_FP16_1_0_C_32);
        } else if (transA_ == true && transB_ == true) {
            context->SetTilingKey(TILING_KEY_FP16_1_1_C_32);
        }
    } else if (AType_ == ge::DT_BF16) {
        if (transA_ == false && transB_ == false) {
            context->SetTilingKey(TILING_KEY_BF16_0_0_C_32);
        } else if (transA_ == false && transB_ == true) {
            context->SetTilingKey(TILING_KEY_BF16_0_1_C_32);
        } else if (transA_ == true && transB_ == false) {
            context->SetTilingKey(TILING_KEY_BF16_1_0_C_32);
        } else if (transA_ == true && transB_ == true) {
            context->SetTilingKey(TILING_KEY_BF16_1_1_C_32);
        }
    }

    tilingData.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tilingData.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MatmulAddTiling::SetMMTiling(const gert::TilingContext* context, uint64_t l1Size, uint64_t l0CSize,
                                             matmul_tiling::DataType matmulDtype, matmul_tiling::DataType TensorCType)
{
    matmul_tiling::MatmulApiTiling mm;
    mm.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmulDtype, transA_);
    mm.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmulDtype, transB_);
    // c type需要使用fp32
    mm.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, TensorCType);

    mm.SetOrgShape(tilingData.matmulAddBaseParams.get_M(), tilingData.matmulAddBaseParams.get_N(),
                   tilingData.matmulAddBaseParams.get_K());
    mm.SetShape(singleM_, singleN_, baseK_);
    mm.SetFixSplit(baseM_, baseN_, baseK_);
    mm.SetBufferSpace(l1Size, l0CSize, -1);
    if (mm.GetTiling(tilingData.mmTilingData) == -1) {
        OP_LOGE(context->GetNodeName(), "matmul getTiling failed.");
        return ge::GRAPH_FAILED;
    }

    uint32_t mmStepKa = (BEST_L1_PARTB >> 1) / (baseM_ * baseK_ * ATypeSize_);
    uint32_t mmStepKb = (BEST_L1_PARTA >> 1) / (baseN_ * baseK_ * ATypeSize_);

    if (mmStepKa > mmStepKb) {
        mmStepKa = mmStepKa / mmStepKb * mmStepKb;
    } else if (mmStepKa < mmStepKb) {
        mmStepKb = mmStepKb / mmStepKa * mmStepKa;
    }
    uint32_t stepM = 1; // 1: stepM set fixed value 1
    uint32_t stepN = 1; // 1: stepN set fixed value 1
    uint32_t mmDepthA1 = mmStepKa * DOUBLE_BUFFER_STEPKA_STEPKB * stepM;
    uint32_t mmDepthB1 = mmStepKb * DOUBLE_BUFFER_STEPKA_STEPKB * stepN;
    tilingData.mmTilingData.set_shareMode(0);
    tilingData.mmTilingData.set_shareL1Size(l1Size);
    tilingData.mmTilingData.set_shareL0CSize(l0CSize);
    tilingData.mmTilingData.set_dbL0C(1);
    tilingData.mmTilingData.set_baseM(baseM_);
    tilingData.mmTilingData.set_baseN(baseN_);
    tilingData.mmTilingData.set_baseK(baseK_);
    tilingData.mmTilingData.set_stepKa(mmStepKa);
    tilingData.mmTilingData.set_depthA1(mmDepthA1);
    tilingData.mmTilingData.set_stepKb(mmStepKb);
    tilingData.mmTilingData.set_depthB1(mmDepthB1);

    tilingData.mmTilingData.set_stepM(stepM);
    tilingData.mmTilingData.set_stepN(stepN);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MatmulAddTiling::CalMMTiling(const gert::TilingContext* context, PlatFormMemSize platFormMemSize)
{
    baseN_ = BEST_BASEN;
    // 基于使能double buffer的L0B内存计算baseK
    baseK_ = (platFormMemSize.l0BSize / DOUBLE_BUFFER_L0A_L0B) / (BEST_BASEN * ATypeSize_);
    baseK_ = SixteenAlign(baseK_);
    if (baseK_ == 0) {
        OP_LOGE(context->GetNodeName(), "baseK_ canot be 0.");
        return ge::GRAPH_FAILED;
    }
    // 基于使能double buffer的L0A内存和L0C内存计算baseM(cube)
    uint32_t maxBaseM = platFormMemSize.l0CSize / (BEST_BASEN * FP32_DATATYPE_SIZE);
    baseM_ = std::min<uint32_t>((platFormMemSize.l0ASize / DOUBLE_BUFFER_L0A_L0B) / (baseK_ * ATypeSize_), maxBaseM);
    baseM_ = SixteenAlign(baseM_);
    if (baseM_ == 0) {
        OP_LOGE(context->GetNodeName(), "baseM_ canot be 0.");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingMatmulAdd(gert::TilingContext* context)
{
    MatmulAddTiling matmulAddTiling;
    platform_ascendc::PlatformAscendC ascendcPlatform(context->GetPlatformInfo());
    if (matmulAddTiling.Init(context, ascendcPlatform) != ge::GRAPH_SUCCESS) {
        OP_LOGE(context->GetNodeName(), "MatmulAdd tiling init failed.");
        return ge::GRAPH_FAILED;
    }
    return matmulAddTiling.RunFusionKernelTiling(context, ascendcPlatform);
}

static ge::graphStatus TilingFunc(gert::TilingContext* context) { return TilingMatmulAdd(context); }

IMPL_OP_OPTILING(MlpMatmulAdd).Tiling(TilingFunc);
} // namespace optiling
