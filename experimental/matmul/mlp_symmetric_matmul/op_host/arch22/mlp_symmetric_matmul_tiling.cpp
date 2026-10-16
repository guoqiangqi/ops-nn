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
 * \file mlp_symmetric_matmul_tiling.cpp
 * \brief MlpSymmetricMatmul tiling 实现：对称矩阵乘的多核切分与 Cube tiling
 */
#include "mlp_symmetric_matmul_tiling.h"

#include <algorithm>
#include <cmath>
#include <vector>

#include "log/log.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling/tiling_api.h"

using namespace ge;
using namespace AscendC;

namespace optiling {

// some best knows
constexpr int64_t BEST_L1_PARTA = 256 * 1024;
constexpr int64_t BEST_L1_PARTB = 128 * 1024;
constexpr int64_t BEST_BASEN = 256;
constexpr uint64_t DOUBLE_BUFFER_L0A_L0B = 2;
constexpr uint64_t DOUBLE_BUFFER_STEPKA_STEPKB = 2;

// some tools
constexpr uint32_t INVERSE_FIFTEEN = ~15;
constexpr uint32_t FP32_DATATYPE_SIZE = 4;
constexpr uint32_t FP16_BF16_DATATYPE_SIZE = 2;
constexpr uint32_t SYS_WORKSPACE_SIZE = 16 * 1024 * 1024;
constexpr uint32_t ASCENDC_MAMTUL_MAX_STRIDE = 65535;
constexpr uint32_t AIV_AIC_RATIO = 2;

// tiling keys
constexpr uint64_t TILING_KEY_FP16_0_0 = 0;
constexpr uint64_t TILING_KEY_FP16_0_1 = 1;
constexpr uint64_t TILING_KEY_BF16_0_0 = 2;
constexpr uint64_t TILING_KEY_BF16_0_1 = 3;
constexpr uint64_t TILING_KEY_FP32_0_0 = 4;
constexpr uint64_t TILING_KEY_FP32_0_1 = 5;
constexpr uint64_t TILING_KEY_FP16_0_0_3d = 6;
constexpr uint64_t TILING_KEY_FP16_0_1_3d = 7;
constexpr uint64_t TILING_KEY_BF16_0_0_3d = 8;
constexpr uint64_t TILING_KEY_BF16_0_1_3d = 9;
constexpr uint64_t TILING_KEY_FP32_0_0_3d = 10;
constexpr uint64_t TILING_KEY_FP32_0_1_3d = 11;

// for tuning:
constexpr int32_t SINGLE_M = 256;
constexpr int32_t SINGLE_N = 256; // fix to 256
// GetConfusionTransposeMaxMinTmpSize得到当前trans shape下ub shard buf尺寸为0
constexpr int32_t TRANS_M_SIZE = 64;
constexpr int32_t TRANS_N_SIZE = 256;

// some constants
constexpr uint32_t C_ALIGNMENT = SINGLE_N;

inline uint32_t SixteenAlign(uint32_t a)
{
    // 16向下对齐
    return a & INVERSE_FIFTEEN;
}

inline uint32_t GetDataTypeSize(ge::DataType dataType)
{
    return (dataType == ge::DT_FLOAT16 || dataType == ge::DT_BF16) ? FP16_BF16_DATATYPE_SIZE : FP32_DATATYPE_SIZE;
}

namespace {
uint64_t SymmetricMatmulGetSizePlatForm(const platform_ascendc::CoreMemType memType,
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
        : ubSize(SymmetricMatmulGetSizePlatForm(platform_ascendc::CoreMemType::UB, ascendcPlatform)),
          l1Size(SymmetricMatmulGetSizePlatForm(platform_ascendc::CoreMemType::L1, ascendcPlatform)),
          l0CSize(SymmetricMatmulGetSizePlatForm(platform_ascendc::CoreMemType::L0_C, ascendcPlatform)),
          l0ASize(SymmetricMatmulGetSizePlatForm(platform_ascendc::CoreMemType::L0_A, ascendcPlatform)),
          l0BSize(SymmetricMatmulGetSizePlatForm(platform_ascendc::CoreMemType::L0_B, ascendcPlatform))
    {}
};
} // namespace

class SymmetricMatmulTiling {
public:
    SymmetricMatmulTilingData tilingData;
    ge::graphStatus Init(const gert::TilingContext* context, const platform_ascendc::PlatformAscendC& ascendcPlatform);
    ge::graphStatus RunFusionKernelTiling(gert::TilingContext* context,
                                          const platform_ascendc::PlatformAscendC& ascendcPlatform);

protected:
    ge::graphStatus CalMMTiling(const gert::TilingContext* context, PlatFormMemSize platFormMemSize);
    ge::graphStatus SetMMTiling(const gert::TilingContext* context, uint64_t l1Size, uint64_t l0CSize,
                                matmul_tiling::DataType matmulDtype);

private:
    int32_t baseM_;
    int32_t baseN_;
    int32_t baseK_;

    int singleM_;
    int singleN_;

    bool transB_;
    int32_t inputAicoreNum_;
    bool loopBatch_ = false;

    int coreNum_;
    int aicNum_;
    int aivNum_;

    ge::DataType AType_;
    uint32_t ATypeSize_;
};

ge::graphStatus SymmetricMatmulTiling::Init(const gert::TilingContext* context,
                                            const platform_ascendc::PlatformAscendC& ascendcPlatform)
{
    const gert::Shape& aShape = context->GetInputShape(0)->GetStorageShape();
    transB_ = *(context->GetAttrs()->GetAttrPointer<bool>(0));
    inputAicoreNum_ = static_cast<int32_t>(*(context->GetAttrs()->GetAttrPointer<int64_t>(1)));

    // check dim
    if (aShape.GetDimNum() != 2 && aShape.GetDimNum() != 3) {
        OP_LOGE(context->GetNodeName(), "dim of input A is not 2 or 3");
        return ge::GRAPH_FAILED;
    }
    if (aShape.GetDimNum() == 3) {
        loopBatch_ = true;
    }
    int B = 0;
    int M;
    int N;
    int K;
    if (loopBatch_) {
        B = aShape.GetDim(0);
        M = aShape.GetDim(1);
        N = M;
        K = aShape.GetDim(2);
    } else {
        M = aShape.GetDim(0);
        N = M;
        K = aShape.GetDim(1);
    }
    // check alignment
    if (M % C_ALIGNMENT != 0) {
        OP_LOGE(context->GetNodeName(), "M is %d, not align to %d.", M, C_ALIGNMENT);
        return ge::GRAPH_FAILED;
    }
    // check stride
    // from ascendc mamtul api: the stride should be in range [1, 65535] by default.
    auto strideA = K;
    if (strideA > ASCENDC_MAMTUL_MAX_STRIDE) {
        OP_LOGE(context->GetNodeName(), "StrideA is %d, exceeds max stride value limit: %d.", strideA,
                ASCENDC_MAMTUL_MAX_STRIDE);
        return ge::GRAPH_FAILED;
    }

    // check dtype
    AType_ = context->GetInputDesc(0)->GetDataType();
    if (AType_ != ge::DT_FLOAT16 && AType_ != ge::DT_BF16 && AType_ != ge::DT_FLOAT) {
        OP_LOGE(context->GetNodeName(), "Dtype of input is not in fp16 / bf16 / fp32.");
        return ge::GRAPH_FAILED;
    }

    ATypeSize_ = GetDataTypeSize(AType_);

    coreNum_ = ascendcPlatform.GetCoreNumAiv();
    aicNum_ = ascendcPlatform.GetCoreNumAic();
    aivNum_ = ascendcPlatform.GetCoreNumAiv();

    // calc total tiles
    int mTileNum = (M + SINGLE_M - 1) / SINGLE_M;
    // int validTileNum = 0;
    // for (int i = 0; i < mTileNum; ++i) {
    //   validTileNum += (((i + 1) * SINGLE_M + SINGLE_N - 1) / SINGLE_N); // 对于方阵成立
    // }
    int validTileNum = (1 + mTileNum) * mTileNum / 2; // 对于正方形tile成立
    if (loopBatch_) {
        validTileNum = B * validTileNum;
    }

    // set trans tiling
    std::vector<int64_t> shapeVec = {TRANS_M_SIZE, TRANS_N_SIZE};
    const ge::Shape srcShape(shapeVec);
    const uint32_t typeSize = sizeof(float);
    const uint32_t transposeTypeIn = 7;
    uint32_t maxValue = 11;
    uint32_t minValue = 11;
    GetConfusionTransposeMaxMinTmpSize(srcShape, typeSize, transposeTypeIn, maxValue, minValue);

    const uint32_t stackBufferSize = minValue;
    GetConfusionTransposeTilingInfo(srcShape, stackBufferSize, typeSize, transposeTypeIn, tilingData.transTilingData);

    singleM_ = SINGLE_M;
    singleN_ = SINGLE_N;

    tilingData.matmulBaseParams.set_B(B);
    tilingData.matmulBaseParams.set_M(M);
    tilingData.matmulBaseParams.set_N(N);
    tilingData.matmulBaseParams.set_K(K);
    tilingData.matmulBaseParams.set_transB(transB_);
    tilingData.matmulBaseParams.set_singleM(singleM_);
    tilingData.matmulBaseParams.set_singleN(singleN_);
    tilingData.matmulBaseParams.set_transMSize(TRANS_M_SIZE);
    tilingData.matmulBaseParams.set_transNSize(TRANS_N_SIZE);
    tilingData.matmulBaseParams.set_validTileNum(validTileNum);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SymmetricMatmulTiling::RunFusionKernelTiling(gert::TilingContext* context,
                                                             const platform_ascendc::PlatformAscendC& ascendcPlatform)
{
    static const PlatFormMemSize platFormMemSize(ascendcPlatform);

    if (coreNum_ == 0 || platFormMemSize.ubSize == 0 || platFormMemSize.l1Size == 0 || platFormMemSize.l0CSize == 0 ||
        platFormMemSize.l0ASize == 0 || platFormMemSize.l0BSize == 0) {
        OP_LOGE(context->GetNodeName(),
                "platform info is invalid, coreNum_=%u, ubSize=%lu, l1Size=%lu, l0CSize=%lu, l0ASize=%lu, l0BSize=%lu",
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
    tilingData.matmulBaseParams.set_usedCoreNum(validAicNum * AIV_AIC_RATIO);

    if (CalMMTiling(context, platFormMemSize) != ge::GRAPH_SUCCESS) {
        OP_LOGE(context->GetNodeName(), "MatmulAdd CalMMTiling failed");
        return ge::GRAPH_FAILED;
    }
    if (SetMMTiling(context, platFormMemSize.l1Size, platFormMemSize.l0CSize,
                    static_cast<matmul_tiling::DataType>(AType_)) != ge::GRAPH_SUCCESS) {
        OP_LOGE(context->GetNodeName(), "MatmulAdd SetMMTiling failed");
        return ge::GRAPH_FAILED;
    }
    // TCubeTiling的used core num还是设成aicNum
    tilingData.mmTilingData.set_usedCoreNum(validAicNum);

    // set workspaces
    size_t* workspaces = context->GetWorkspaceSizes(1);
    workspaces[0] = SYS_WORKSPACE_SIZE + aivNum_ * singleM_ * singleN_ * sizeof(float);

    // set tilingkey
    if (loopBatch_) {
        if (AType_ == ge::DT_FLOAT16) {
            if (transB_ == false) {
                context->SetTilingKey(TILING_KEY_FP16_0_0_3d);
            } else {
                context->SetTilingKey(TILING_KEY_FP16_0_1_3d);
            }
        } else if (AType_ == ge::DT_BF16) {
            if (transB_ == false) {
                context->SetTilingKey(TILING_KEY_BF16_0_0_3d);
            } else {
                context->SetTilingKey(TILING_KEY_BF16_0_1_3d);
            }
        } else { // fp32
            if (transB_ == false) {
                context->SetTilingKey(TILING_KEY_FP32_0_0_3d);
            } else {
                context->SetTilingKey(TILING_KEY_FP32_0_1_3d);
            }
        }
    } else {
        if (AType_ == ge::DT_FLOAT16) {
            if (transB_ == false) {
                context->SetTilingKey(TILING_KEY_FP16_0_0);
            } else {
                context->SetTilingKey(TILING_KEY_FP16_0_1);
            }
        } else if (AType_ == ge::DT_BF16) {
            if (transB_ == false) {
                context->SetTilingKey(TILING_KEY_BF16_0_0);
            } else {
                context->SetTilingKey(TILING_KEY_BF16_0_1);
            }
        } else {
            if (transB_ == false) {
                context->SetTilingKey(TILING_KEY_FP32_0_0);
            } else {
                context->SetTilingKey(TILING_KEY_FP32_0_1);
            }
        }
    }
    tilingData.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tilingData.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SymmetricMatmulTiling::SetMMTiling(const gert::TilingContext* context, uint64_t l1Size,
                                                   uint64_t l0CSize, matmul_tiling::DataType matmulDtype)
{
    matmul_tiling::MatmulApiTiling mm;
    mm.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmulDtype, false);
    mm.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmulDtype, transB_);
    // c type需要使用fp32
    mm.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_FLOAT);

    mm.SetOrgShape(tilingData.matmulBaseParams.get_M(), tilingData.matmulBaseParams.get_N(),
                   tilingData.matmulBaseParams.get_K());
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

ge::graphStatus SymmetricMatmulTiling::CalMMTiling(const gert::TilingContext* context, PlatFormMemSize platFormMemSize)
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

ge::graphStatus TilingSymmetricMatmul(gert::TilingContext* context)
{
    SymmetricMatmulTiling symmetricMatmulTiling;
    platform_ascendc::PlatformAscendC ascendcPlatform(context->GetPlatformInfo());
    if (symmetricMatmulTiling.Init(context, ascendcPlatform) != ge::GRAPH_SUCCESS) {
        OP_LOGE(context->GetNodeName(), "MatmulAdd tiling init failed.");
        return ge::GRAPH_FAILED;
    }
    return symmetricMatmulTiling.RunFusionKernelTiling(context, ascendcPlatform);
}

static ge::graphStatus TilingFunc(gert::TilingContext* context) { return TilingSymmetricMatmul(context); }

IMPL_OP_OPTILING(MlpSymmetricMatmul).Tiling(TilingFunc);
} // namespace optiling
