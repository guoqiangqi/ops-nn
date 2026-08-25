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
 * \file weight_quant_batch_matmul_v2_iterbatch_tiling.cpp
 * \brief
 */

#include "weight_quant_batch_matmul_v2_iterbatch_tiling.h"

#include "matmul/common/op_host/math_util.h"
#include "matmul/weight_quant_batch_matmul_v2/op_kernel/arch35/weight_quant_batch_matmul_v2_arch35_tiling_data.h"
#include "../../../op_kernel/arch35/weight_quant_batch_matmul_v2_arch35_tiling_key.h"
#include "../weight_quant_batch_matmul_v2_tiling_key.h"
using namespace platform_ascendc;

namespace {
constexpr uint64_t CUBE_BLOCK = 16;
constexpr uint64_t L1_ALIGN_SIZE = 32;
constexpr uint64_t L2_ALIGN_SIZE = 128;
constexpr uint64_t CUBE_REDUCE_BLOCK = 32;
constexpr uint32_t BASIC_BLOCK_SIZE_128 = 128;
constexpr uint32_t BASIC_BLOCK_SIZE_256 = 256;
constexpr uint32_t BASIC_BLOCK_SIZE_512 = 512;
constexpr uint32_t NUM_HALF = 2;
constexpr uint32_t DB_SIZE = 2;
constexpr uint32_t DATA_SIZE_L0C = 4;
constexpr uint64_t WORKSPACE_SIZE = 16 * 1024 * 1024;
constexpr int32_t ITERBATCH_PRIORITY = 9;
} // namespace

namespace optiling {
namespace weight_quant_batch_matmul_v2 {
ge::graphStatus WeightQuantBatchMatmulV2IterbatchTiling::DoOpTiling()
{
    OP_LOGD(opName_, "DoOpTiling of iterate batch tiling strategy.");
    OP_TILING_CHECK(InstantiateTilingData() == ge::GRAPH_FAILED,
                    OP_LOGE(opName_, "unable to get pointer of tiling data"), return ge::GRAPH_FAILED);

    CalL1Tiling();
    tilingData_->shiftValue = shiftValue_;
    tilingData_->l2CacheDisable = SetDisableL2cache(basicTiling_.baseM, basicTiling_.baseK, basicTiling_.baseK,
                                                    basicTiling_.baseN);
    SetBatchParams();
    return ge::GRAPH_SUCCESS;
}

void WeightQuantBatchMatmulV2IterbatchTiling::CalL1Tiling()
{
    uint64_t calcBatch = 0;
    if (matmulInfoPtr_->batchX3 != matmulInfoPtr_->batchWeight3) {
        calcBatch = matmulInfoPtr_->batchY3;
    } else if (matmulInfoPtr_->batchX2 != matmulInfoPtr_->batchWeight2) {
        calcBatch = matmulInfoPtr_->batchY2 * matmulInfoPtr_->batchY3;
    } else if (matmulInfoPtr_->batchX1 != matmulInfoPtr_->batchWeight1) {
        calcBatch = matmulInfoPtr_->batchY1 * matmulInfoPtr_->batchY2 * matmulInfoPtr_->batchY3;
    } else {
        calcBatch = matmulInfoPtr_->batchY;
    }
    basicTiling_.usedCoreNum = std::min(static_cast<uint64_t>(compileInfoPtr_->aicNum), calcBatch);
    basicTiling_.singleCoreM = matmulInfoPtr_->mSize;
    basicTiling_.singleCoreN = matmulInfoPtr_->nSize;
    basicTiling_.singleCoreK = matmulInfoPtr_->kSize;

    basicTiling_.baseM = std::min(matmulInfoPtr_->mSize, static_cast<uint64_t>(BASIC_BLOCK_SIZE_128));
    basicTiling_.baseM = !matmulInfoPtr_->transA ?
                             ops::CeilAlign(static_cast<uint64_t>(basicTiling_.baseM), CUBE_BLOCK) :
                             ops::CeilAlign(static_cast<uint64_t>(basicTiling_.baseM),
                                            GetShapeWithDataType(L1_ALIGN_SIZE, matmulInfoPtr_->aDtype));
    basicTiling_.baseN = std::min(matmulInfoPtr_->nSize, static_cast<uint64_t>(BASIC_BLOCK_SIZE_128));
    basicTiling_.baseN = matmulInfoPtr_->transB ?
                             ops::CeilAlign(static_cast<uint64_t>(basicTiling_.baseN), CUBE_BLOCK) :
                             ops::CeilAlign(static_cast<uint64_t>(basicTiling_.baseN),
                                            GetShapeWithDataType(L1_ALIGN_SIZE, matmulInfoPtr_->bDtype));

    uint64_t minBaseK = std::min(
        std::min(GetShapeWithDataType(static_cast<uint64_t>(BASIC_BLOCK_SIZE_128), matmulInfoPtr_->aDtype),
                 GetShapeWithDataType(static_cast<uint64_t>(BASIC_BLOCK_SIZE_128), matmulInfoPtr_->bDtype)),
        matmulInfoPtr_->kSize);
    uint64_t maxAlignSize = std::max(
        static_cast<uint64_t>(GetShapeWithDataType(CUBE_REDUCE_BLOCK, matmulInfoPtr_->aDtype)),
        static_cast<uint64_t>(GetShapeWithDataType(CUBE_REDUCE_BLOCK, matmulInfoPtr_->bDtype)));
    basicTiling_.baseK = ops::CeilAlign(minBaseK, maxAlignSize);

    basicTiling_.stepM = 1;
    basicTiling_.stepN = 1;

    basicTiling_.iterateOrder = 0;
    basicTiling_.dbL0c = ((basicTiling_.baseM * basicTiling_.baseN * DATA_SIZE_L0C * DB_SIZE <=
                           compileInfoPtr_->l0cSize) &&
                          CheckAntiQuantScale(basicTiling_.baseN, DB_SIZE)) ?
                             DB_SIZE :
                             1;
    CalL1TilingDepth(leftL1Size_);
}

ge::graphStatus WeightQuantBatchMatmulV2IterbatchTiling::InstantiateTilingData()
{
    if (tilingData_ == nullptr) {
        try {
            // make_unique不会返回空指针，只会返回异常，无需在后面加空指针校验
            tilingData_ = std::make_unique<wqbmmv2_tiling::WeightQuantBatchMatmulV2ASWTilingDataParams>();
        } catch (std::bad_alloc&) {
            OP_LOGE(opName_, "tiling data memory allocation failed");
            return ge::GRAPH_FAILED;
        }
    }
    OP_TILING_CHECK(context_->GetRawTilingData()->GetCapacity() < tilingDataSize_,
                    OP_LOGE(opName_, "tiling data capacity %zu < actual tiling data size %zu",
                            context_->GetRawTilingData()->GetCapacity(), tilingDataSize_),
                    return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

uint64_t WeightQuantBatchMatmulV2IterbatchTiling::GetShapeWithDataType(uint64_t shapeSize, ge::DataType dtype) const
{
    bool is4BitInput = (dtype == ge::DT_FLOAT4_E2M1 || dtype == ge::DT_INT4);
    if (is4BitInput) {
        return shapeSize + shapeSize;
    } else {
        return shapeSize / static_cast<uint64_t>(ge::GetSizeByDataType(dtype));
    }
}

uint64_t WeightQuantBatchMatmulV2IterbatchTiling::GetSizeWithDataType(uint64_t shapeSize, ge::DataType dtype) const
{
    // shapeSize应该是偶数
    bool is4BitInput = (dtype == ge::DT_FLOAT4_E2M1 || dtype == ge::DT_INT4);
    if (is4BitInput) {
        // 2: 判断是否是偶数
        OP_TILING_CHECK(
            shapeSize % 2 != 0,
            OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(opName_, "elements", std::to_string(shapeSize).c_str(),
                                                      "When the dtype of the input is FLOAT4 or INT4, the shape size "
                                                      "of the input must be a positive even number"),
            return 0);
        // 1/2: 这几种数据类型的dsize=1/2
        return shapeSize / 2;
    } else {
        return shapeSize * static_cast<uint64_t>(ge::GetSizeByDataType(dtype));
    }
}

void WeightQuantBatchMatmulV2IterbatchTiling::CalL1TilingDepth(uint64_t leftL1Size)
{
    // depthA1/B1恒>=2, 证明如下：
    // 已知baseM/N/K <= 128, sizeof(x1Dtype) <= 2, sizeof(x2Dtype) <=1
    // 则baseM * baseK * sizeof(x1Dtype) <= 32K, baseN * baseK * sizeof(x2Dtype) <= 16K
    // 又因为 L1 bias和scale所需最大空间分别是baseN * sizeof(biasDtype) = 0.5K, baseN * sizeof(scaleDtype) = 1K
    // 所以depth >= (L1Size - bias最大空间 - scale最大空间） / NUM_HALF / max(左基本块最大空间, 右基本块最大空间)
    //           >=  (L1Size - 1.5K - 1K) / 2 / max(32K, 16K)
    // 进一步计算，只要L1Size >= 129.5K, 则 depthA1/B1恒>=2，硬件规格显然满足
    basicTiling_.depthA1 = leftL1Size / NUM_HALF /
                           GetSizeWithDataType(static_cast<uint64_t>(basicTiling_.baseM * basicTiling_.baseK),
                                               matmulInfoPtr_->aDtype);
    basicTiling_.depthB1 = leftL1Size / NUM_HALF /
                           GetSizeWithDataType(static_cast<uint64_t>(basicTiling_.baseN * basicTiling_.baseK),
                                               matmulInfoPtr_->bDtype);
    CalStepKs();
}

void WeightQuantBatchMatmulV2IterbatchTiling::CalStepKs()
{
    basicTiling_.stepKa = basicTiling_.depthA1 / DB_SIZE;
    basicTiling_.stepKb = basicTiling_.depthB1 / DB_SIZE;
    if (basicTiling_.stepKa * basicTiling_.baseK > matmulInfoPtr_->kSize) {
        basicTiling_.stepKa = ops::CeilDiv(matmulInfoPtr_->kSize, static_cast<uint64_t>(basicTiling_.baseK));
    }

    if (basicTiling_.stepKb * basicTiling_.baseK > matmulInfoPtr_->kSize) {
        basicTiling_.stepKb = ops::CeilDiv(matmulInfoPtr_->kSize, static_cast<uint64_t>(basicTiling_.baseK));
    }

    if (basicTiling_.stepKa > basicTiling_.stepKb) {
        basicTiling_.stepKa = basicTiling_.stepKa / basicTiling_.stepKb * basicTiling_.stepKb;
    }
    if (basicTiling_.stepKb > basicTiling_.stepKa) {
        basicTiling_.stepKb = basicTiling_.stepKb / basicTiling_.stepKa * basicTiling_.stepKa;
    }

    basicTiling_.depthA1 = basicTiling_.stepKa * DB_SIZE;
    basicTiling_.depthB1 = basicTiling_.stepKb * DB_SIZE;
}

bool WeightQuantBatchMatmulV2IterbatchTiling::CheckAntiQuantScale(uint64_t baseN, uint64_t dbL0c) const
{
    uint64_t maxScaleBaseN = dbL0c == 1 ? BASIC_BLOCK_SIZE_512 : BASIC_BLOCK_SIZE_256;
    bool isScaleInvalid = baseN > maxScaleBaseN;
    return !isScaleInvalid;
}

wqbmmv2_tiling::L2CacheMode WeightQuantBatchMatmulV2IterbatchTiling::SetDisableL2cache(uint32_t mL1, uint32_t kaL1,
                                                                                       uint32_t kbL1,
                                                                                       uint32_t nL1) const
{
    if (!enableUncache_) {
        OP_LOGD(opName_, "enable_uncache is not set to 1, L2 uncache disabled.");
        return wqbmmv2_tiling::L2CacheMode::L2_CACHE_DEFAULT;
    }
    uint64_t totalSize = matmulInfoPtr_->mSize * matmulInfoPtr_->nSize * ge::GetSizeByDataType(matmulInfoPtr_->cDtype) +
                         matmulInfoPtr_->mSize * matmulInfoPtr_->kSize * ge::GetSizeByDataType(matmulInfoPtr_->aDtype) +
                         matmulInfoPtr_->kSize * matmulInfoPtr_->nSize * ge::GetSizeByDataType(matmulInfoPtr_->bDtype);
    wqbmmv2_tiling::L2CacheMode cacheMode = wqbmmv2_tiling::L2CacheMode::L2_CACHE_DEFAULT;
    // 右矩阵关闭L2条件：baseM全载 + 单滑窗block + 内轴128B对齐 + L1切分块对齐
    uint64_t innerB = matmulInfoPtr_->transB ? matmulInfoPtr_->kSize : matmulInfoPtr_->nSize;
    bool flagB = matmulInfoPtr_->transB ?
                     (GetSizeWithDataType(static_cast<uint64_t>(kbL1), matmulInfoPtr_->bDtype) % L2_ALIGN_SIZE == 0UL) :
                     (GetSizeWithDataType(static_cast<uint64_t>(nL1), matmulInfoPtr_->bDtype) % L2_ALIGN_SIZE == 0UL);
    bool rightNotL2Cache = basicTiling_.baseM >= matmulInfoPtr_->mSize && adaptiveWin_.mBlockCnt <= 1UL &&
                           GetSizeWithDataType(innerB, matmulInfoPtr_->bDtype) % L2_ALIGN_SIZE == 0UL && flagB;
    if (totalSize < compileInfoPtr_->l2Size) {
        if (rightNotL2Cache) {
            cacheMode = wqbmmv2_tiling::L2CacheMode::B_L2_CACHE_DISABLE;
        }
        OP_LOGD(opName_, "L2 cache params: totalSize:%lu, flagB:%d, rightNotL2Cache:%d, cacheMode:%d.", totalSize,
                static_cast<int32_t>(flagB), static_cast<int32_t>(rightNotL2Cache), static_cast<int32_t>(cacheMode));
        return cacheMode;
    }
    // totalSize >= l2Size: 左右矩阵均考虑关闭L2
    // 左矩阵关闭L2条件：baseN全载 + 单滑窗block + 内轴128B对齐 + L1切分块对齐
    uint64_t innerA = matmulInfoPtr_->transA ? matmulInfoPtr_->mSize : matmulInfoPtr_->kSize;
    bool flagA = matmulInfoPtr_->transA ?
                     (GetSizeWithDataType(static_cast<uint64_t>(mL1), matmulInfoPtr_->aDtype) % L2_ALIGN_SIZE == 0UL) :
                     (GetSizeWithDataType(static_cast<uint64_t>(kaL1), matmulInfoPtr_->aDtype) % L2_ALIGN_SIZE == 0UL);
    bool leftNotL2Cache = basicTiling_.baseN >= matmulInfoPtr_->nSize && adaptiveWin_.nBlockCnt <= 1UL &&
                          GetSizeWithDataType(innerA, matmulInfoPtr_->aDtype) % L2_ALIGN_SIZE == 0UL && flagA;
    if (leftNotL2Cache && rightNotL2Cache) {
        cacheMode = wqbmmv2_tiling::L2CacheMode::ALL_L2_CACHE_DISABLE;
    } else if (leftNotL2Cache) {
        cacheMode = wqbmmv2_tiling::L2CacheMode::A_L2_CACHE_DISABLE;
    } else if (rightNotL2Cache) {
        cacheMode = wqbmmv2_tiling::L2CacheMode::B_L2_CACHE_DISABLE;
    }
    OP_LOGD(opName_,
            "L2 cache params: totalSize:%lu, flagA:%d, flagB:%d, leftNotL2Cache:%d, rightNotL2Cache:%d, cacheMode:%d.",
            totalSize, static_cast<int32_t>(flagA), static_cast<int32_t>(flagB), static_cast<int32_t>(leftNotL2Cache),
            static_cast<int32_t>(rightNotL2Cache), static_cast<int32_t>(cacheMode));
    return cacheMode;
}

void WeightQuantBatchMatmulV2IterbatchTiling::SetBatchParams()
{
    tilingData_->params.batchA1 = matmulInfoPtr_->batchX0;
    tilingData_->params.batchA2 = matmulInfoPtr_->batchX1;
    tilingData_->params.batchA3 = matmulInfoPtr_->batchX2;
    tilingData_->params.batchA4 = matmulInfoPtr_->batchX3;
    tilingData_->params.batchA = matmulInfoPtr_->batchX;
    tilingData_->params.batchB1 = matmulInfoPtr_->batchWeight0;
    tilingData_->params.batchB2 = matmulInfoPtr_->batchWeight1;
    tilingData_->params.batchB3 = matmulInfoPtr_->batchWeight2;
    tilingData_->params.batchB4 = matmulInfoPtr_->batchWeight3;
    tilingData_->params.batchB = matmulInfoPtr_->batchWeight;
    tilingData_->params.batchC1 = matmulInfoPtr_->batchY0;
    tilingData_->params.batchC2 = matmulInfoPtr_->batchY1;
    tilingData_->params.batchC3 = matmulInfoPtr_->batchY2;
    tilingData_->params.batchC4 = matmulInfoPtr_->batchY3;
    tilingData_->params.batchC = matmulInfoPtr_->batchY;
    tilingData_->params.biasWithBatch = static_cast<uint64_t>(matmulInfoPtr_->biasWithBatch);
}

ge::graphStatus WeightQuantBatchMatmulV2IterbatchTiling::DoLibApiTiling()
{
    tilingData_->matmulTiling.M = matmulInfoPtr_->mSize;
    tilingData_->matmulTiling.N = matmulInfoPtr_->nSize;
    tilingData_->matmulTiling.Ka = matmulInfoPtr_->kSize;
    tilingData_->matmulTiling.Kb = matmulInfoPtr_->kSize;
    tilingData_->matmulTiling.usedCoreNum = basicTiling_.usedCoreNum;
    tilingData_->matmulTiling.singleCoreM = basicTiling_.singleCoreM;
    tilingData_->matmulTiling.singleCoreN = basicTiling_.singleCoreN;
    tilingData_->matmulTiling.singleCoreK = basicTiling_.singleCoreK;
    tilingData_->matmulTiling.baseM = basicTiling_.baseM;
    tilingData_->matmulTiling.baseN = basicTiling_.baseN;
    tilingData_->matmulTiling.baseK = basicTiling_.baseK;
    tilingData_->matmulTiling.depthA1 = basicTiling_.depthA1;
    tilingData_->matmulTiling.depthB1 = basicTiling_.depthB1;
    tilingData_->matmulTiling.stepM = basicTiling_.stepM;
    tilingData_->matmulTiling.stepN = basicTiling_.stepN;
    tilingData_->matmulTiling.stepKa = basicTiling_.stepKa;
    tilingData_->matmulTiling.stepKb = basicTiling_.stepKb;
    tilingData_->matmulTiling.isBias = matmulInfoPtr_->hasBias;
    tilingData_->matmulTiling.iterateOrder = basicTiling_.iterateOrder;
    tilingData_->matmulTiling.dbL0A = 2; // db switch, 1: off, 2: on
    tilingData_->matmulTiling.dbL0B = 2; // db switch, 1: off, 2: on
    tilingData_->matmulTiling.dbL0C = basicTiling_.dbL0c;
    if (basicTiling_.iterBatch > 0U) {
        // additional tiling for bmm
        tilingData_->matmulTiling.BatchNum = basicTiling_.iterBatch;
        tilingData_->matmulTiling.ALayoutInfoB = basicTiling_.iterBatch;
        tilingData_->matmulTiling.ALayoutInfoS = basicTiling_.singleCoreM;
        tilingData_->matmulTiling.ALayoutInfoN = 1;
        tilingData_->matmulTiling.ALayoutInfoG = 1;
        tilingData_->matmulTiling.ALayoutInfoD = basicTiling_.singleCoreK;
        tilingData_->matmulTiling.BLayoutInfoB = basicTiling_.iterBatch;
        tilingData_->matmulTiling.BLayoutInfoS = basicTiling_.singleCoreN;
        tilingData_->matmulTiling.BLayoutInfoN = 1;
        tilingData_->matmulTiling.BLayoutInfoG = 1;
        tilingData_->matmulTiling.BLayoutInfoD = basicTiling_.singleCoreK;
        tilingData_->matmulTiling.CLayoutInfoB = basicTiling_.iterBatch;
        tilingData_->matmulTiling.CLayoutInfoS1 = basicTiling_.singleCoreM;
        tilingData_->matmulTiling.CLayoutInfoN = 1;
        tilingData_->matmulTiling.CLayoutInfoG = 1;
        tilingData_->matmulTiling.CLayoutInfoS2 = basicTiling_.singleCoreN;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus WeightQuantBatchMatmulV2IterbatchTiling::GetWorkspaceSize()
{
    size_t* workspaces = context_->GetWorkspaceSizes(1);
    OP_TILING_CHECK(workspaces == nullptr, OP_LOGE(opName_, "failed to get workspace size"), return ge::GRAPH_FAILED);
    workspaces[0] = WORKSPACE_SIZE; // asc要求workspace最低需要16 * 1024 * 1024 Byte
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus WeightQuantBatchMatmulV2IterbatchTiling::PostTiling()
{
    OP_LOGD(opName_, "final tiling data size: %zu", tilingDataSize_);
    const auto& mt = tilingData_->matmulTiling;
    OP_LOGI(opName_,
            "ASWTilingData: hasBias=%u mTailTile=%u nTailTile=%u l2CacheDisable=%u shiftValue=%u "
            "reserved1=%u",
            tilingData_->hasBias, tilingData_->mTailTile, tilingData_->nTailTile,
            static_cast<uint32_t>(tilingData_->l2CacheDisable), tilingData_->shiftValue, tilingData_->reserved1);
    OP_LOGI(opName_,
            "matmulTiling: usedCoreNum=%d M=%d N=%d Ka=%d Kb=%d singleCoreM=%d singleCoreN=%d "
            "singleCoreK=%d baseM=%d baseN=%d baseK=%d depthA1=%d depthB1=%d stepM=%d stepN=%d isBias=%d",
            mt.usedCoreNum, mt.M, mt.N, mt.Ka, mt.Kb, mt.singleCoreM, mt.singleCoreN, mt.singleCoreK, mt.baseM,
            mt.baseN, mt.baseK, mt.depthA1, mt.depthB1, mt.stepM, mt.stepN, mt.isBias);
    OP_LOGI(opName_,
            "matmulTiling: transLength=%d iterateOrder=%d shareMode=%d shareL1Size=%d shareL0CSize=%d "
            "shareUbSize=%d batchM=%d batchN=%d singleBatchM=%d singleBatchN=%d stepKa=%d stepKb=%d "
            "depthAL1CacheUB=%d depthBL1CacheUB=%d dbL0A=%d dbL0B=%d dbL0C=%d",
            mt.transLength, mt.iterateOrder, mt.shareMode, mt.shareL1Size, mt.shareL0CSize, mt.shareUbSize, mt.batchM,
            mt.batchN, mt.singleBatchM, mt.singleBatchN, mt.stepKa, mt.stepKb, mt.depthAL1CacheUB, mt.depthBL1CacheUB,
            mt.dbL0A, mt.dbL0B, mt.dbL0C);
    OP_LOGI(opName_,
            "matmulTiling: ALayoutInfoB=%d ALayoutInfoS=%d ALayoutInfoN=%d ALayoutInfoG=%d "
            "ALayoutInfoD=%d BLayoutInfoB=%d BLayoutInfoS=%d BLayoutInfoN=%d BLayoutInfoG=%d "
            "BLayoutInfoD=%d CLayoutInfoB=%d CLayoutInfoS1=%d CLayoutInfoN=%d CLayoutInfoG=%d "
            "CLayoutInfoS2=%d BatchNum=%d mxTypePara=%d",
            mt.ALayoutInfoB, mt.ALayoutInfoS, mt.ALayoutInfoN, mt.ALayoutInfoG, mt.ALayoutInfoD, mt.BLayoutInfoB,
            mt.BLayoutInfoS, mt.BLayoutInfoN, mt.BLayoutInfoG, mt.BLayoutInfoD, mt.CLayoutInfoB, mt.CLayoutInfoS1,
            mt.CLayoutInfoN, mt.CLayoutInfoG, mt.CLayoutInfoS2, mt.BatchNum, mt.mxTypePara);
    OP_LOGI(opName_,
            "params: batchA=%lu batchB=%lu batchC=%lu batchA1=%lu batchA2=%lu batchA3=%lu batchA4=%lu "
            "batchB1=%lu batchB2=%lu batchB3=%lu batchB4=%lu batchC1=%lu batchC2=%lu batchC3=%lu "
            "batchC4=%lu biasWithBatch=%lu",
            tilingData_->params.batchA, tilingData_->params.batchB, tilingData_->params.batchC,
            tilingData_->params.batchA1, tilingData_->params.batchA2, tilingData_->params.batchA3,
            tilingData_->params.batchA4, tilingData_->params.batchB1, tilingData_->params.batchB2,
            tilingData_->params.batchB3, tilingData_->params.batchB4, tilingData_->params.batchC1,
            tilingData_->params.batchC2, tilingData_->params.batchC3, tilingData_->params.batchC4,
            tilingData_->params.biasWithBatch);
    OP_TILING_CHECK(tilingDataSize_ % sizeof(uint64_t) != 0,
                    OP_LOGE(opName_, "tiling data size[%zu] is not aligned to 8", tilingDataSize_),
                    return ge::GRAPH_FAILED);
    errno_t ret = memcpy_s(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity(),
                           reinterpret_cast<void*>(tilingData_.get()), tilingDataSize_);
    if (ret != EOK) {
        OP_LOGE(context_->GetNodeName(), "memcpy_s failed, ret=%d", ret);
        return ge::GRAPH_FAILED;
    }
    context_->SetBlockDim(basicTiling_.usedCoreNum);
    context_->GetRawTilingData()->SetDataSize(tilingDataSize_);
    return ge::GRAPH_SUCCESS;
}

uint32_t WeightQuantBatchMatmulV2IterbatchTiling::CalcIterBatch()
{
    uint64_t biasDtypeSize = ge::GetSizeByDataType(matmulInfoPtr_->biasDtype);
    uint64_t scaleDtypeSize = ge::GetSizeByDataType(matmulInfoPtr_->antiQuantScaleDtype);
    uint64_t totalL1Size = compileInfoPtr_->l1Size;
    uint64_t singleCoreBiasSize = matmulInfoPtr_->hasBias ? basicTiling_.baseN * biasDtypeSize : 0;
    uint64_t singleCoreScaleSize = matmulInfoPtr_->antiQuantType == QuantType::PER_CHANNEL ?
                                       basicTiling_.baseN * scaleDtypeSize :
                                       0;
    leftL1Size_ = totalL1Size - singleCoreBiasSize - singleCoreScaleSize;
    // get align m,k,n value
    uint64_t baseMAlignNum = matmulInfoPtr_->transA ? GetShapeWithDataType(L1_ALIGN_SIZE, matmulInfoPtr_->aDtype) :
                                                      CUBE_BLOCK;
    uint64_t baseNAlignNum = matmulInfoPtr_->transB ? CUBE_BLOCK :
                                                      GetShapeWithDataType(L1_ALIGN_SIZE, matmulInfoPtr_->bDtype);
    uint64_t baseKAlignNum = (matmulInfoPtr_->transA && !matmulInfoPtr_->transB) ?
                                 CUBE_BLOCK :
                                 GetShapeWithDataType(L1_ALIGN_SIZE, matmulInfoPtr_->aDtype);
    uint64_t alignMValue = ops::CeilAlign(static_cast<uint64_t>(matmulInfoPtr_->mSize), baseMAlignNum);
    uint64_t alignNValue = ops::CeilAlign(static_cast<uint64_t>(matmulInfoPtr_->nSize), baseNAlignNum);
    uint64_t alignKValue = ops::CeilAlign(static_cast<uint64_t>(matmulInfoPtr_->kSize), baseKAlignNum);

    uint32_t iterBatch = ops::FloorDiv(leftL1Size_,
                                       GetSizeWithDataType(alignMValue * alignKValue, matmulInfoPtr_->aDtype) +
                                           GetSizeWithDataType(alignKValue * alignNValue, matmulInfoPtr_->bDtype));
    return iterBatch;
}

void WeightQuantBatchMatmulV2IterbatchTiling::GetBroadCastInfo(uint64_t& broadcastNum, uint64_t& innerBatchNum,
                                                               bool& isBroadcastA, bool& isBroadcastB)
{
    if (matmulInfoPtr_->batchX3 != matmulInfoPtr_->batchWeight3) {
        broadcastNum += 1UL;
        isBroadcastA = (matmulInfoPtr_->batchX3 < matmulInfoPtr_->batchWeight3 || isBroadcastA);
        isBroadcastB = (matmulInfoPtr_->batchX3 > matmulInfoPtr_->batchWeight3 || isBroadcastB);
    }
    if (matmulInfoPtr_->batchX2 != matmulInfoPtr_->batchWeight2) {
        broadcastNum += 1UL;
        innerBatchNum *= matmulInfoPtr_->batchY3;
        isBroadcastA = (matmulInfoPtr_->batchX2 < matmulInfoPtr_->batchWeight2 || isBroadcastA);
        isBroadcastB = (matmulInfoPtr_->batchX2 > matmulInfoPtr_->batchWeight2 || isBroadcastB);
    }
    if (matmulInfoPtr_->batchX1 != matmulInfoPtr_->batchWeight1) {
        broadcastNum += 1UL;
        innerBatchNum *= matmulInfoPtr_->batchY2;
        isBroadcastA = (matmulInfoPtr_->batchX1 < matmulInfoPtr_->batchWeight1 || isBroadcastA);
        isBroadcastB = (matmulInfoPtr_->batchX1 > matmulInfoPtr_->batchWeight1 || isBroadcastB);
    }
    if (matmulInfoPtr_->batchX0 != matmulInfoPtr_->batchWeight0) {
        broadcastNum += 1UL;
        innerBatchNum *= matmulInfoPtr_->batchY1;
        isBroadcastA = (matmulInfoPtr_->batchX0 < matmulInfoPtr_->batchWeight0 || isBroadcastA);
        isBroadcastB = (matmulInfoPtr_->batchX0 > matmulInfoPtr_->batchWeight0 || isBroadcastB);
    }
}

uint32_t WeightQuantBatchMatmulV2IterbatchTiling::GetGcd(uint32_t numA, uint32_t numB) const
{
    if (numA < numB) {
        std::swap(numA, numB);
    }
    if (numB == 0) {
        return 0;
    }
    if (numA % numB == 0) {
        return numB;
    } else {
        return (GetGcd(numB, numA % numB));
    }
}

bool WeightQuantBatchMatmulV2IterbatchTiling::IsCapable()
{
    OP_TILING_CHECK(!matmulInfoPtr_->transA && matmulInfoPtr_->batchWeight == 1UL,
                    OP_LOGI(opName_, "When transA = False and batchB = 1, batchA can be co-axial with M"),
                    return false);

    OP_TILING_CHECK(matmulInfoPtr_->batchX == 1UL && matmulInfoPtr_->batchWeight == 1UL,
                    OP_LOGI(opName_,
                            "the iter batch template doesn't support tensor X and Weight batch size is 1."
                            "batchX: %lu, batchWeight: %lu",
                            matmulInfoPtr_->batchX, matmulInfoPtr_->batchWeight),
                    return false);

    uint64_t broadcastNum = 0UL;
    uint64_t innerBatchNum = 1UL;
    bool isBroadcastA = false;
    bool isBroadcastB = false;
    GetBroadCastInfo(broadcastNum, innerBatchNum, isBroadcastA, isBroadcastB);

    OP_TILING_CHECK(
        isBroadcastA && isBroadcastB,
        OP_LOGI(opName_, "The multi-batch optimization currently only supports one matrix being broadcasted"),
        return false);

    OP_TILING_CHECK(broadcastNum != 0UL && broadcastNum != 1UL,
                    OP_LOGI(opName_,
                            "the multi-batch optimization currently only supports one batch axis being broadcasted."
                            "The number of axis need to broadcast is %lu",
                            broadcastNum),
                    return false);
    uint32_t iterBatch = CalcIterBatch();
    OP_TILING_CHECK(iterBatch <= 1UL, OP_LOGI(opName_, "the iter batch should be greater than 1 but %u", iterBatch),
                    return false);

    uint64_t perCoreBatch = ops::CeilDiv(matmulInfoPtr_->batchY, static_cast<uint64_t>(compileInfoPtr_->aicNum));
    iterBatch = std::max(std::min(static_cast<uint64_t>(iterBatch), perCoreBatch), 1UL);
    if (broadcastNum == 1UL) {
        // broadcast场景下，为了保证不出现计算的batch包含broadcast维度的多个batch，batchNum需要满足如下条件：
        // 1. 不能大于broadcast的内轴
        // 2. 需要能整除broadcast的内轴
        iterBatch = GetGcd(static_cast<uint32_t>(innerBatchNum), iterBatch);
    }

    basicTiling_.iterBatch = iterBatch;
    OP_LOGD(opName_, "entering iter batch template. iterBatch = %u", basicTiling_.iterBatch);
    return true;
}

uint64_t WeightQuantBatchMatmulV2IterbatchTiling::GetTilingKey() const
{
    constexpr uint64_t socVersionType = WQBMMV2_SOC_SUPPORT_MMAD_S8S4;
    constexpr uint64_t subSocVersionType = WQBMMV2_DEFAULT;
    constexpr uint64_t antiquantScenario = WQBMMV2_DEFAULT;
    constexpr uint64_t algorithm = WQBMMV2_ALGO_FIXPIPE_ANTIQUANT;
    // 开启NBatchOut需满足如下条件：
    // 1. baseM >= singleCoreM && baseN >= singleCoreN
    // 2. N/16向上取整应为偶数
    bool enableBatchOut = basicTiling_.baseM >= basicTiling_.singleCoreM &&
                          basicTiling_.baseN >= basicTiling_.singleCoreN &&
                          static_cast<uint64_t>(ops::CeilDiv(matmulInfoPtr_->nSize, CUBE_BLOCK)) % 2 == 0;
    uint64_t subAlgorithm = enableBatchOut ?
                                static_cast<uint64_t>(OptimizationAlgorithmSubCategory::ITERATE_BATCH) :
                                static_cast<uint64_t>(OptimizationAlgorithmSubCategory::ITERATE_BATCH_NO_BATCH_OUT);
    constexpr uint64_t templateCustom = static_cast<uint64_t>(Mte2Configuration::MTE2_INNER_SIZE_512_BUF_NUM_2);
    constexpr uint64_t apiConstexpr = 0UL;
    bool transA = matmulInfoPtr_->transA;
    bool transB = matmulInfoPtr_->transB;
    uint64_t antiquantType = static_cast<uint64_t>(matmulInfoPtr_->antiQuantType);
    uint64_t quantType = static_cast<uint64_t>(matmulInfoPtr_->quantType);
    bool hasAntiquantOffset = matmulInfoPtr_->hasAntiQuantOffset;
    bool hasBias = matmulInfoPtr_->hasBias;
    bool isBiasFp32 = matmulInfoPtr_->biasDtype == ge::DT_FLOAT && matmulInfoPtr_->hasBias;
    constexpr bool isWeightNz = false;
    uint64_t tilingKey = GET_TPL_TILING_KEY(socVersionType, subSocVersionType, antiquantScenario, algorithm,
                                            subAlgorithm, templateCustom, apiConstexpr, transA, transB, antiquantType,
                                            quantType, hasAntiquantOffset, hasBias, isBiasFp32, isWeightNz);
    return tilingKey;
}
REGISTER_TILING_TEMPLATE("WeightQuantBatchMatmulV2", WeightQuantBatchMatmulV2IterbatchTiling, ITERBATCH_PRIORITY);
} // namespace weight_quant_batch_matmul_v2
} // namespace optiling
