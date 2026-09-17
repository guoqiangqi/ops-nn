/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file weight_quant_batch_matmul_v2_row_split_tiling.cpp
 * \brief
 */

#include "weight_quant_batch_matmul_v2_row_split_tiling.h"

#include <sstream>

#include "../weight_quant_batch_matmul_v2_tiling_key.h"
#include "matmul/weight_quant_batch_matmul_v2/op_kernel/arch35/weight_quant_batch_matmul_v2_arch35_tiling_data.h"
#include "matmul/common/op_host/math_util_nn.h"
#include "../../../op_kernel/arch35/weight_quant_batch_matmul_v2_arch35_tiling_key.h"

using namespace platform_ascendc;

namespace optiling {
namespace weight_quant_batch_matmul_v2 {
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
constexpr uint64_t ROW_SPLIT_MAX_BASE_N = 256; // N 轴整载上限，保证 L1/L0C 放得下
constexpr uint64_t ROW_SPLIT_MAX_ROUND = 4;    // M 轴块数上限（相对核数的轮数），超出则回退 ASW
constexpr int32_t ROW_SPLIT_PRIORITY = 12;

bool WeightQuantBatchMatmulV2TilingRowSplit::IsCapable()
{
    // 空 shape 不承接本模板
    if (matmulInfoPtr_->mSize == 0 || matmulInfoPtr_->nSize == 0 || matmulInfoPtr_->kSize == 0) {
        return false;
    }
    // 仅承接 batch 轴全为 1 的场景，其余回退 ASW
    if (matmulInfoPtr_->batchX != 1UL || matmulInfoPtr_->batchWeight != 1UL || matmulInfoPtr_->batchY != 1UL) {
        return false;
    }
    CalcBasicBlock();
    // N 轴整载约束：baseN 不能超过上限
    if (rowSplit_.baseN > ROW_SPLIT_MAX_BASE_N) {
        return false;
    }
    // 小 shape 约束：M 轴基本块数量有限，多轮滑窗无收益
    uint64_t mBlockCnt = ops::CeilDiv(matmulInfoPtr_->mSize, rowSplit_.baseM);
    if (mBlockCnt > static_cast<uint64_t>(compileInfoPtr_->aicNum) * ROW_SPLIT_MAX_ROUND) {
        return false;
    }
    return CheckBufferCapable();
}

void WeightQuantBatchMatmulV2TilingRowSplit::CalcBasicBlock()
{
    // baseM/baseK 对齐原则与 ASW 一致：L1 上 NZ 排布须满足内轴 32B 对齐、外轴 16 对齐
    rowSplit_.baseM = std::min(matmulInfoPtr_->mSize, static_cast<uint64_t>(BASIC_BLOCK_SIZE_128));
    rowSplit_.baseM = !matmulInfoPtr_->transA ?
                          ops::CeilAlign(rowSplit_.baseM, CUBE_BLOCK) :
                          ops::CeilAlign(rowSplit_.baseM,
                                         GetShapeWithDataType(L1_ALIGN_SIZE, matmulInfoPtr_->aDtype));
    // N 轴整载：baseN 直接取对齐后的 nSize
    rowSplit_.baseN = matmulInfoPtr_->transB ?
                          ops::CeilAlign(matmulInfoPtr_->nSize, CUBE_BLOCK) :
                          ops::CeilAlign(matmulInfoPtr_->nSize,
                                         GetShapeWithDataType(L1_ALIGN_SIZE, matmulInfoPtr_->bDtype));

    uint64_t minBaseK = std::min(
        std::min(GetShapeWithDataType(static_cast<uint64_t>(BASIC_BLOCK_SIZE_128), matmulInfoPtr_->aDtype),
                 GetShapeWithDataType(static_cast<uint64_t>(BASIC_BLOCK_SIZE_128), matmulInfoPtr_->bDtype)),
        matmulInfoPtr_->kSize);
    uint64_t maxAlignSize = std::max(
        static_cast<uint64_t>(GetShapeWithDataType(CUBE_REDUCE_BLOCK, matmulInfoPtr_->aDtype)),
        static_cast<uint64_t>(GetShapeWithDataType(CUBE_REDUCE_BLOCK, matmulInfoPtr_->bDtype)));
    rowSplit_.baseK = ops::CeilAlign(minBaseK, maxAlignSize);
}

uint64_t WeightQuantBatchMatmulV2TilingRowSplit::GetShapeWithDataType(uint64_t shapeSize, ge::DataType dtype) const
{
    bool is4BitInput = (dtype == ge::DT_FLOAT4_E2M1 || dtype == ge::DT_INT4);
    if (is4BitInput) {
        return shapeSize + shapeSize;
    } else {
        return shapeSize / static_cast<uint64_t>(ge::GetSizeByDataType(dtype));
    }
}

uint64_t WeightQuantBatchMatmulV2TilingRowSplit::GetSizeWithDataType(uint64_t shapeSize, ge::DataType dtype) const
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

bool WeightQuantBatchMatmulV2TilingRowSplit::CheckBufferCapable() const
{
    // L0C 容量：baseM * baseN 的 fp32 结果需可放入 L0C（不开 db 的兜底）
    if (rowSplit_.baseM * rowSplit_.baseN * DATA_SIZE_L0C > compileInfoPtr_->l0cSize) {
        return false;
    }
    // per-channel scale 的 fixpipe 搬运对 baseN 有上限要求
    if (!CheckAntiQuantScale(rowSplit_.baseN, DB_SIZE)) {
        return false;
    }
    // L1 容量：N 轴整载后 depthB1 需 >= 2 以保证 double buffer
    uint64_t biasDtypeSize = ge::GetSizeByDataType(matmulInfoPtr_->biasDtype);
    uint64_t scaleDtypeSize = ge::GetSizeByDataType(matmulInfoPtr_->antiQuantScaleDtype);
    uint64_t singleCoreBiasSize = matmulInfoPtr_->hasBias ? rowSplit_.baseN * biasDtypeSize : 0;
    uint64_t singleCoreScaleSize = matmulInfoPtr_->antiQuantType == QuantType::PER_CHANNEL ?
                                       rowSplit_.baseN * scaleDtypeSize :
                                       0;
    uint64_t leftL1Size = compileInfoPtr_->l1Size - singleCoreBiasSize - singleCoreScaleSize;
    uint64_t bBlockSize = GetSizeWithDataType(rowSplit_.baseN * rowSplit_.baseK, matmulInfoPtr_->bDtype);
    return bBlockSize > 0 && leftL1Size / NUM_HALF / bBlockSize >= DB_SIZE;
}

void WeightQuantBatchMatmulV2TilingRowSplit::CalRowSplitInfo()
{
    rowSplit_.mBlockCnt = ops::CeilDiv(matmulInfoPtr_->mSize, rowSplit_.baseM);
    rowSplit_.mTail = matmulInfoPtr_->mSize - (rowSplit_.mBlockCnt - 1) * rowSplit_.baseM;
    basicTiling_.usedCoreNum =
        static_cast<uint32_t>(std::min(rowSplit_.mBlockCnt, static_cast<uint64_t>(compileInfoPtr_->aicNum)));
    rowSplit_.round = ops::CeilDiv(rowSplit_.mBlockCnt, static_cast<uint64_t>(basicTiling_.usedCoreNum));
}

void WeightQuantBatchMatmulV2TilingRowSplit::CalL1Tiling()
{
    OP_LOGD(opName_, "coreNum: %u", basicTiling_.usedCoreNum);
    basicTiling_.baseM = rowSplit_.baseM;
    basicTiling_.baseN = rowSplit_.baseN;
    basicTiling_.baseK = rowSplit_.baseK;

    basicTiling_.stepM = 1;
    basicTiling_.stepN = 1;
    basicTiling_.singleCoreM = std::min(matmulInfoPtr_->mSize, static_cast<uint64_t>(basicTiling_.baseM));
    basicTiling_.singleCoreN = std::min(matmulInfoPtr_->nSize, static_cast<uint64_t>(basicTiling_.baseN));
    basicTiling_.singleCoreK = matmulInfoPtr_->kSize;

    uint64_t biasDtypeSize = ge::GetSizeByDataType(matmulInfoPtr_->biasDtype);
    uint64_t scaleDtypeSize = ge::GetSizeByDataType(matmulInfoPtr_->antiQuantScaleDtype);
    uint64_t totalL1Size = compileInfoPtr_->l1Size;

    basicTiling_.iterateOrder = 0;
    basicTiling_.dbL0c = ((basicTiling_.baseM * basicTiling_.baseN * DATA_SIZE_L0C * DB_SIZE <=
                           compileInfoPtr_->l0cSize) &&
                          CheckAntiQuantScale(basicTiling_.baseN, DB_SIZE)) ?
                             DB_SIZE :
                             1;
    uint64_t singleCoreBiasSize = matmulInfoPtr_->hasBias ? basicTiling_.baseN * biasDtypeSize : 0;
    uint64_t singleCoreScaleSize = matmulInfoPtr_->antiQuantType == QuantType::PER_CHANNEL ?
                                       basicTiling_.baseN * scaleDtypeSize :
                                       0;
    uint64_t leftL1Size = totalL1Size - singleCoreBiasSize - singleCoreScaleSize;
    CalL1TilingDepth(leftL1Size);
}

void WeightQuantBatchMatmulV2TilingRowSplit::CalL1TilingDepth(uint64_t leftL1Size)
{
    // depthA1 恒 >= 2：baseM/baseK <= 128，sizeof(x1Dtype) <= 2，推导同 ASW；
    // depthB1 >= 2 由 IsCapable 的 CheckBufferCapable 保证
    basicTiling_.depthA1 = leftL1Size / NUM_HALF /
                           GetSizeWithDataType(static_cast<uint64_t>(basicTiling_.baseM * basicTiling_.baseK),
                                               matmulInfoPtr_->aDtype);
    basicTiling_.depthB1 = leftL1Size / NUM_HALF /
                           GetSizeWithDataType(static_cast<uint64_t>(basicTiling_.baseN * basicTiling_.baseK),
                                               matmulInfoPtr_->bDtype);
    CalStepKs();
}

void WeightQuantBatchMatmulV2TilingRowSplit::CalStepKs()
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

bool WeightQuantBatchMatmulV2TilingRowSplit::CheckAntiQuantScale(uint64_t baseN, uint64_t dbL0c) const
{
    uint64_t maxScaleBaseN = dbL0c == 1 ? BASIC_BLOCK_SIZE_512 : BASIC_BLOCK_SIZE_256;
    bool isScaleInvalid = baseN > maxScaleBaseN;
    return !isScaleInvalid;
}

wqbmmv2_tiling::L2CacheMode WeightQuantBatchMatmulV2TilingRowSplit::SetDisableL2cache(uint32_t mL1, uint32_t kaL1,
                                                                                      uint32_t kbL1, uint32_t nL1) const
{
    if (!enableUncache_) {
        OP_LOGD(opName_, "enable_uncache is not set to 1, L2 uncache disabled.");
        return wqbmmv2_tiling::L2CacheMode::L2_CACHE_DEFAULT;
    }
    uint64_t totalSize = matmulInfoPtr_->mSize * matmulInfoPtr_->nSize * ge::GetSizeByDataType(matmulInfoPtr_->cDtype) +
                         matmulInfoPtr_->mSize * matmulInfoPtr_->kSize * ge::GetSizeByDataType(matmulInfoPtr_->aDtype) +
                         matmulInfoPtr_->kSize * matmulInfoPtr_->nSize * ge::GetSizeByDataType(matmulInfoPtr_->bDtype);
    wqbmmv2_tiling::L2CacheMode cacheMode = wqbmmv2_tiling::L2CacheMode::L2_CACHE_DEFAULT;
    // 右矩阵关闭L2条件：baseM全载 + 单block + 内轴128B对齐 + L1切分块对齐
    uint64_t innerB = matmulInfoPtr_->transB ? matmulInfoPtr_->kSize : matmulInfoPtr_->nSize;
    bool flagB = matmulInfoPtr_->transB ?
                     (GetSizeWithDataType(static_cast<uint64_t>(kbL1), matmulInfoPtr_->bDtype) % L2_ALIGN_SIZE == 0UL) :
                     (GetSizeWithDataType(static_cast<uint64_t>(nL1), matmulInfoPtr_->bDtype) % L2_ALIGN_SIZE == 0UL);
    bool rightNotL2Cache = basicTiling_.baseM >= matmulInfoPtr_->mSize && rowSplit_.mBlockCnt <= 1UL &&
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
    // 左矩阵关闭L2条件：baseN全载（本模板N轴整载恒成立）+ 内轴128B对齐 + L1切分块对齐
    uint64_t innerA = matmulInfoPtr_->transA ? matmulInfoPtr_->mSize : matmulInfoPtr_->kSize;
    bool flagA = matmulInfoPtr_->transA ?
                     (GetSizeWithDataType(static_cast<uint64_t>(mL1), matmulInfoPtr_->aDtype) % L2_ALIGN_SIZE == 0UL) :
                     (GetSizeWithDataType(static_cast<uint64_t>(kaL1), matmulInfoPtr_->aDtype) % L2_ALIGN_SIZE == 0UL);
    bool leftNotL2Cache = basicTiling_.baseN >= matmulInfoPtr_->nSize &&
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

ge::graphStatus WeightQuantBatchMatmulV2TilingRowSplit::DoOpTiling()
{
    OP_LOGD(opName_, "DoOpTiling of row split tiling strategy.");
    OP_TILING_CHECK(InstantiateTilingData() == ge::GRAPH_FAILED,
                    OP_LOGE(opName_, "unable to get pointer of tiling data"), return ge::GRAPH_FAILED);

    // CalcBasicBlock 已在 IsCapable 中执行
    CalRowSplitInfo();
    CalL1Tiling();
    SetTilingData();
    SetBatchParams();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus WeightQuantBatchMatmulV2TilingRowSplit::InstantiateTilingData()
{
    if (tilingData_ == nullptr) {
        try {
            // make_unique不会返回空指针，只会返回异常，无需在后面加空指针校验
            tilingData_ = std::make_unique<wqbmmv2_tiling::WeightQuantBatchMatmulV2RowSplitTilingDataParams>();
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

void WeightQuantBatchMatmulV2TilingRowSplit::SetTilingData()
{
    tilingData_->hasBias = matmulInfoPtr_->hasBias;
    tilingData_->mBlockCnt = rowSplit_.mBlockCnt;
    tilingData_->round = rowSplit_.round;
    tilingData_->mTail = rowSplit_.mTail;
    tilingData_->shiftValue = shiftValue_;
    tilingData_->l2CacheDisable = SetDisableL2cache(basicTiling_.baseM, basicTiling_.stepKa * basicTiling_.baseK,
                                                    basicTiling_.stepKb * basicTiling_.baseK, basicTiling_.baseN);
}

void WeightQuantBatchMatmulV2TilingRowSplit::SetBatchParams()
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

ge::graphStatus WeightQuantBatchMatmulV2TilingRowSplit::DoLibApiTiling()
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
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus WeightQuantBatchMatmulV2TilingRowSplit::GetWorkspaceSize()
{
    size_t* workspaces = context_->GetWorkspaceSizes(1);
    OP_TILING_CHECK(workspaces == nullptr, OP_LOGE(opName_, "failed to get workspace size"), return ge::GRAPH_FAILED);
    workspaces[0] = WORKSPACE_SIZE; // asc要求workspace最低需要16 * 1024 * 1024 Byte
    return ge::GRAPH_SUCCESS;
}

std::string WeightQuantBatchMatmulV2TilingRowSplit::TilingDataToJson(
    const wqbmmv2_tiling::WeightQuantBatchMatmulV2RowSplitTilingDataParams& tilingData) const
{
    const AscendC::tiling::TCubeTiling& mm = tilingData.matmulTiling;
    const wqbmmv2_tiling::WeightQuantBatchMatmulV2BatchParams& bp = tilingData.params;
    std::ostringstream oss;
    oss << "{\"hasBias\":" << tilingData.hasBias << ",\"shiftValue\":" << tilingData.shiftValue
        << ",\"mBlockCnt\":" << tilingData.mBlockCnt << ",\"round\":" << tilingData.round
        << ",\"mTail\":" << tilingData.mTail
        << ",\"l2CacheDisable\":" << static_cast<uint32_t>(tilingData.l2CacheDisable) << ",\"matmulTiling\":{"
        << "\"usedCoreNum\":" << mm.usedCoreNum << ",\"M\":" << mm.M << ",\"N\":" << mm.N << ",\"Ka\":" << mm.Ka
        << ",\"Kb\":" << mm.Kb << ",\"singleCoreM\":" << mm.singleCoreM << ",\"singleCoreN\":" << mm.singleCoreN
        << ",\"singleCoreK\":" << mm.singleCoreK << ",\"baseM\":" << mm.baseM << ",\"baseN\":" << mm.baseN
        << ",\"baseK\":" << mm.baseK << ",\"depthA1\":" << mm.depthA1 << ",\"depthB1\":" << mm.depthB1
        << ",\"stepM\":" << mm.stepM << ",\"stepN\":" << mm.stepN << ",\"isBias\":" << mm.isBias
        << ",\"transLength\":" << mm.transLength << ",\"iterateOrder\":" << mm.iterateOrder
        << ",\"shareMode\":" << mm.shareMode << ",\"shareL1Size\":" << mm.shareL1Size
        << ",\"shareL0CSize\":" << mm.shareL0CSize << ",\"shareUbSize\":" << mm.shareUbSize
        << ",\"batchM\":" << mm.batchM << ",\"batchN\":" << mm.batchN << ",\"singleBatchM\":" << mm.singleBatchM
        << ",\"singleBatchN\":" << mm.singleBatchN << ",\"stepKa\":" << mm.stepKa << ",\"stepKb\":" << mm.stepKb
        << ",\"depthAL1CacheUB\":" << mm.depthAL1CacheUB << ",\"depthBL1CacheUB\":" << mm.depthBL1CacheUB
        << ",\"dbL0A\":" << mm.dbL0A << ",\"dbL0B\":" << mm.dbL0B << ",\"dbL0C\":" << mm.dbL0C
        << ",\"ALayoutInfoB\":" << mm.ALayoutInfoB << ",\"ALayoutInfoS\":" << mm.ALayoutInfoS
        << ",\"ALayoutInfoN\":" << mm.ALayoutInfoN << ",\"ALayoutInfoG\":" << mm.ALayoutInfoG
        << ",\"ALayoutInfoD\":" << mm.ALayoutInfoD << ",\"BLayoutInfoB\":" << mm.BLayoutInfoB
        << ",\"BLayoutInfoS\":" << mm.BLayoutInfoS << ",\"BLayoutInfoN\":" << mm.BLayoutInfoN
        << ",\"BLayoutInfoG\":" << mm.BLayoutInfoG << ",\"BLayoutInfoD\":" << mm.BLayoutInfoD
        << ",\"CLayoutInfoB\":" << mm.CLayoutInfoB << ",\"CLayoutInfoS1\":" << mm.CLayoutInfoS1
        << ",\"CLayoutInfoN\":" << mm.CLayoutInfoN << ",\"CLayoutInfoG\":" << mm.CLayoutInfoG
        << ",\"CLayoutInfoS2\":" << mm.CLayoutInfoS2 << ",\"BatchNum\":" << mm.BatchNum
        << ",\"mxTypePara\":" << mm.mxTypePara << "},\"params\":{"
        << "\"batchA\":" << bp.batchA << ",\"batchB\":" << bp.batchB << ",\"batchC\":" << bp.batchC
        << ",\"batchA1\":" << bp.batchA1 << ",\"batchA2\":" << bp.batchA2 << ",\"batchA3\":" << bp.batchA3
        << ",\"batchA4\":" << bp.batchA4 << ",\"batchB1\":" << bp.batchB1 << ",\"batchB2\":" << bp.batchB2
        << ",\"batchB3\":" << bp.batchB3 << ",\"batchB4\":" << bp.batchB4 << ",\"batchC1\":" << bp.batchC1
        << ",\"batchC2\":" << bp.batchC2 << ",\"batchC3\":" << bp.batchC3 << ",\"batchC4\":" << bp.batchC4
        << ",\"biasWithBatch\":" << bp.biasWithBatch << "}}";
    return oss.str();
}

ge::graphStatus WeightQuantBatchMatmulV2TilingRowSplit::PostTiling()
{
    OP_LOGD(opName_, "final tiling data size: %zu", tilingDataSize_);
    OP_LOGD(opName_, "RowSplit tilingData: %s", TilingDataToJson(*tilingData_).c_str());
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

uint64_t WeightQuantBatchMatmulV2TilingRowSplit::GetTilingKey() const
{
    uint64_t socVersionType = WQBMMV2_SOC_SUPPORT_MMAD_S8S4;
    uint64_t subSocVersionType = WQBMMV2_DEFAULT;
    uint64_t antiquantScenario = WQBMMV2_DEFAULT;
    uint64_t algorithm = WQBMMV2_ALGO_FIXPIPE_ANTIQUANT;
    uint64_t subAlgorithm = static_cast<uint64_t>(algorithmSubCategory_);
    uint64_t templateCustom = static_cast<uint64_t>(mte2Config_);
    uint64_t apiConstexpr = 0UL;
    bool transA = matmulInfoPtr_->transA;
    bool transB = matmulInfoPtr_->transB;
    uint64_t antiquantType = static_cast<uint64_t>(matmulInfoPtr_->antiQuantType);
    uint64_t quantType = static_cast<uint64_t>(matmulInfoPtr_->quantType);
    bool hasAntiquantOffset = matmulInfoPtr_->hasAntiQuantOffset;
    bool hasBias = matmulInfoPtr_->hasBias;
    bool isBiasFp32 = matmulInfoPtr_->biasDtype == ge::DT_FLOAT && matmulInfoPtr_->hasBias;
    bool isWeightNz = false;
    uint64_t tilingKey = GET_TPL_TILING_KEY(socVersionType, subSocVersionType, antiquantScenario, algorithm,
                                            subAlgorithm, templateCustom, apiConstexpr, transA, transB, antiquantType,
                                            quantType, hasAntiquantOffset, hasBias, isBiasFp32, isWeightNz);
    return tilingKey;
}
REGISTER_TILING_TEMPLATE("WeightQuantBatchMatmulV2", WeightQuantBatchMatmulV2TilingRowSplit, ROW_SPLIT_PRIORITY);
} // namespace weight_quant_batch_matmul_v2
} // namespace optiling
