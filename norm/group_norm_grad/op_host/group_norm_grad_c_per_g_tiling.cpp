/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file group_norm_grad_c_per_g_tiling.cpp
 * \brief c_per_g 模板 tiling：NG全载、CperG分核（stage1~stage4四段切分）
 */
#include "group_norm_grad_tiling.h"
#include "op_host/tiling_templates_registry.h"

namespace optiling {
namespace {
constexpr uint16_t INPUT_IDX_DY = 0;
constexpr uint16_t DX_IS_REQUIRE_IDX = 2;
constexpr uint16_t DGAMMA_IS_REQUIRE_IDX = 3;
constexpr uint16_t DBETA_IS_REQUIRE_IDX = 4;
constexpr uint16_t DIM0 = 0;
constexpr uint16_t DIM1 = 1;
constexpr uint32_t FLOAT_DTYPE_BYTES = 4;
constexpr uint16_t BFLOAT16_DTYPE_BYTES = 2;
constexpr uint16_t FLOAT16_DTYPE_BYTES = 2;
// c_per_g模板路由边界：NG超过64则CperG分核无意义，走mix模板
constexpr int64_t C_PER_G_MAX_NG = 64;
// stage2 factor搜索上界（2的幂），参考LayerNormGradV3TransposeRegBaseTiling
constexpr int64_t STAGE2_FACTOR_MAX = 2048;
// stage2 [NG][factor]块行pitch对齐粒度（元素），同时满足fp32(8)与b16(16)的32B对齐
constexpr int64_t STAGE2_ROW_PITCH_ALIGN = 16;
// stage2 LastReduceSum折叠临时空间行宽上界（元素）
constexpr int64_t STAGE2_REDUCE_TMP_ALIGN = 32;
constexpr uint32_t UB_RESERVE_SIZE = 1024;
constexpr uint32_t SMALL_UB_COPIES_3 = 3; // x/dy/dx三份
constexpr uint32_t UB_COPIES_4 = 4;       // 输入双buffer×2
constexpr uint32_t STAGE2_BUF_COPIES = 8; // ds(3)+db(3)+dgammaOut(2)
constexpr uint32_t BINARY_ADD_COEF = 2;
// DataCopyPad的blockCount上限（多行一次搬运时行数不可超过该值，tiling侧钳制）
constexpr int64_t MAX_BLOCK_COUNT = 4095;
constexpr int64_t CONST_ZERO = 0;
constexpr int64_t CONST_ONE = 1;
constexpr int64_t CONST_TWO = 2;
constexpr int64_t CONST_FOUR = 4;
constexpr int64_t CONST_SIXTY_THREE = 63;
constexpr int64_t CONST_SIXTY_FOUR = 64;
} // namespace

ge::graphStatus GroupNormGradCPerGTiling::GetShapeAttrsInfo()
{
    auto dyDesc = context_->GetInputDesc(INPUT_IDX_DY);
    OP_CHECK_NULL_WITH_CONTEXT(context_, dyDesc);
    commonParams.tTypeStr = dyDesc->GetDataType();
    auto dyShape = context_->GetInputShape(INPUT_IDX_DY)->GetStorageShape();
    OP_TILING_CHECK(InputCheck(dyShape) == ge::GRAPH_FAILED, OP_LOGE(context_->GetNodeName(), "Input check failed."),
                    return ge::GRAPH_FAILED);

    auto dimNum = dyShape.GetDimNum();
    auto attrs = context_->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context_, attrs);
    // Get ATTR
    const bool* dxRequire = attrs->GetAttrPointer<bool>(DX_IS_REQUIRE_IDX);
    commonParams.dxIsRequire = (dxRequire == nullptr) ? true : *dxRequire;
    const bool* dgammaRequire = attrs->GetAttrPointer<bool>(DGAMMA_IS_REQUIRE_IDX);
    commonParams.dgammaIsRequire = (dgammaRequire == nullptr) ? true : *dgammaRequire;
    const bool* dbetaRequire = attrs->GetAttrPointer<bool>(DBETA_IS_REQUIRE_IDX);
    commonParams.dbetaIsRequire = (dbetaRequire == nullptr) ? true : *dbetaRequire;
    const int64_t* gValue = attrs->GetAttrPointer<int64_t>(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, gValue);
    OP_TILING_CHECK((*gValue <= 0),
                    OP_LOGE_FOR_INVALID_VALUE(context_->GetNodeName(), "num_groups", std::to_string(*gValue).c_str(),
                                              "bigger than 0"),
                    return ge::GRAPH_FAILED);
    commonParams.G = static_cast<int64_t>(*gValue);
    commonParams.N = dyShape.GetDim(DIM0);
    commonParams.C = dyShape.GetDim(DIM1);
    OP_TILING_CHECK(
        (commonParams.N <= 0 || commonParams.C <= 0),
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context_->GetNodeName(), "dy", Ops::Base::ToString(dyShape).c_str(),
                                              "The N-dimension and C-dimension of dy must be greater than 0"),
        return ge::GRAPH_FAILED);
    NxG_ = commonParams.N * commonParams.G;
    NxC_ = commonParams.N * commonParams.C;
    commonParams.CPerG = commonParams.C / commonParams.G;
    commonParams.HxW = 1;
    for (uint32_t dimIdx = 2; dimIdx < dimNum; dimIdx++) {
        commonParams.HxW *= dyShape.GetDim(dimIdx);
    }
    OP_TILING_CHECK(ParamsCheck() == ge::GRAPH_FAILED, OP_LOGE(context_->GetNodeName(), "Params check failed."),
                    return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

bool GroupNormGradCPerGTiling::IsCapable()
{
    // NG不超过64，否则CperG分核无意义
    if (NxG_ > C_PER_G_MAX_NG) {
        return false;
    }
    uint32_t tTypeBytes = GetTypeSize(commonParams.tTypeStr);
    uint32_t uTypeBytes = GetTypeSize(commonParams.uTypeStr);
    if (tTypeBytes == 0 || uTypeBytes == 0) {
        return false;
    }
    // 与mix模板UbTiling一致的reserveSpace估算（保守取NxG>16分支）
    int64_t cGFloatAlign = Ops::Base::CeilAlign(commonParams.CPerG,
                                                static_cast<int64_t>(commonParams.blockSize / FLOAT_DTYPE_BYTES));
    int64_t cGHalfAlign = Ops::Base::CeilAlign(commonParams.CPerG,
                                               static_cast<int64_t>(commonParams.blockSize / FLOAT16_DTYPE_BYTES));
    int64_t cgAllocSpace = cGFloatAlign * FLOAT_DTYPE_BYTES * UB_COPIES_4;
    int64_t cGtempSpace = 0;
    if (commonParams.uTypeStr == ge::DT_FLOAT16 || commonParams.uTypeStr == ge::DT_BF16) {
        cGtempSpace = cGHalfAlign * UB_COPIES_4 / CONST_TWO * FLOAT16_DTYPE_BYTES;
    }
    int64_t reserveSpace = cgAllocSpace + cGtempSpace + UB_COPIES_4 * commonParams.blockSize / CONST_TWO;
    if (commonParams.ubSizePlatForm <= reserveSpace) {
        return false;
    }
    int64_t canUseUbSize = (commonParams.ubSizePlatForm - reserveSpace) / CONST_TWO;
    int64_t tAlignFactor = commonParams.blockSize / tTypeBytes;
    // 单核不可能持有 CperG*HW（g_full_load不可行）
    int64_t mode0xDyDxSize = static_cast<int64_t>(
                                 Ops::Base::CeilAlign(commonParams.CPerG * commonParams.HxW, tAlignFactor)) *
                             tTypeBytes * SMALL_UB_COPIES_3;
    int64_t mode0UbCapGNum = canUseUbSize / (mode0xDyDxSize + commonParams.blockSize * CONST_TWO);
    if (mode0UbCapGNum > 0) {
        return false;
    }
    // HW全载可行（UB至少完整放下一行的HW，UB内部计算可迭代）
    int64_t hwAlign = Ops::Base::CeilAlign(commonParams.HxW, tAlignFactor);
    int64_t mode1UbCapCNum = canUseUbSize / (hwAlign * tTypeBytes * SMALL_UB_COPIES_3);
    if (mode1UbCapCNum <= 0) {
        return false;
    }
    int64_t stage3PerUnit = SMALL_UB_COPIES_3 * CONST_TWO * hwAlign * tTypeBytes + uTypeBytes;
    if (stage3PerUnit > static_cast<int64_t>(commonParams.ubSizePlatForm) - UB_RESERVE_SIZE) {
        return false;
    }
    return true;
}

uint32_t GroupNormGradCPerGTiling::GetTypeSize(ge::DataType dtypeStr) const
{
    switch (dtypeStr) {
        case ge::DT_FLOAT:
            return FLOAT_DTYPE_BYTES;
        case ge::DT_BF16:
            return BFLOAT16_DTYPE_BYTES;
        case ge::DT_FLOAT16:
            return FLOAT16_DTYPE_BYTES;
        default:
            OP_LOGE_FOR_INVALID_DTYPE(context_->GetNodeName(), "x",
                                      ge::TypeUtils::DataTypeToSerialString(dtypeStr).c_str(),
                                      "float32, float16 or bfloat16");
            return 0;
    }
}

int64_t GroupNormGradCPerGTiling::FindNearestPower2(const int64_t value) const
{
    if (value <= CONST_ONE) {
        return CONST_ZERO;
    } else if (value <= CONST_TWO) {
        return CONST_ONE;
    } else if (value <= CONST_FOUR) {
        return CONST_TWO;
    } else {
        const int64_t num = value - CONST_ONE;
        const int64_t pow = CONST_SIXTY_THREE - static_cast<int64_t>(__builtin_clzl(num));
        return (CONST_ONE << pow);
    }
}

int64_t GroupNormGradCPerGTiling::GetCacheID(const int64_t idx) const
{
    return __builtin_popcountll(idx ^ (idx + CONST_ONE)) - CONST_ONE;
}

void GroupNormGradCPerGTiling::CalBinaryParams(int64_t reduceNum, int64_t& binaryQuotient, uint32_t& binaryK,
                                               uint32_t& binaryLastNum) const
{
    // 与GroupNormGradRegBaseMixTiling::CalBinaryParams一致（供stage1二分折叠VF使用）
    binaryQuotient = commonParams.vectorLen;
    while (binaryQuotient < reduceNum) {
        binaryQuotient *= BINARY_ADD_COEF;
    }
    binaryQuotient /= BINARY_ADD_COEF;                                  // 二分折叠之后的长度
    int64_t quotientVcaddNum = binaryQuotient / commonParams.vectorLen; // 预留空间大小，存放二分折叠临时变量
    if (quotientVcaddNum <= commonParams.vectorLen) {
        binaryLastNum = static_cast<uint32_t>(quotientVcaddNum);
        binaryK = 0;
    } else {
        auto binaryAddNum = quotientVcaddNum / commonParams.vectorLen;
        binaryK = __builtin_ctzl(binaryAddNum);
        binaryLastNum = commonParams.vectorLen;
    }
}

bool GroupNormGradCPerGTiling::Stage2FactorFeasible(const int64_t factor) const
{
    int64_t rowPitch = Ops::Base::CeilAlign(factor, STAGE2_ROW_PITCH_ALIGN);
    int64_t ng = NxG_;
    int64_t ngAlign = stage2NGAlign_;
    uint32_t uTypeBytes = GetTypeSize(commonParams.uTypeStr);
    // ds(3)+db(3)+dgammaOut(2)个[NG][rowPitch]fp32块
    int64_t bytes = STAGE2_BUF_COPIES * ng * rowPitch * FLOAT_DTYPE_BYTES;
    // gamma块 [G][rowPitch] U类型
    bytes += commonParams.G * rowPitch * uTypeBytes;
    // mean/rstd fp32各一份（b16多一份U临时）
    bytes += CONST_TWO * ng * FLOAT_DTYPE_BYTES;
    if (uTypeBytes != FLOAT_DTYPE_BYTES) {
        bytes += CONST_TWO * ng * uTypeBytes;
    }
    if (commonParams.dxIsRequire) {
        // UpdataCache cache两份(count x NGAlign) + 每轮AR reduce结果一份NGAlign + LastReduceSum折叠临时
        int64_t maxSlice = (stage2UsedCoreNum_ == 1) ? stage2TailCore_ : stage2PerCore_;
        int64_t rounds = Ops::Base::CeilDiv(maxSlice, factor);
        int64_t basicBlock = FindNearestPower2(rounds);
        int64_t cacheCount = (basicBlock != 0) ? CONST_SIXTY_FOUR - __builtin_clzl(basicBlock) : CONST_ONE;
        bytes += (CONST_TWO * cacheCount + CONST_ONE) * ngAlign * FLOAT_DTYPE_BYTES;
        bytes += ng * STAGE2_REDUCE_TMP_ALIGN * FLOAT_DTYPE_BYTES;
    }
    return bytes + UB_RESERVE_SIZE <= static_cast<int64_t>(commonParams.ubSizePlatForm);
}

ge::graphStatus GroupNormGradCPerGTiling::Stage1Tiling()
{
    uint32_t tTypeBytes = GetTypeSize(commonParams.tTypeStr);
    OP_TILING_CHECK(tTypeBytes == 0, OP_LOGE(context_->GetNodeName(), "Calculated tTypeBytes is zero"),
                    return ge::GRAPH_FAILED);
    int64_t tPerBlock = commonParams.blockSize / tTypeBytes;
    stage1HwAlign_ = static_cast<uint32_t>(Ops::Base::CeilAlign(commonParams.HxW, tPerBlock));
    // HW>VLen时的二分折叠参数（VFDbetaDgammaBinaryFoldCommon使用）
    int64_t binaryQuotient = 0;
    uint32_t binaryK = 0;
    uint32_t binaryLastNum = 0;
    CalBinaryParams(commonParams.HxW, binaryQuotient, binaryK, binaryLastNum);
    stage1BinaryAddQuotient_ = static_cast<uint32_t>(binaryQuotient);
    stage1BinaryAddK_ = binaryK;
    stage1BinaryAddLastNum_ = binaryLastNum;
    // 二分折叠临时空间：2 x CeilAlign(HW/4, fp32块对齐)
    stage1BinaryFoldSize_ = static_cast<uint32_t>(
        CONST_TWO *
        Ops::Base::CeilAlign(commonParams.HxW / CONST_TWO / CONST_TWO,
                             static_cast<int64_t>(commonParams.blockSize / FLOAT_DTYPE_BYTES)) *
        FLOAT_DTYPE_BYTES);
    // 每个factor行的UB占用：dy(2)+x(2)行缓冲 + ds(2)+db(2)输出
    int64_t perFactorBytes = UB_COPIES_4 * stage1HwAlign_ * tTypeBytes + UB_COPIES_4 * FLOAT_DTYPE_BYTES;
    int64_t availUb = static_cast<int64_t>(commonParams.ubSizePlatForm) - UB_RESERVE_SIZE - stage1BinaryFoldSize_;
    int64_t factor = availUb / perFactorBytes;
    factor = std::min<int64_t>(factor, MAX_BLOCK_COUNT);
    stage1Factor_ = static_cast<uint32_t>(std::max<int64_t>(factor, CONST_ONE));
    // dy/x单buffer字节数（按行pitch=HwAlign计）
    stage1DySize_ = stage1Factor_ * stage1HwAlign_ * tTypeBytes;
    // NC分核，优先开多核
    int64_t nc = NxC_;
    stage1PerCore_ = static_cast<uint32_t>(Ops::Base::CeilDiv(nc, static_cast<int64_t>(commonParams.coreNum)));
    stage1UsedCoreNum_ = static_cast<uint32_t>(Ops::Base::CeilDiv(nc, static_cast<int64_t>(stage1PerCore_)));
    stage1TailCore_ = static_cast<uint32_t>(nc - static_cast<int64_t>(stage1PerCore_) *
                                                     (static_cast<int64_t>(stage1UsedCoreNum_) - 1));
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GroupNormGradCPerGTiling::Stage2Tiling()
{
    int64_t cPerG = commonParams.CPerG;
    // NG对齐到块大小且最小16元素（b16行pitch 32B对齐的下限，同时供workspace布局/Que buffer使用）
    stage2NGAlign_ = static_cast<uint32_t>(
        std::max(Ops::Base::CeilAlign(NxG_, static_cast<int64_t>(commonParams.blockSize / FLOAT_DTYPE_BYTES)),
                 static_cast<int64_t>(STAGE2_ROW_PITCH_ALIGN)));
    // CperG分核：先按全核均分，再限制单核最少VL个
    int64_t perCore = Ops::Base::CeilDiv(cPerG, static_cast<int64_t>(commonParams.coreNum));
    perCore = std::max<int64_t>(perCore, static_cast<int64_t>(commonParams.vectorLen));
    stage2PerCore_ = static_cast<uint32_t>(perCore);
    stage2UsedCoreNum_ = static_cast<uint32_t>(Ops::Base::CeilDiv(cPerG, perCore));
    stage2TailCore_ = static_cast<uint32_t>(cPerG - perCore * (static_cast<int64_t>(stage2UsedCoreNum_) - 1));
    // 从2的幂递减找最大可行stage2_factor（参考GammaBetaKernelTiling）
    int64_t maxSlice = (stage2UsedCoreNum_ == 1) ? stage2TailCore_ : stage2PerCore_;
    int64_t cand = std::min<int64_t>(STAGE2_FACTOR_MAX, maxSlice);
    if (cand >= CONST_ONE) {
        cand = CONST_ONE << (CONST_SIXTY_THREE - __builtin_clzl(cand));
    }
    stage2Factor_ = 0;
    for (; cand >= CONST_ONE; cand /= CONST_TWO) {
        if (!commonParams.dxIsRequire && !commonParams.dgammaIsRequire) {
            // stage2整体无需计算，factor只需给出合法值
            stage2Factor_ = static_cast<uint32_t>(cand);
            break;
        }
        if (Stage2FactorFeasible(cand)) {
            stage2Factor_ = static_cast<uint32_t>(cand);
            break;
        }
    }
    if (stage2Factor_ == 0) {
        OP_LOGI(context_->GetNodeName(), "c_per_g stage2 factor not feasible, fall to mix. CPerG: %ld, NG: %ld", cPerG,
                NxG_);
        return ge::GRAPH_PARAM_INVALID;
    }
    // factor行pitch（元素，32B对齐，同时满足fp32与b16）
    stage2FactorAlign_ = static_cast<uint32_t>(
        Ops::Base::CeilAlign(static_cast<int64_t>(stage2Factor_), STAGE2_ROW_PITCH_ALIGN));
    // 主核/尾核折叠点与cache result索引
    int64_t mainRounds = Ops::Base::CeilDiv(static_cast<int64_t>(stage2PerCore_), static_cast<int64_t>(stage2Factor_));
    int64_t tailRounds = Ops::Base::CeilDiv(static_cast<int64_t>(stage2TailCore_), static_cast<int64_t>(stage2Factor_));
    stage2MainBasicBlock_ = static_cast<uint32_t>(FindNearestPower2(mainRounds));
    stage2TailBasicBlock_ = static_cast<uint32_t>(FindNearestPower2(tailRounds));
    stage2MainResultCacheId_ = (stage2MainBasicBlock_ != 0) ?
                                   static_cast<uint32_t>(GetCacheID(stage2MainBasicBlock_ - 1)) :
                                   0;
    stage2TailResultCacheId_ = (stage2TailBasicBlock_ != 0) ?
                                   static_cast<uint32_t>(GetCacheID(stage2TailBasicBlock_ - 1)) :
                                   0;
    stage2CacheBufferCount_ = (stage2MainBasicBlock_ != 0) ?
                                  static_cast<uint32_t>(CONST_SIXTY_FOUR - __builtin_clzl(stage2MainBasicBlock_)) :
                                  1;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GroupNormGradCPerGTiling::Stage3Tiling()
{
    uint32_t tTypeBytes = GetTypeSize(commonParams.tTypeStr);
    uint32_t uTypeBytes = GetTypeSize(commonParams.uTypeStr);
    OP_TILING_CHECK(tTypeBytes == 0 || uTypeBytes == 0,
                    OP_LOGE(context_->GetNodeName(), "Calculated dtype bytes is zero"), return ge::GRAPH_FAILED);
    int64_t tPerBlock = commonParams.blockSize / tTypeBytes;
    stage3HwAlign_ = static_cast<uint32_t>(Ops::Base::CeilAlign(commonParams.HxW, tPerBlock));
    // 全载HW后最大载入量：dy(2)+x(2)+dx(2)行缓冲 + gammaU一份 + gammaF32一份(fp32)
    int64_t perFactorBytes = SMALL_UB_COPIES_3 * CONST_TWO * stage3HwAlign_ * tTypeBytes + uTypeBytes +
                             FLOAT_DTYPE_BYTES;
    int64_t availUb = static_cast<int64_t>(commonParams.ubSizePlatForm) - UB_RESERVE_SIZE;
    int64_t factor = availUb / perFactorBytes;
    factor = std::min<int64_t>(factor, MAX_BLOCK_COUNT);
    stage3Factor_ = static_cast<uint32_t>(std::max<int64_t>(factor, CONST_ONE));
    // dy/x/dx单buffer字节数（按行pitch=HwAlign计）
    stage3DySize_ = stage3Factor_ * stage3HwAlign_ * tTypeBytes;
    // 总数据块 = NG x ceil(CperG / stage3_factor)，再分核
    int64_t blocksPerG = Ops::Base::CeilDiv(commonParams.CPerG, static_cast<int64_t>(stage3Factor_));
    int64_t totalTiles = NxG_ * blocksPerG;
    stage3PerCore_ = static_cast<uint32_t>(Ops::Base::CeilDiv(totalTiles, static_cast<int64_t>(commonParams.coreNum)));
    stage3UsedCoreNum_ = static_cast<uint32_t>(Ops::Base::CeilDiv(totalTiles, static_cast<int64_t>(stage3PerCore_)));
    stage3TailCore_ = static_cast<uint32_t>(totalTiles - static_cast<int64_t>(stage3PerCore_) *
                                                             (static_cast<int64_t>(stage3UsedCoreNum_) - 1));
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GroupNormGradCPerGTiling::DoOpTiling()
{
    ubSize_ = static_cast<uint32_t>(commonParams.ubSizePlatForm);
    OP_TILING_CHECK(Stage1Tiling() != ge::GRAPH_SUCCESS,
                    OP_LOGE(context_->GetNodeName(), "fail to calculate c_per_g stage1 tiling"),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(Stage2Tiling() != ge::GRAPH_SUCCESS,
                    OP_LOGI(context_->GetNodeName(), "c_per_g stage2 not capable, fall to mix"),
                    return ge::GRAPH_PARAM_INVALID);
    OP_TILING_CHECK(Stage3Tiling() != ge::GRAPH_SUCCESS,
                    OP_LOGE(context_->GetNodeName(), "fail to calculate c_per_g stage3 tiling"),
                    return ge::GRAPH_FAILED);
    // stage4：NC reduce成C，复用ra_reduce_common（mode1/mode2）
    RaReduceCommonParam raParam;
    raParam.c = commonParams.C;
    raParam.reduceNCnt = commonParams.N;
    raParam.elemSize = GetTypeSize(commonParams.uTypeStr);
    raParam.ubSizePlatForm = static_cast<uint32_t>(commonParams.ubSizePlatForm);
    raParam.coreNum = commonParams.coreNum;
    raParam.blockSize = commonParams.blockSize;
    OP_TILING_CHECK(NCreduceTiling(raParam, raReduce_) != ge::GRAPH_SUCCESS,
                    OP_LOGI(context_->GetNodeName(), "c_per_g stage4 not capable, fall to mix"),
                    return ge::GRAPH_PARAM_INVALID);
    stage4CoreUsed_ = raReduce_.get_stage4_core_used();
    stage4Mode_ = raReduce_.get_stage4_mode();
    return ge::GRAPH_SUCCESS;
}

uint64_t GroupNormGradCPerGTiling::GetTilingKey() const
{
    uint64_t tilingKey = this->modeKey_;
    if (commonParams.tTypeStr == ge::DataType::DT_FLOAT) {
        tilingKey += static_cast<uint64_t>(GNGDtypeKey::FLOAT_FLOAT);
    } else if (commonParams.tTypeStr == ge::DataType::DT_FLOAT16) {
        if (commonParams.uTypeStr == ge::DataType::DT_FLOAT16) {
            tilingKey += static_cast<uint64_t>(GNGDtypeKey::HALF_HALF);
        } else if (commonParams.uTypeStr == ge::DataType::DT_FLOAT) {
            tilingKey += static_cast<uint64_t>(GNGDtypeKey::HALF_FLOAT);
        }
    } else if (commonParams.tTypeStr == ge::DataType::DT_BF16) {
        if (commonParams.uTypeStr == ge::DataType::DT_BF16) {
            tilingKey += static_cast<uint64_t>(GNGDtypeKey::BF16_BF16);
        } else if (commonParams.uTypeStr == ge::DataType::DT_FLOAT) {
            tilingKey += static_cast<uint64_t>(GNGDtypeKey::BF16_FLOAT);
        }
    }
    OP_LOGD(opName, "c_per_g tilingKey = %lld.", tilingKey);
    return tilingKey;
}

ge::graphStatus GroupNormGradCPerGTiling::GetWorkspaceSize()
{
    // wsDs[NC] | wsDb[NC] | wsDgamma[NC] | sum1Partial[used2*NGAlign] | sum2Partial[used2*NGAlign]
    // | sum1[NGAlign] | sum2[NGAlign]（单位：float）
    int64_t nc = NxC_;
    workSpaceSize_ = 3 * nc;
    workSpaceSize_ += 2 * static_cast<int64_t>(stage2UsedCoreNum_) * stage2NGAlign_;
    workSpaceSize_ += 2 * static_cast<int64_t>(stage2NGAlign_);
    auto workspaces = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, workspaces);
    size_t usrWorkspaceSize = static_cast<size_t>(workSpaceSize_) * FLOAT_DTYPE_BYTES;
    workspaces[0] = commonParams.sysWorkspaceSize + usrWorkspaceSize;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GroupNormGradCPerGTiling::PostTiling()
{
    SetTilingData();
    PrintTilingData();
    uint32_t blockDim = std::max(std::max(stage1UsedCoreNum_, stage2UsedCoreNum_),
                                 std::max(stage3UsedCoreNum_, stage4CoreUsed_));
    context_->SetBlockDim(blockDim);
    context_->SetScheduleMode(1);
    tilingData.SaveToBuffer(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity());
    context_->GetRawTilingData()->SetDataSize(tilingData.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

void GroupNormGradCPerGTiling::SetTilingData()
{
    tilingData.cPerGBase.set_N(commonParams.N);
    tilingData.cPerGBase.set_C(commonParams.C);
    tilingData.cPerGBase.set_G(commonParams.G);
    tilingData.cPerGBase.set_C_per_g(commonParams.CPerG);
    tilingData.cPerGBase.set_HW(commonParams.HxW);
    tilingData.cPerGBase.set_ub_size(static_cast<int32_t>(commonParams.ubSizePlatForm));
    tilingData.cPerGBase.set_dx_is_require(commonParams.dxIsRequire ? 1 : 0);
    tilingData.cPerGBase.set_dgamma_is_require(commonParams.dgammaIsRequire ? 1 : 0);
    tilingData.cPerGBase.set_dbeta_is_require(commonParams.dbetaIsRequire ? 1 : 0);
    tilingData.cPerGBase.set_stage1_used_core_num(stage1UsedCoreNum_);
    tilingData.cPerGBase.set_stage2_used_core_num(stage2UsedCoreNum_);
    tilingData.cPerGBase.set_stage3_used_core_num(stage3UsedCoreNum_);
    tilingData.cPerGBase.set_NG_align(stage2NGAlign_);

    tilingData.cPerGStage1.set_stage1_per_core(stage1PerCore_);
    tilingData.cPerGStage1.set_stage1_tail_core(stage1TailCore_);
    tilingData.cPerGStage1.set_stage1_factor(stage1Factor_);
    tilingData.cPerGStage1.set_stage1_HW_align(stage1HwAlign_);
    tilingData.cPerGStage1.set_stage1_dy_size(stage1DySize_);
    tilingData.cPerGStage1.set_stage1_binary_add_quotient(stage1BinaryAddQuotient_);
    tilingData.cPerGStage1.set_stage1_binary_add_k(stage1BinaryAddK_);
    tilingData.cPerGStage1.set_stage1_binary_add_last_num(stage1BinaryAddLastNum_);
    tilingData.cPerGStage1.set_stage1_binary_fold_size(stage1BinaryFoldSize_);

    tilingData.cPerGStage2.set_stage2_per_core(stage2PerCore_);
    tilingData.cPerGStage2.set_stage2_tail_core(stage2TailCore_);
    tilingData.cPerGStage2.set_stage2_factor(stage2Factor_);
    tilingData.cPerGStage2.set_stage2_factor_align(stage2FactorAlign_);
    tilingData.cPerGStage2.set_stage2_cache_buffer_count(stage2CacheBufferCount_);
    tilingData.cPerGStage2.set_stage2_main_core_basic_block(stage2MainBasicBlock_);
    tilingData.cPerGStage2.set_stage2_tail_core_basic_block(stage2TailBasicBlock_);
    tilingData.cPerGStage2.set_stage2_main_result_cacheid(stage2MainResultCacheId_);
    tilingData.cPerGStage2.set_stage2_tail_result_cacheid(stage2TailResultCacheId_);

    tilingData.cPerGStage3.set_stage3_per_core(stage3PerCore_);
    tilingData.cPerGStage3.set_stage3_tail_core(stage3TailCore_);
    tilingData.cPerGStage3.set_stage3_factor(stage3Factor_);
    tilingData.cPerGStage3.set_stage3_HW_align(stage3HwAlign_);
    tilingData.cPerGStage3.set_stage3_dy_size(stage3DySize_);

    tilingData.raReduceCommon.set_stage4_mode(raReduce_.get_stage4_mode());
    tilingData.raReduceCommon.set_stage4_c_factor(raReduce_.get_stage4_c_factor());
    tilingData.raReduceCommon.set_stage4_c_block_factor(raReduce_.get_stage4_c_block_factor());
    tilingData.raReduceCommon.set_stage4_c_tail_block_factor(raReduce_.get_stage4_c_tail_block_factor());
    tilingData.raReduceCommon.set_stage4_core_used(raReduce_.get_stage4_core_used());
    tilingData.raReduceCommon.set_stage4_binary_add_quotient(raReduce_.get_stage4_binary_add_quotient());
    tilingData.raReduceCommon.set_stage4_binary_add_k(raReduce_.get_stage4_binary_add_k());
    tilingData.raReduceCommon.set_stage4_c_num_mode2_per_core(raReduce_.get_stage4_c_num_mode2_per_core());
    tilingData.raReduceCommon.set_stage4_tail_c_num_mode2_per_core(raReduce_.get_stage4_tail_c_num_mode2_per_core());
    tilingData.raReduceCommon.set_stage4_reduce_n_cnt(raReduce_.get_stage4_reduce_n_cnt());
    tilingData.raReduceCommon.set_stage4_loop_cnt(raReduce_.get_stage4_loop_cnt());
    tilingData.raReduceCommon.set_stage4_factor_n(raReduce_.get_stage4_factor_n());
    tilingData.raReduceCommon.set_stage4_c_factor_mode2(raReduce_.get_stage4_c_factor_mode2());
    tilingData.raReduceCommon.set_stage4_c_loop_main_block(raReduce_.get_stage4_c_loop_main_block());
    tilingData.raReduceCommon.set_stage4_c_tail_main_block(raReduce_.get_stage4_c_tail_main_block());
    tilingData.raReduceCommon.set_stage4_c_loop_tail_block(raReduce_.get_stage4_c_loop_tail_block());
    tilingData.raReduceCommon.set_stage4_c_tail_tail_block(raReduce_.get_stage4_c_tail_tail_block());
    tilingData.raReduceCommon.set_stage4_n_factor_mode2(raReduce_.get_stage4_n_factor_mode2());
    tilingData.raReduceCommon.set_stage4_n_loop(raReduce_.get_stage4_n_loop());
    tilingData.raReduceCommon.set_stage4_n_main_fold_count(raReduce_.get_stage4_n_main_fold_count());
    tilingData.raReduceCommon.set_stage4_n_tail(raReduce_.get_stage4_n_tail());
    tilingData.raReduceCommon.set_stage4_cache_buffer_count(raReduce_.get_stage4_cache_buffer_count());
    tilingData.raReduceCommon.set_stage4_result_cache_id(raReduce_.get_stage4_result_cache_id());
}

void GroupNormGradCPerGTiling::PrintTilingData() const
{
    OP_LOGD(opName, "N:                       %ld.", commonParams.N);
    OP_LOGD(opName, "C:                       %ld.", commonParams.C);
    OP_LOGD(opName, "G:                       %ld.", commonParams.G);
    OP_LOGD(opName, "CPerG:                   %ld.", commonParams.CPerG);
    OP_LOGD(opName, "HxW:                     %ld.", commonParams.HxW);
    OP_LOGD(opName, "NxG:                     %ld.", NxG_);
    OP_LOGD(opName, "dxIsRequire:             %d.", commonParams.dxIsRequire);
    OP_LOGD(opName, "dgammaIsRequire:         %d.", commonParams.dgammaIsRequire);
    OP_LOGD(opName, "dbetaIsRequire:          %d.", commonParams.dbetaIsRequire);
    OP_LOGD(opName, "stage1UsedCoreNum:       %d.", stage1UsedCoreNum_);
    OP_LOGD(opName, "stage1PerCore:           %d.", stage1PerCore_);
    OP_LOGD(opName, "stage1TailCore:          %d.", stage1TailCore_);
    OP_LOGD(opName, "stage1Factor:            %d.", stage1Factor_);
    OP_LOGD(opName, "stage1HwAlign:           %d.", stage1HwAlign_);
    OP_LOGD(opName, "stage1DySize:            %d.", stage1DySize_);
    OP_LOGD(opName, "stage1BinaryAddQuotient: %d.", stage1BinaryAddQuotient_);
    OP_LOGD(opName, "stage1BinaryAddK:        %d.", stage1BinaryAddK_);
    OP_LOGD(opName, "stage1BinaryAddLastNum:  %d.", stage1BinaryAddLastNum_);
    OP_LOGD(opName, "stage1BinaryFoldSize:    %d.", stage1BinaryFoldSize_);
    OP_LOGD(opName, "stage2UsedCoreNum:       %d.", stage2UsedCoreNum_);
    OP_LOGD(opName, "stage2PerCore:           %d.", stage2PerCore_);
    OP_LOGD(opName, "stage2TailCore:          %d.", stage2TailCore_);
    OP_LOGD(opName, "stage2Factor:            %d.", stage2Factor_);
    OP_LOGD(opName, "stage2FactorAlign:       %d.", stage2FactorAlign_);
    OP_LOGD(opName, "stage2NGAlign:           %d.", stage2NGAlign_);
    OP_LOGD(opName, "stage2CacheBufferCount:  %d.", stage2CacheBufferCount_);
    OP_LOGD(opName, "stage2MainBasicBlock:    %d.", stage2MainBasicBlock_);
    OP_LOGD(opName, "stage2TailBasicBlock:    %d.", stage2TailBasicBlock_);
    OP_LOGD(opName, "stage2MainResultCacheId: %d.", stage2MainResultCacheId_);
    OP_LOGD(opName, "stage2TailResultCacheId: %d.", stage2TailResultCacheId_);
    OP_LOGD(opName, "stage3UsedCoreNum:       %d.", stage3UsedCoreNum_);
    OP_LOGD(opName, "stage3PerCore:           %d.", stage3PerCore_);
    OP_LOGD(opName, "stage3TailCore:          %d.", stage3TailCore_);
    OP_LOGD(opName, "stage3Factor:            %d.", stage3Factor_);
    OP_LOGD(opName, "stage3HwAlign:           %d.", stage3HwAlign_);
    OP_LOGD(opName, "stage3DySize:            %d.", stage3DySize_);
    OP_LOGD(opName, "stage4Mode:              %d.", stage4Mode_);
    OP_LOGD(opName, "stage4CoreUsed:          %d.", stage4CoreUsed_);
    OP_LOGD(opName, "workSpaceSize:           %ld.", workSpaceSize_);
}

// 注册 c_per_g 模板 tiling（优先级150：empty=100优先，mix=200兜底）
REGISTER_TILING_TEMPLATE("GroupNormGrad", GroupNormGradCPerGTiling, 150);
} // namespace optiling
