
/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the License).
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file group_norm_grad_split_c_per_g_tiling.cpp
 * \brief split_c_per_g 模板 tiling：NG全载、CperG分核（stage1~stage4四段切分）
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

ge::graphStatus GroupNormGradSplitCPerGTiling::GetShapeAttrsInfo()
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

    // 全载能力预判（基于compile info的UB/核数预算，区分HWUBFullLoad与HWRecompute两种情况）
    auto compileInfo = context_->GetCompileInfo<GroupNormGradCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context_, compileInfo);
    int64_t ubSize = static_cast<int64_t>(compileInfo->ubSizePlatForm);
    int64_t coreNum = static_cast<int64_t>(compileInfo->totalCoreNum);
    int64_t vectorLen = static_cast<int64_t>(compileInfo->vectorLen / FLOAT_DTYPE_BYTES);
    int64_t blockSize = static_cast<int64_t>(compileInfo->blockSize);
    uint32_t tTypeBytes = GetTypeSize(commonParams.tTypeStr);
    uint32_t uTypeBytes = GetTypeSize(commonParams.uTypeStr);
    hwUbFullLoad_ = false;
    ngUbFullLoad_ = false;
    if (tTypeBytes == 0 || uTypeBytes == 0 || ubSize <= 0 || coreNum <= 0 || blockSize <= 0 || vectorLen <= 0) {
        return ge::GRAPH_SUCCESS;
    }

    // HW全载判定（stage1/stage3按行全载HW，不可全载时走recompute类模板）：
    // UseUB = 6*hwAlign*tBytes + uBytes + fp32 + UB_RESERVE <= ubSize（dy/x/dx双buffer共6行+gamma两份）
    int64_t tAlignFactor = blockSize / tTypeBytes;
    int64_t hwAlign = Ops::Base::CeilAlign(commonParams.HxW, tAlignFactor);
    hwUbFullLoad_ = (SMALL_UB_COPIES_3 * CONST_TWO * hwAlign * tTypeBytes + uTypeBytes + FLOAT_DTYPE_BYTES +
                     UB_RESERVE_SIZE) <= ubSize;

    // NG全载判定（stage2的[NG][factor]块需入UB，取最小factor即行pitch=16的最松情况）：
    // UseUB = 8*NG*16*fp32 + G*16*uBytes + 2*NG*(fp32+uBytes) + (2*cacheCount+1)*NGAlign*fp32
    //         + NG*32*fp32 + UB_RESERVE <= ubSize
    int64_t ng = NxG_;
    int64_t ngAlign = Ops::Base::CeilAlign(ng, blockSize / FLOAT_DTYPE_BYTES);
    int64_t perCore = std::max(Ops::Base::CeilDiv(commonParams.CPerG, coreNum), vectorLen);
    int64_t basicBlock = FindNearestPower2(perCore);
    int64_t cacheCount = (basicBlock != 0) ? CONST_SIXTY_FOUR - __builtin_clzl(basicBlock) : CONST_ONE;
    int64_t ngBytes = STAGE2_BUF_COPIES * ng * STAGE2_ROW_PITCH_ALIGN * FLOAT_DTYPE_BYTES;
    ngBytes += commonParams.G * STAGE2_ROW_PITCH_ALIGN * uTypeBytes;
    ngBytes += CONST_TWO * ng * FLOAT_DTYPE_BYTES;
    if (uTypeBytes != FLOAT_DTYPE_BYTES) {
        ngBytes += CONST_TWO * ng * uTypeBytes;
    }
    if (commonParams.dxIsRequire) {
        ngBytes += (CONST_TWO * cacheCount + CONST_ONE) * ngAlign * FLOAT_DTYPE_BYTES;
        ngBytes += ng * STAGE2_REDUCE_TMP_ALIGN * FLOAT_DTYPE_BYTES;
    }
    ngUbFullLoad_ = (ngBytes + UB_RESERVE_SIZE) <= ubSize;
    return ge::GRAPH_SUCCESS;
}

bool GroupNormGradSplitCPerGTiling::IsCapable()
{
    // 门限1：dtype合法（tType/uType均受支持，详细报错由命中的模板负责）
    uint32_t tTypeBytes = GetTypeSize(commonParams.tTypeStr);
    uint32_t uTypeBytes = GetTypeSize(commonParams.uTypeStr);
    if (tTypeBytes == 0 || uTypeBytes == 0) {
        return false;
    }

    // 门限2：NG最大尺寸（NG超过核数则CperG分核无意义，走mix模板；核数取compile info的block dim）
    if (NxG_ > static_cast<int64_t>(commonParams.coreNum)) {
        return false;
    }

    // 门限3：CperG最小尺寸（单核g_full_load可行，即单核可完整持有CperG*HW时，走mix模板更优）
    // reserveSpace：与mix模板UbTiling一致的预留估算（保守取NxG>16分支）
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
    if (commonParams.ubSizePlatForm <= static_cast<uint64_t>(reserveSpace)) {
        return false;
    }
    int64_t canUseUbSize = (static_cast<int64_t>(commonParams.ubSizePlatForm) - reserveSpace) / CONST_TWO;
    int64_t tAlignFactor = commonParams.blockSize / tTypeBytes;
    // g_full_load单核最多可载组数：每组CeilAlign(CperG*HW)三份（dy/x/dx）+ 两组对齐块
    int64_t mode0xDyDxSize = static_cast<int64_t>(
                                 Ops::Base::CeilAlign(commonParams.CPerG * commonParams.HxW, tAlignFactor)) *
                             tTypeBytes * SMALL_UB_COPIES_3;
    int64_t gFullLoadUbCapGNum = canUseUbSize / (mode0xDyDxSize + commonParams.blockSize * CONST_TWO);
    if (gFullLoadUbCapGNum > 0) {
        return false;
    }

    // 门限4：HW可全载UB（stage1/stage3需要HW全载，flag在GetShapeAttrsInfo中计算）
    if (!hwUbFullLoad_) {
        return false;
    }

    // 门限5：NG可全载UB（stage2需要NG全载，flag在GetShapeAttrsInfo中计算；精确factor搜索由Stage2Tiling兜底）
    if (!ngUbFullLoad_) {
        return false;
    }

    // 门限6：stage4 NC reduce可行（ra_reduce_common提供的能力判定接口）
    RaReduceCommonParam raParam;
    raParam.c = commonParams.C;
    raParam.reduceNCnt = commonParams.N;
    raParam.elemSize = uTypeBytes;
    raParam.ubSizePlatForm = static_cast<uint32_t>(commonParams.ubSizePlatForm);
    raParam.coreNum = commonParams.coreNum;
    raParam.blockSize = commonParams.blockSize;
    if (!NCreduceIsCapable(raParam)) {
        return false;
    }
    return true;
}

uint32_t GroupNormGradSplitCPerGTiling::GetTypeSize(ge::DataType dtypeStr) const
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

int64_t GroupNormGradSplitCPerGTiling::FindNearestPower2(const int64_t value) const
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

int64_t GroupNormGradSplitCPerGTiling::GetCacheID(const int64_t idx) const
{
    return __builtin_popcountll(idx ^ (idx + CONST_ONE)) - CONST_ONE;
}

void GroupNormGradSplitCPerGTiling::CalBinaryParams(int64_t reduceNum, int64_t& binaryQuotient, uint32_t& binaryK,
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

bool GroupNormGradSplitCPerGTiling::Stage2FactorFeasible(const int64_t factor) const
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

ge::graphStatus GroupNormGradSplitCPerGTiling::Stage1Tiling()
{
    int64_t nc = NxC_;
    int64_t coreNum = static_cast<int64_t>(commonParams.coreNum);
    int64_t ubSize = static_cast<int64_t>(commonParams.ubSizePlatForm);
    int64_t tTypeBytes = GetTypeSize(commonParams.tTypeStr);
    OP_TILING_CHECK(tTypeBytes == 0, OP_LOGE(context_->GetNodeName(), "Calculated tTypeBytes is zero"),
                    return ge::GRAPH_FAILED);
    int64_t tPerBlock = commonParams.blockSize / tTypeBytes;

    // 分核：NC均分到各核，主核stage1PerCore个，尾核stage1TailCore个
    stage1PerCore_ = static_cast<uint32_t>(Ops::Base::CeilDiv(nc, coreNum));
    stage1UsedCoreNum_ = static_cast<uint32_t>(Ops::Base::CeilDiv(nc, static_cast<int64_t>(stage1PerCore_)));
    stage1TailCore_ = static_cast<uint32_t>(nc - static_cast<int64_t>(stage1PerCore_) *
                                                     (static_cast<int64_t>(stage1UsedCoreNum_) - 1));

    // 公式：HW轴行pitch对齐到32B（UB行首对齐）
    stage1HwAlign_ = static_cast<uint32_t>(Ops::Base::CeilAlign(commonParams.HxW, tPerBlock));

    // 公式：HW>VLen时二分折叠参数与临时空间（临时空间为2 x CeilAlign(HW/4, fp32块对齐)）
    int64_t binaryQuotient = 0;
    uint32_t binaryK = 0;
    uint32_t binaryLastNum = 0;
    CalBinaryParams(commonParams.HxW, binaryQuotient, binaryK, binaryLastNum);
    int64_t binaryFoldSize = CONST_TWO *
                             Ops::Base::CeilAlign(commonParams.HxW / CONST_TWO / CONST_TWO,
                                                  static_cast<int64_t>(commonParams.blockSize / FLOAT_DTYPE_BYTES)) *
                             FLOAT_DTYPE_BYTES;

    // 切UB：每factor行的UB占用公式
    // UseUB = (4*hwAlign*tBytes + 4*fp32)*factor + binaryFoldSize + UB_RESERVE
    // 移项后得到 factor <= (ubSize - UB_RESERVE - binaryFoldSize) / (4*hwAlign*tBytes + 4*fp32)
    int64_t perFactorBytes = UB_COPIES_4 * stage1HwAlign_ * tTypeBytes + UB_COPIES_4 * FLOAT_DTYPE_BYTES;
    int64_t factor = (ubSize - UB_RESERVE_SIZE - binaryFoldSize) / perFactorBytes;
    factor = std::min<int64_t>(factor, MAX_BLOCK_COUNT);

    // 校验：factor至少为1（HW全载已由IsCapable保证）
    stage1Factor_ = static_cast<uint32_t>(std::max<int64_t>(factor, CONST_ONE));

    // 二分折叠参数直接落tilingdata（仅stage1内部使用，参考lngv3在阶段函数内收敛）
    tilingData.cPerGStage1.set_stage1BinaryAddQuotient(static_cast<uint32_t>(binaryQuotient));
    tilingData.cPerGStage1.set_stage1BinaryAddK(binaryK);
    tilingData.cPerGStage1.set_stage1BinaryAddLastNum(binaryLastNum);
    tilingData.cPerGStage1.set_stage1BinaryFoldSize(static_cast<uint32_t>(binaryFoldSize));
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GroupNormGradSplitCPerGTiling::Stage2Tiling()
{
    int64_t cPerG = commonParams.CPerG;
    int64_t coreNum = static_cast<int64_t>(commonParams.coreNum);

    // 分核：CperG均分到各核（单核最少vectorLen个），主核stage2PerCore个，尾核stage2TailCore个
    int64_t perCore = std::max(Ops::Base::CeilDiv(cPerG, coreNum), static_cast<int64_t>(commonParams.vectorLen));
    stage2PerCore_ = static_cast<uint32_t>(perCore);
    stage2UsedCoreNum_ = static_cast<uint32_t>(Ops::Base::CeilDiv(cPerG, perCore));
    stage2TailCore_ = static_cast<uint32_t>(cPerG - perCore * (static_cast<int64_t>(stage2UsedCoreNum_) - 1));

    // 公式：NG对齐到fp32块32B（sum/cache/partial的行pitch，供workspace布局与Que buffer共用；
    // [NG][factor]数据块本身只对齐最后一维factor，NG维不额外对齐）
    stage2NGAlign_ = static_cast<uint32_t>(
        Ops::Base::CeilAlign(NxG_, static_cast<int64_t>(commonParams.blockSize / FLOAT_DTYPE_BYTES)));

    // 切UB：从2的幂递减找最大可行stage2Factor（factor行pitch按16对齐保证b16行32B）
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

    // 校验：连最小factor都不可行则NG全载失败，落回mix模板
    if (stage2Factor_ == 0) {
        OP_LOGI(context_->GetNodeName(), "split_c_per_g stage2 factor not feasible, fall to mix. CPerG: %ld, NG: %ld",
                cPerG, NxG_);
        return ge::GRAPH_PARAM_INVALID;
    }

    // 公式：factor行pitch（元素，32B对齐，同时满足fp32与b16）
    stage2FactorAlign_ = static_cast<uint32_t>(
        Ops::Base::CeilAlign(static_cast<int64_t>(stage2Factor_), STAGE2_ROW_PITCH_ALIGN));

    // 公式：主核/尾核的折叠点与cache result索引（二分树）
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

ge::graphStatus GroupNormGradSplitCPerGTiling::Stage3Tiling()
{
    int64_t coreNum = static_cast<int64_t>(commonParams.coreNum);
    int64_t ubSize = static_cast<int64_t>(commonParams.ubSizePlatForm);
    int64_t tTypeBytes = GetTypeSize(commonParams.tTypeStr);
    int64_t uTypeBytes = GetTypeSize(commonParams.uTypeStr);
    OP_TILING_CHECK(tTypeBytes == 0 || uTypeBytes == 0,
                    OP_LOGE(context_->GetNodeName(), "Calculated dtype bytes is zero"), return ge::GRAPH_FAILED);
    int64_t tPerBlock = commonParams.blockSize / tTypeBytes;

    // 公式：HW轴行pitch对齐到32B（UB行首对齐）
    stage3HwAlign_ = static_cast<uint32_t>(Ops::Base::CeilAlign(commonParams.HxW, tPerBlock));

    // 切UB：全载HW后每factor行的UB占用公式
    // UseUB = 6*hwAlign*tBytes + uBytes + fp32（dy/x/dx双buffer共6行 + gamma两份）
    // 移项后得到 factor <= (ubSize - UB_RESERVE) / (6*hwAlign*tBytes + uBytes + fp32)
    int64_t perFactorBytes = SMALL_UB_COPIES_3 * CONST_TWO * stage3HwAlign_ * tTypeBytes + uTypeBytes +
                             FLOAT_DTYPE_BYTES;
    int64_t factor = (ubSize - UB_RESERVE_SIZE) / perFactorBytes;
    factor = std::min<int64_t>(factor, MAX_BLOCK_COUNT);

    // 校验：factor至少为1（HW全载已由IsCapable保证）
    stage3Factor_ = static_cast<uint32_t>(std::max<int64_t>(factor, CONST_ONE));

    // 分核：总数据块 = NG x ceil(CperG / stage3Factor)，均分到各核，
    // 主核stage3PerCore个，尾核stage3TailCore个
    int64_t blocksPerG = Ops::Base::CeilDiv(commonParams.CPerG, static_cast<int64_t>(stage3Factor_));
    int64_t totalTiles = NxG_ * blocksPerG;
    stage3PerCore_ = static_cast<uint32_t>(Ops::Base::CeilDiv(totalTiles, coreNum));
    stage3UsedCoreNum_ = static_cast<uint32_t>(Ops::Base::CeilDiv(totalTiles, static_cast<int64_t>(stage3PerCore_)));
    stage3TailCore_ = static_cast<uint32_t>(totalTiles - static_cast<int64_t>(stage3PerCore_) *
                                                             (static_cast<int64_t>(stage3UsedCoreNum_) - 1));
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GroupNormGradSplitCPerGTiling::Stage4Tiling()
{
    // stage4：NC reduce成C，复用ra_reduce_common（mode1/mode2）
    RaReduceCommonParam raParam;
    raParam.c = commonParams.C;
    raParam.reduceNCnt = commonParams.N;
    raParam.elemSize = GetTypeSize(commonParams.uTypeStr);
    raParam.ubSizePlatForm = static_cast<uint32_t>(commonParams.ubSizePlatForm);
    raParam.coreNum = commonParams.coreNum;
    raParam.blockSize = commonParams.blockSize;
    OP_TILING_CHECK(NCreduceTiling(raParam, raReduce_) != ge::GRAPH_SUCCESS,
                    OP_LOGI(context_->GetNodeName(), "split_c_per_g stage4 not capable, fall to mix"),
                    return ge::GRAPH_PARAM_INVALID);
    stage4CoreUsed_ = raReduce_.get_stage4_core_used();
    stage4Mode_ = raReduce_.get_stage4_mode();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GroupNormGradSplitCPerGTiling::DoOpTiling()
{
    OP_TILING_CHECK(Stage1Tiling() != ge::GRAPH_SUCCESS,
                    OP_LOGE(context_->GetNodeName(), "fail to calculate split_c_per_g stage1 tiling"),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(Stage2Tiling() != ge::GRAPH_SUCCESS,
                    OP_LOGI(context_->GetNodeName(), "split_c_per_g stage2 not capable, fall to mix"),
                    return ge::GRAPH_PARAM_INVALID);
    OP_TILING_CHECK(Stage3Tiling() != ge::GRAPH_SUCCESS,
                    OP_LOGE(context_->GetNodeName(), "fail to calculate split_c_per_g stage3 tiling"),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(Stage4Tiling() != ge::GRAPH_SUCCESS,
                    OP_LOGI(context_->GetNodeName(), "split_c_per_g stage4 not capable, fall to mix"),
                    return ge::GRAPH_PARAM_INVALID);
    return ge::GRAPH_SUCCESS;
}

uint64_t GroupNormGradSplitCPerGTiling::GetTilingKey() const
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
    OP_LOGD(opName, "split_c_per_g tilingKey = %lld.", tilingKey);
    return tilingKey;
}

ge::graphStatus GroupNormGradSplitCPerGTiling::GetWorkspaceSize()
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

ge::graphStatus GroupNormGradSplitCPerGTiling::PostTiling()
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

void GroupNormGradSplitCPerGTiling::SetTilingData()
{
    tilingData.cPerGBase.set_N(commonParams.N);                                         // N
    tilingData.cPerGBase.set_C(commonParams.C);                                         // C
    tilingData.cPerGBase.set_G(commonParams.G);                                         // G
    tilingData.cPerGBase.set_CPerG(commonParams.CPerG);                                 // CperG = C/G
    tilingData.cPerGBase.set_HW(commonParams.HxW);                                      // H*W
    tilingData.cPerGBase.set_ubSize(static_cast<int32_t>(commonParams.ubSizePlatForm)); // 平台UB大小
    tilingData.cPerGBase.set_dxIsRequire(commonParams.dxIsRequire ? 1 : 0);             // dx是否需要计算
    tilingData.cPerGBase.set_dgammaIsRequire(commonParams.dgammaIsRequire ? 1 : 0);     // dgamma是否需要计算
    tilingData.cPerGBase.set_dbetaIsRequire(commonParams.dbetaIsRequire ? 1 : 0);       // dbeta是否需要计算
    tilingData.cPerGBase.set_stage1UsedCoreNum(stage1UsedCoreNum_);                     // stage1使用的核数
    tilingData.cPerGBase.set_stage2UsedCoreNum(stage2UsedCoreNum_);                     // stage2使用的核数
    tilingData.cPerGBase.set_stage3UsedCoreNum(stage3UsedCoreNum_);                     // stage3使用的核数
    tilingData.cPerGBase.set_NGAlign(stage2NGAlign_); // NG轴对齐大小（sum/cache行pitch）

    tilingData.cPerGStage1.set_stage1PerCore(stage1PerCore_);   // stage1主核处理NC数量
    tilingData.cPerGStage1.set_stage1TailCore(stage1TailCore_); // stage1尾核处理NC数量
    tilingData.cPerGStage1.set_stage1Factor(stage1Factor_);     // stage1单次处理NC数量
    tilingData.cPerGStage1.set_stage1HwAlign(stage1HwAlign_);   // stage1 HW轴对齐大小（UB行pitch）

    tilingData.cPerGStage2.set_stage2PerCore(stage2PerCore_);                   // stage2主核处理CperG数量
    tilingData.cPerGStage2.set_stage2TailCore(stage2TailCore_);                 // stage2尾核处理CperG数量
    tilingData.cPerGStage2.set_stage2Factor(stage2Factor_);                     // stage2单次处理CperG数量
    tilingData.cPerGStage2.set_stage2FactorAlign(stage2FactorAlign_);           // stage2 factor行pitch（32B对齐）
    tilingData.cPerGStage2.set_stage2CacheBufferCount(stage2CacheBufferCount_); // stage2使用的cache数量
    tilingData.cPerGStage2.set_stage2MainCoreBasicBlock(stage2MainBasicBlock_); // stage2主核的折叠点索引
    tilingData.cPerGStage2.set_stage2TailCoreBasicBlock(stage2TailBasicBlock_); // stage2尾核的折叠点索引
    tilingData.cPerGStage2.set_stage2MainResultCacheId(stage2MainResultCacheId_); // stage2主核cache result索引
    tilingData.cPerGStage2.set_stage2TailResultCacheId(stage2TailResultCacheId_); // stage2尾核cache result索引

    tilingData.cPerGStage3.set_stage3PerCore(stage3PerCore_);   // stage3主核处理数据块数量
    tilingData.cPerGStage3.set_stage3TailCore(stage3TailCore_); // stage3尾核处理数据块数量
    tilingData.cPerGStage3.set_stage3Factor(stage3Factor_);     // stage3单次处理CperG数量
    tilingData.cPerGStage3.set_stage3HwAlign(stage3HwAlign_);   // stage3 HW轴对齐大小（UB行pitch）

    tilingData.raReduceCommon.set_stage4_mode(raReduce_.get_stage4_mode());         // stage4模式（1/2）
    tilingData.raReduceCommon.set_stage4_c_factor(raReduce_.get_stage4_c_factor()); // mode1: 单次UB处理的C数量
    tilingData.raReduceCommon.set_stage4_c_block_factor(raReduce_.get_stage4_c_block_factor()); // mode1: 主核C数量
    tilingData.raReduceCommon.set_stage4_c_tail_block_factor(
        raReduce_.get_stage4_c_tail_block_factor());                                  // mode1: 尾核C数量
    tilingData.raReduceCommon.set_stage4_core_used(raReduce_.get_stage4_core_used()); // stage4使用的核数
    tilingData.raReduceCommon.set_stage4_binary_add_quotient(
        raReduce_.get_stage4_binary_add_quotient()); // mode1: 二分折叠前半长度
    tilingData.raReduceCommon.set_stage4_binary_add_k(raReduce_.get_stage4_binary_add_k()); // mode1: 二分折叠层数
    tilingData.raReduceCommon.set_stage4_c_num_mode2_per_core(
        raReduce_.get_stage4_c_num_mode2_per_core()); // mode2: 预留
    tilingData.raReduceCommon.set_stage4_tail_c_num_mode2_per_core(
        raReduce_.get_stage4_tail_c_num_mode2_per_core());                                  // mode2: 预留
    tilingData.raReduceCommon.set_stage4_reduce_n_cnt(raReduce_.get_stage4_reduce_n_cnt()); // reduce的N数量
    tilingData.raReduceCommon.set_stage4_loop_cnt(raReduce_.get_stage4_loop_cnt());         // mode1: 预留
    tilingData.raReduceCommon.set_stage4_factor_n(raReduce_.get_stage4_factor_n());         // mode1: 预留
    tilingData.raReduceCommon.set_stage4_c_factor_mode2(
        raReduce_.get_stage4_c_factor_mode2()); // mode2: 单次UB处理C数量
    tilingData.raReduceCommon.set_stage4_c_loop_main_block(
        raReduce_.get_stage4_c_loop_main_block()); // mode2: 主核C满块数
    tilingData.raReduceCommon.set_stage4_c_tail_main_block(
        raReduce_.get_stage4_c_tail_main_block()); // mode2: 主核C尾块
    tilingData.raReduceCommon.set_stage4_c_loop_tail_block(
        raReduce_.get_stage4_c_loop_tail_block()); // mode2: 尾核C满块数
    tilingData.raReduceCommon.set_stage4_c_tail_tail_block(
        raReduce_.get_stage4_c_tail_tail_block());                                              // mode2: 尾核C尾块
    tilingData.raReduceCommon.set_stage4_n_factor_mode2(raReduce_.get_stage4_n_factor_mode2()); // mode2: 单次处理N数量
    tilingData.raReduceCommon.set_stage4_n_loop(raReduce_.get_stage4_n_loop());                 // mode2: 主块轮数
    tilingData.raReduceCommon.set_stage4_n_main_fold_count(raReduce_.get_stage4_n_main_fold_count()); // mode2: 折叠块数
    tilingData.raReduceCommon.set_stage4_n_tail(raReduce_.get_stage4_n_tail()); // mode2: N方向尾块
    tilingData.raReduceCommon.set_stage4_cache_buffer_count(
        raReduce_.get_stage4_cache_buffer_count()); // mode2: cache层数
    tilingData.raReduceCommon.set_stage4_result_cache_id(
        raReduce_.get_stage4_result_cache_id()); // mode2: cache result索引
}

void GroupNormGradSplitCPerGTiling::PrintTilingData()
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
    OP_LOGD(opName, "hwUbFullLoad:            %d.", hwUbFullLoad_);
    OP_LOGD(opName, "ngUbFullLoad:            %d.", ngUbFullLoad_);
    OP_LOGD(opName, "stage1UsedCoreNum:       %d.", stage1UsedCoreNum_);
    OP_LOGD(opName, "stage1PerCore:           %d.", stage1PerCore_);
    OP_LOGD(opName, "stage1TailCore:          %d.", stage1TailCore_);
    OP_LOGD(opName, "stage1Factor:            %d.", stage1Factor_);
    OP_LOGD(opName, "stage1HwAlign:           %d.", stage1HwAlign_);
    OP_LOGD(opName, "stage1BinaryAddQuotient: %d.", tilingData.cPerGStage1.get_stage1BinaryAddQuotient());
    OP_LOGD(opName, "stage1BinaryAddK:        %d.", tilingData.cPerGStage1.get_stage1BinaryAddK());
    OP_LOGD(opName, "stage1BinaryAddLastNum:  %d.", tilingData.cPerGStage1.get_stage1BinaryAddLastNum());
    OP_LOGD(opName, "stage1BinaryFoldSize:    %d.", tilingData.cPerGStage1.get_stage1BinaryFoldSize());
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
    OP_LOGD(opName, "stage4Mode:              %d.", stage4Mode_);
    OP_LOGD(opName, "stage4CoreUsed:          %d.", stage4CoreUsed_);
    OP_LOGD(opName, "workSpaceSize:           %ld.", workSpaceSize_);
}

// 注册 split_c_per_g 模板 tiling（优先级150：empty=100优先，mix=200兜底）
REGISTER_TILING_TEMPLATE("GroupNormGrad", GroupNormGradSplitCPerGTiling, 150);
} // namespace optiling
