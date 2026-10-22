
/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
/* !
 * \file group_norm_grad_split_cperg_small_hw_tiling_arch35.cpp
 * \brief split_cperg small_hw 模板 tiling（优先级150）：NG全载、CperG分核、HW全载。
 * 独立模板实现（与big_hw完全隔开：不共用基类/tilingdata，用户决策后续再考虑收敛优化），
 * 相同静态函数复用group_norm_grad_tiling_common.h公共件；stage4复用ra_reduce_common
 */

#include "group_norm_grad_tiling.h"
#include "op_host/tiling_templates_registry.h"

namespace optiling {
// split_cperg small_hw 模板 tiling（优先级150，tilingKey 601~605）：NG全载、CperG分核、
// HW全载（HW<=SPLIT_C_PER_G_HW_MAX）的独立多核模板，与big_hw模板完全独立（不共用基类/tilingdata，
// 相同静态函数在group_norm_grad_tiling_common.h公共件中复用）
// 覆盖范围：NG<=核数（否则CperG分核无意义，走mix模板）；g_full_load不可行（可行则让位mix）；
//           HW<=SPLIT_C_PER_G_HW_MAX（可调节参数：可行性+性能边界）；支持任意超大CperG
//           （stage2/stage3按factor分块循环）；NG全载与stage4可行性由Stage2Tiling/Stage4Tiling
//           精确校验，不允许则GRAPH_PARAM_INVALID落mix
// 计算划分4个stage：stage1 reduce HW得ds/db；stage2 NC reduce成NG + dgamma中间量；
//                   stage3 计算dx；stage4 NC reduce成C（复用ra_reduce_common）
class GroupNormGradSplitCPerGSmallHwTiling : public GroupNormGradTilingBase {
public:
    explicit GroupNormGradSplitCPerGSmallHwTiling(gert::TilingContext* context) : GroupNormGradTilingBase(context) {}

protected:
    // 1、获取INPUT/OUTPUT/ATTR信息（含HxW/require开关解析与dtype合法性校验）
    ge::graphStatus GetShapeAttrsInfo() override;
    // 3、模板能力自判（门限：NG<=核数 && g_full_load不可行 && HW<=可调上限）
    bool IsCapable() override;
    // 4、计算数据切分TilingData（4个stage）
    ge::graphStatus DoOpTiling() override;
    // 6、计算TilingKey（600 + dtype组合后缀）
    uint64_t GetTilingKey() const override;
    // 7、计算Workspace大小
    ge::graphStatus GetWorkspaceSize() override;
    // 8、保存Tiling数据
    ge::graphStatus PostTiling() override;

private:
    // GetTypeSize/FindNearestPower2/GetCacheID/CalBinaryParams为公共静态函数，
    // 收敛在group_norm_grad_tiling_common.h
    ge::graphStatus Stage1Tiling();
    ge::graphStatus Stage2Tiling();
    ge::graphStatus Stage3Tiling();
    ge::graphStatus Stage4Tiling();
    // g_full_load可行性估算（与mix模板逐项一致，>=1即让位mix）
    int64_t GFullLoadUbCapGNum() const;
    bool Stage2FactorFeasible(const int64_t factor) const;
    void SetTilingData();
    void PrintTilingData();

private:
    const char* opName = "GroupNormGrad";
    GroupNormGradSplitCPerGTilingData tilingData;
    // shape派生量
    int64_t NxG_ = 0;
    int64_t NxC_ = 0;
    // stage1
    uint32_t stage1UsedCoreNum_ = 0;
    uint32_t stage1PerCore_ = 0;
    uint32_t stage1TailCore_ = 0; // 尾核处理的NC数量
    uint32_t stage1Factor_ = 0;
    uint32_t stage1HwAlign_ = 0;
    // stage2
    uint32_t stage2UsedCoreNum_ = 0;
    uint32_t stage2PerCore_ = 0;
    uint32_t stage2TailCore_ = 0; // 尾核处理的CperG数量
    uint32_t stage2Factor_ = 0;
    uint32_t stage2FactorAlign_ = 0; // factor行pitch（元素，32B对齐）
    uint32_t stage2NGAlign_ = 0;
    uint32_t stage2CacheBufferCount_ = 0;
    uint32_t stage2MainBasicBlock_ = 0;
    uint32_t stage2TailBasicBlock_ = 0;
    uint32_t stage2MainResultCacheId_ = 0;
    uint32_t stage2TailResultCacheId_ = 0;
    // stage3
    uint32_t stage3UsedCoreNum_ = 0;
    uint32_t stage3PerCore_ = 0;
    uint32_t stage3TailCore_ = 0; // 尾核处理的数据块数量
    uint32_t stage3Factor_ = 0;
    uint32_t stage3HwAlign_ = 0;
    // stage4（ra_reduce_common）
    ra_reduce_common raReduce_;
    uint32_t stage4CoreUsed_ = 0;
    uint32_t stage4Mode_ = 1;
    // workspace（float元素数）
    int64_t workSpaceSize_ = 0;
    uint32_t modeKey_ = 600;
};

namespace {
constexpr uint16_t INPUT_IDX_DY = 0;
constexpr uint16_t DX_IS_REQUIRE_IDX = 2;
constexpr uint16_t DGAMMA_IS_REQUIRE_IDX = 3;
constexpr uint16_t DBETA_IS_REQUIRE_IDX = 4;
constexpr uint16_t DIM0 = 0;
constexpr uint16_t DIM1 = 1;
constexpr uint32_t FLOAT_DTYPE_BYTES = 4;
constexpr uint16_t FLOAT16_DTYPE_BYTES = 2;
// stage2 factor搜索上界（2的幂），参考LayerNormGradV3TransposeRegBaseTiling
constexpr int64_t STAGE2_FACTOR_MAX = 2048;
// stage2 [NG][factor]块行对齐粒度（元素），同时满足fp32(8)与b16(16)的32B对齐
constexpr int64_t STAGE2_ROW_ALIGN = 16;
// stage2 LastReduceSum折叠临时空间行宽上界（元素）
constexpr int64_t STAGE2_REDUCE_TMP_ALIGN = 32;
constexpr uint32_t UB_RESERVE_SIZE = 1024;
constexpr uint32_t SMALL_UB_COPIES_3 = 3; // x/dy/dx三份
constexpr uint32_t UB_COPIES_4 = 4;       // 输入双buffer×2
constexpr uint32_t STAGE2_BUF_COPIES = 8; // ds(3)+db(3)+dgammaOut(2)
// DataCopyPad的blockCount上限（多行一次搬运时行数不可超过该值，tiling侧钳制）
constexpr int64_t MAX_BLOCK_COUNT = 4095;
// workspace段数：NC中间数据wsDs/wsDb/wsDgamma三段，sum1/sum2两套
constexpr int64_t WS_NC_BUF_COUNT = 3;
constexpr int64_t WS_SUM_BUF_COUNT = 2;
constexpr int64_t CONST_ONE = 1;
constexpr int64_t CONST_TWO = 2;
constexpr int64_t CONST_SIXTY_THREE = 63;
constexpr int64_t CONST_SIXTY_FOUR = 64;
} // namespace

ge::graphStatus GroupNormGradSplitCPerGSmallHwTiling::GetShapeAttrsInfo()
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

    // dtype合法性（迁移自IsCapable门限1）：GetTypeSize对非法dtype已输出详细错误日志，
    // 受支持dtype集合各regbase模板一致（float32/float16/bfloat16），无需再路由其它模板，直接失败
    OP_TILING_CHECK(
        GetTypeSize(context_, commonParams.tTypeStr) == 0 || GetTypeSize(context_, commonParams.uTypeStr) == 0,
        OP_LOGE(context_->GetNodeName(), "split_c_per_g dtype not supported."), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

bool GroupNormGradSplitCPerGSmallHwTiling::IsCapable()
{
    // 平台信息 sanity（compile info异常时不可用）
    if (commonParams.ubSizePlatForm == 0 || commonParams.coreNum == 0 || commonParams.blockSize == 0 ||
        commonParams.vectorLen == 0) {
        return false;
    }

    // 门限1：NG最大尺寸（NG超过核数则CperG分核无意义，走mix模板；核数取compile info的block dim）
    if (NxG_ > static_cast<int64_t>(commonParams.coreNum)) {
        return false;
    }

    // 门限2：g_full_load让位mix（单核可完整持有CperG*HW即估算组数>=1时，mix的mode0更优）
    if (GFullLoadUbCapGNum() > 0) {
        return false;
    }

    // 门限3：HW全载上限（可调节参数SPLIT_C_PER_G_HW_MAX，与big_hw共用的路由边界常量，
    // 定义在tiling_common.h：超出走big_hw(160)的HW分块路径）；NG全载与stage4可行性不在此
    // 预判，分别由Stage2Tiling/Stage4Tiling精确校验，不允许则GRAPH_PARAM_INVALID落mix
    if (commonParams.HxW > SPLIT_C_PER_G_HW_MAX) {
        return false;
    }
    return true;
}

// g_full_load可行性估算：单核可完整载入的组数（>=1即g_full_load可行）。
// 与mix模板BlockTiling/UbTiling的reserveSpace与mode0UbCapGNum估算逐项一致（含NxG<=16与
// >16两分支的cgAllocSpace/cGtempSpace取值、DOUBLE_BUFFER对半、dy/x/dx三份+两组对齐块），
// 保证让位后mix必然命中MODE_0且UbTiling的reserve检查必然通过，不会路由过去后失败。
// reserveSpace超出UB时mix的UbTiling会硬失败，此时返回0（不让位，本模板按factor分块循环
// 处理CperG，支持任意超大CperG）
int64_t GroupNormGradSplitCPerGSmallHwTiling::GFullLoadUbCapGNum() const
{
    // 与mix模板一致的常量（GroupNormGradRegBaseMixTiling）
    constexpr int64_t MIX_SMALL_NG = 16;
    constexpr int64_t MIX_DOUBLE_BUFFER = 2;
    constexpr int64_t MIX_UB_COPIES_2 = 2; // rstd, mean
    constexpr int64_t MIX_UB_COPIES_3 = 3; // x, dy, dx
    constexpr int64_t MIX_UB_COPIES_4 = 4; // dbeta, dgamma, ds, gamma

    const int64_t cGFloatAlign = Ops::Base::CeilAlign(commonParams.CPerG,
                                                      static_cast<int64_t>(commonParams.blockSize / FLOAT_DTYPE_BYTES));
    const int64_t cGHalfAlign = Ops::Base::CeilAlign(
        commonParams.CPerG, static_cast<int64_t>(commonParams.blockSize / FLOAT16_DTYPE_BYTES));
    int64_t cgAllocSpace = 0;
    int64_t cGtempSpace = 0;
    if (NxG_ <= MIX_SMALL_NG) {
        cgAllocSpace = cGFloatAlign * FLOAT_DTYPE_BYTES * (MIX_UB_COPIES_4 + MIX_UB_COPIES_2);
        if (commonParams.uTypeStr == ge::DT_FLOAT16 || commonParams.uTypeStr == ge::DT_BF16) {
            cGtempSpace = cGHalfAlign * FLOAT16_DTYPE_BYTES; // tBufGamma
        }
    } else {
        cgAllocSpace = cGFloatAlign * FLOAT_DTYPE_BYTES * MIX_UB_COPIES_4;
        if (commonParams.uTypeStr == ge::DT_FLOAT16 || commonParams.uTypeStr == ge::DT_BF16) {
            cGtempSpace = cGHalfAlign * MIX_UB_COPIES_2 * FLOAT16_DTYPE_BYTES; // tBufGamma, tBufDbeta
        }
    }
    const int64_t reserveSpace = cgAllocSpace + cGtempSpace + MIX_UB_COPIES_2 * commonParams.blockSize;
    if (static_cast<int64_t>(commonParams.ubSizePlatForm) <= reserveSpace) {
        return 0;
    }
    const int64_t canUseUbSize = (static_cast<int64_t>(commonParams.ubSizePlatForm) - reserveSpace) / MIX_DOUBLE_BUFFER;
    const int64_t tTypeBytes = GetTypeSize(context_, commonParams.tTypeStr);
    const int64_t tAlignFactor = commonParams.blockSize / tTypeBytes;
    // 每组CeilAlign(CperG*HW)三份（dy/x/dx）+ 两组对齐块（mean/rstd）
    const int64_t mode0xDyDxSize = static_cast<int64_t>(
                                       Ops::Base::CeilAlign(commonParams.CPerG * commonParams.HxW, tAlignFactor)) *
                                   tTypeBytes * MIX_UB_COPIES_3;
    return canUseUbSize / (mode0xDyDxSize + commonParams.blockSize * MIX_UB_COPIES_2);
}

bool GroupNormGradSplitCPerGSmallHwTiling::Stage2FactorFeasible(const int64_t factor) const
{
    int64_t rowAlign = Ops::Base::CeilAlign(factor, STAGE2_ROW_ALIGN);
    int64_t ng = NxG_;
    int64_t ngAlign = stage2NGAlign_;
    uint32_t uTypeBytes = GetTypeSize(context_, commonParams.uTypeStr);
    // ds(3)+db(3)+dgammaOut(2)个[NG][rowAlign]fp32块
    int64_t bytes = STAGE2_BUF_COPIES * ng * rowAlign * FLOAT_DTYPE_BYTES;
    // gamma块 [G][rowAlign] U类型
    bytes += commonParams.G * rowAlign * uTypeBytes;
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

ge::graphStatus GroupNormGradSplitCPerGSmallHwTiling::Stage1Tiling()
{
    int64_t nc = NxC_;
    int64_t coreNum = static_cast<int64_t>(commonParams.coreNum);
    int64_t ubSize = static_cast<int64_t>(commonParams.ubSizePlatForm);
    int64_t tTypeBytes = GetTypeSize(context_, commonParams.tTypeStr);
    OP_TILING_CHECK(tTypeBytes == 0, OP_LOGE(context_->GetNodeName(), "Calculated tTypeBytes is zero"),
                    return ge::GRAPH_FAILED);
    int64_t tPerBlock = commonParams.blockSize / tTypeBytes;

    // 分核：NC均分到各核，主核stage1PerCore个，尾核stage1TailCore个
    stage1PerCore_ = static_cast<uint32_t>(Ops::Base::CeilDiv(nc, coreNum));
    stage1UsedCoreNum_ = static_cast<uint32_t>(Ops::Base::CeilDiv(nc, static_cast<int64_t>(stage1PerCore_)));
    stage1TailCore_ = static_cast<uint32_t>(nc - static_cast<int64_t>(stage1PerCore_) *
                                                     (static_cast<int64_t>(stage1UsedCoreNum_) - 1));

    // 公式：HW轴行对齐到32B（UB行首对齐）
    stage1HwAlign_ = static_cast<uint32_t>(Ops::Base::CeilAlign(commonParams.HxW, tPerBlock));

    // 公式：HW>VLen时二分折叠参数与临时空间（临时空间为2 x CeilAlign(HW/4, fp32块对齐)）
    int64_t binaryQuotient = 0;
    uint32_t binaryK = 0;
    uint32_t binaryLastNum = 0;
    CalBinaryParams(commonParams.HxW, commonParams.vectorLen, binaryQuotient, binaryK, binaryLastNum);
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
    tilingData.cPerGStage1.set_stage1BinaryQuotient(static_cast<uint32_t>(binaryQuotient));
    tilingData.cPerGStage1.set_stage1BinaryK(binaryK);
    tilingData.cPerGStage1.set_stage1BinaryLastNum(binaryLastNum);
    tilingData.cPerGStage1.set_stage1BinaryFoldSize(static_cast<uint32_t>(binaryFoldSize));
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GroupNormGradSplitCPerGSmallHwTiling::Stage2Tiling()
{
    int64_t cPerG = commonParams.CPerG;
    int64_t coreNum = static_cast<int64_t>(commonParams.coreNum);

    // 分核：CperG均分到各核（单核最少vectorLen个），主核stage2PerCore个，尾核stage2TailCore个
    int64_t perCore = std::max(Ops::Base::CeilDiv(cPerG, coreNum), static_cast<int64_t>(commonParams.vectorLen));
    stage2PerCore_ = static_cast<uint32_t>(perCore);
    stage2UsedCoreNum_ = static_cast<uint32_t>(Ops::Base::CeilDiv(cPerG, perCore));
    stage2TailCore_ = static_cast<uint32_t>(cPerG - perCore * (static_cast<int64_t>(stage2UsedCoreNum_) - 1));

    // 公式：NG对齐到fp32块32B（sum/cache/partial的行对齐，供workspace布局与Que buffer共用；
    // [NG][factor]数据块本身只对齐最后一维factor，NG维不额外对齐）
    stage2NGAlign_ = static_cast<uint32_t>(
        Ops::Base::CeilAlign(NxG_, static_cast<int64_t>(commonParams.blockSize / FLOAT_DTYPE_BYTES)));

    // 切UB：从2的幂递减找最大可行stage2Factor（factor行按16对齐保证b16行32B）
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

    // 校验：NG全载可行性收敛于此（从2的幂递减搜索精确factor，连最小factor都不可行则
    // NG全载失败，落回mix）模板
    if (stage2Factor_ == 0) {
        OP_LOGI(context_->GetNodeName(), "split_c_per_g stage2 factor not feasible, fall to mix. CPerG: %ld, NG: %ld",
                cPerG, NxG_);
        return ge::GRAPH_PARAM_INVALID;
    }

    // 公式：factor行对齐粒度（元素，32B对齐，同时满足fp32与b16）
    stage2FactorAlign_ = static_cast<uint32_t>(
        Ops::Base::CeilAlign(static_cast<int64_t>(stage2Factor_), STAGE2_ROW_ALIGN));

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

ge::graphStatus GroupNormGradSplitCPerGSmallHwTiling::Stage3Tiling()
{
    int64_t coreNum = static_cast<int64_t>(commonParams.coreNum);
    int64_t ubSize = static_cast<int64_t>(commonParams.ubSizePlatForm);
    int64_t tTypeBytes = GetTypeSize(context_, commonParams.tTypeStr);
    int64_t uTypeBytes = GetTypeSize(context_, commonParams.uTypeStr);
    OP_TILING_CHECK(tTypeBytes == 0 || uTypeBytes == 0,
                    OP_LOGE(context_->GetNodeName(), "Calculated dtype bytes is zero"), return ge::GRAPH_FAILED);
    int64_t tPerBlock = commonParams.blockSize / tTypeBytes;

    // 公式：HW轴行对齐到32B（UB行首对齐）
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

ge::graphStatus GroupNormGradSplitCPerGSmallHwTiling::Stage4Tiling()
{
    // stage4：NC reduce成C，复用ra_reduce_common（mode1不可行时落mode2，非本mode字段置0）
    RaReduceCommonParam raParam;
    raParam.c = commonParams.C;                                      // 输出C总长（workspace行宽）
    raParam.reduceNCnt = commonParams.N;                             // reduce的N数量（workspace行数）
    raParam.elemSize = GetTypeSize(context_, commonParams.uTypeStr); // 输出dtype字节数
    // 本部分被允许使用的UB预算：与原Stage2Tiling预留比例一致（对半分再双buffer，块对齐），
    // 由NCreduceTiling逐个计算mode1/mode2是否可行并按mode赋值
    raParam.ubAllowedSize = static_cast<uint32_t>(
        (static_cast<int64_t>(commonParams.ubSizePlatForm) / 2 / 2 / commonParams.blockSize) * commonParams.blockSize);
    raParam.coreNum = commonParams.coreNum;     // 可用核数
    raParam.blockSize = commonParams.blockSize; // UB搬运对齐块大小
    OP_TILING_CHECK(NCreduceTiling(raParam, raReduce_) != ge::GRAPH_SUCCESS,
                    OP_LOGI(context_->GetNodeName(), "split_c_per_g stage4 not capable, fall to mix"),
                    return ge::GRAPH_PARAM_INVALID);
    stage4CoreUsed_ = raReduce_.get_coreNum();
    stage4Mode_ = raReduce_.get_ReduceMode();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GroupNormGradSplitCPerGSmallHwTiling::DoOpTiling()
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

uint64_t GroupNormGradSplitCPerGSmallHwTiling::GetTilingKey() const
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

ge::graphStatus GroupNormGradSplitCPerGSmallHwTiling::GetWorkspaceSize()
{
    // wsDs[NC] | wsDb[NC] | wsDgamma[NC] | sum1Partial[used2*NGAlign] | sum2Partial[used2*NGAlign]
    // | c2[NGAlign] | c3[NGAlign]（单位：float；c2/c3由stage2第二阶段单核reduce后直接算好，
    // stage3各核完整搬运复用，替代原sum1/sum2行）
    int64_t nc = NxC_;
    workSpaceSize_ = WS_NC_BUF_COUNT * nc;
    workSpaceSize_ += WS_SUM_BUF_COUNT * static_cast<int64_t>(stage2UsedCoreNum_) * stage2NGAlign_;
    workSpaceSize_ += WS_SUM_BUF_COUNT * static_cast<int64_t>(stage2NGAlign_);
    auto workspaces = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, workspaces);
    size_t usrWorkspaceSize = static_cast<size_t>(workSpaceSize_) * FLOAT_DTYPE_BYTES;
    workspaces[0] = commonParams.sysWorkspaceSize + usrWorkspaceSize;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GroupNormGradSplitCPerGSmallHwTiling::PostTiling()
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

void GroupNormGradSplitCPerGSmallHwTiling::SetTilingData()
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
    tilingData.cPerGBase.set_NGAlign(stage2NGAlign_); // NG轴对齐大小（sum/cache行对齐）

    tilingData.cPerGStage1.set_stage1PerCore(stage1PerCore_);   // stage1主核处理NC数量
    tilingData.cPerGStage1.set_stage1TailCore(stage1TailCore_); // stage1尾核处理NC数量
    tilingData.cPerGStage1.set_stage1Factor(stage1Factor_);     // stage1单次处理NC数量
    tilingData.cPerGStage1.set_stage1HwAlign(stage1HwAlign_);   // stage1 HW轴对齐大小（UB行对齐）

    tilingData.cPerGStage2.set_stage2PerCore(stage2PerCore_);                   // stage2主核处理CperG数量
    tilingData.cPerGStage2.set_stage2TailCore(stage2TailCore_);                 // stage2尾核处理CperG数量
    tilingData.cPerGStage2.set_stage2Factor(stage2Factor_);                     // stage2单次处理CperG数量
    tilingData.cPerGStage2.set_stage2FactorAlign(stage2FactorAlign_);           // stage2 factor行对齐（32B对齐）
    tilingData.cPerGStage2.set_stage2CacheBufferCount(stage2CacheBufferCount_); // stage2使用的cache数量
    tilingData.cPerGStage2.set_stage2MainCoreBasicBlock(stage2MainBasicBlock_); // stage2主核的折叠点索引
    tilingData.cPerGStage2.set_stage2TailCoreBasicBlock(stage2TailBasicBlock_); // stage2尾核的折叠点索引
    tilingData.cPerGStage2.set_stage2MainResultCacheId(stage2MainResultCacheId_); // stage2主核cache result索引
    tilingData.cPerGStage2.set_stage2TailResultCacheId(stage2TailResultCacheId_); // stage2尾核cache result索引

    tilingData.cPerGStage3.set_stage3PerCore(stage3PerCore_);   // stage3主核处理数据块数量
    tilingData.cPerGStage3.set_stage3TailCore(stage3TailCore_); // stage3尾核处理数据块数量
    tilingData.cPerGStage3.set_stage3Factor(stage3Factor_);     // stage3单次处理CperG数量
    tilingData.cPerGStage3.set_stage3HwAlign(stage3HwAlign_);   // stage3 HW轴对齐大小（UB行对齐）

    tilingData.raReduceCommon.set_N(raReduce_.get_N());                                 // reduce的N数量
    tilingData.raReduceCommon.set_C(raReduce_.get_C());                                 // 输出C总长
    tilingData.raReduceCommon.set_CPerCore(raReduce_.get_CPerCore());                   // 主核C数量
    tilingData.raReduceCommon.set_CTailCore(raReduce_.get_CTailCore());                 // 尾核C数量
    tilingData.raReduceCommon.set_coreNum(raReduce_.get_coreNum());                     // 使用核数
    tilingData.raReduceCommon.set_CFactorAlign(raReduce_.get_CFactorAlign());           // 单次UB处理C数量
    tilingData.raReduceCommon.set_ReduceMode(raReduce_.get_ReduceMode());               // 模式（1/2）
    tilingData.raReduceCommon.set_binaryAddQuotient(raReduce_.get_binaryAddQuotient()); // mode1:折叠前半长度
    tilingData.raReduceCommon.set_binaryAddK(raReduce_.get_binaryAddK());               // mode1:折叠层数
    tilingData.raReduceCommon.set_BasicBlock(raReduce_.get_BasicBlock());               // mode2:主块轮数
    tilingData.raReduceCommon.set_ResultCacheId(raReduce_.get_ResultCacheId());         // mode2:cache result
    tilingData.raReduceCommon.set_NFactor(raReduce_.get_NFactor());                     // mode2:单次N轴切分
    tilingData.raReduceCommon.set_cacheBufferCount(raReduce_.get_cacheBufferCount());   // mode2:UpdataCache层数
}

void GroupNormGradSplitCPerGSmallHwTiling::PrintTilingData()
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
    OP_LOGD(opName, "stage1BinaryQuotient:    %d.", tilingData.cPerGStage1.get_stage1BinaryQuotient());
    OP_LOGD(opName, "stage1BinaryK:           %d.", tilingData.cPerGStage1.get_stage1BinaryK());
    OP_LOGD(opName, "stage1BinaryLastNum:     %d.", tilingData.cPerGStage1.get_stage1BinaryLastNum());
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
    OP_LOGD(opName, "stage4ReduceMode:        %d.", stage4Mode_);
    OP_LOGD(opName, "stage4N:                 %d.", raReduce_.get_N());
    OP_LOGD(opName, "stage4C:                 %d.", raReduce_.get_C());
    OP_LOGD(opName, "stage4CPerCore:          %d.", raReduce_.get_CPerCore());
    OP_LOGD(opName, "stage4CTailCore:         %d.", raReduce_.get_CTailCore());
    OP_LOGD(opName, "stage4CoreUsed:          %d.", stage4CoreUsed_);
    OP_LOGD(opName, "stage4CFactorAlign:      %d.", raReduce_.get_CFactorAlign());
    OP_LOGD(opName, "stage4BinaryQuotient:    %d.", raReduce_.get_binaryAddQuotient());
    OP_LOGD(opName, "stage4BinaryK:           %d.", raReduce_.get_binaryAddK());
    OP_LOGD(opName, "stage4BasicBlock:        %d.", raReduce_.get_BasicBlock());
    OP_LOGD(opName, "stage4ResultCacheId:     %d.", raReduce_.get_ResultCacheId());
    OP_LOGD(opName, "stage4NFactor:           %d.", raReduce_.get_NFactor());
    OP_LOGD(opName, "stage4CacheBufferCount:  %d.", raReduce_.get_cacheBufferCount());
    OP_LOGD(opName, "workSpaceSize:           %ld.", workSpaceSize_);
}

// 注册 split_cperg small_hw 模板 tiling（优先级150：empty=100优先，big_hw=160，mix=200兜底）
REGISTER_TILING_TEMPLATE("GroupNormGrad", GroupNormGradSplitCPerGSmallHwTiling, 150);
} // namespace optiling
