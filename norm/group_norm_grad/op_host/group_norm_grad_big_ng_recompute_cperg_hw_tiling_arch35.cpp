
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
 * \file group_norm_grad_big_ng_recompute_cperg_hw_tiling_arch35.cpp
 * \brief bigNG重计算模板（BigNGRecomputeCpergHW）tiling（优先级300）：NG分核、单核完整持有
 * 各组CperG、HW/CperG分块重计算。独立模板实现（与small_hw/big_hw完全隔开：不共用基类/
 * tilingdata，用户决策后续再考虑收敛优化），相同静态函数复用group_norm_grad_tiling_common.h
 * 公共件，stage4复用ra_reduce_common；路由前置条件由mix模板让位（mix IsCapable在
 * CperG>BIG_NG_CPERG_MIN且g_full_load不可行时返回false，g_full_load可行时mix mode0单遍更优
 * 不让位）；stage1整体复用big_hw的HW分块方案，stage2/stage3为NG分核新设计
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
constexpr uint16_t FLOAT16_DTYPE_BYTES = 2;
// stage2 factor搜索上界（2的幂），与家族stage2一致
constexpr int64_t STAGE2_FACTOR_MAX = 2048;
// stage2 分块行对齐粒度（元素），同时满足fp32(8)与b16(16)的32B对齐
constexpr int64_t STAGE2_ROW_ALIGN = 16;
constexpr uint32_t UB_RESERVE_SIZE = 1024;
constexpr uint32_t SMALL_UB_COPIES_3 = 3; // x/dy/dx三份
// DataCopyPad的blockCount上限（多行一次搬运时行数不可超过该值，tiling侧钳制）
constexpr int64_t MAX_BLOCK_COUNT = 4095;
// stage1/stage3的HW分块长度上限（元素）：与big_hw一致，约束单次搬入的HW分块行宽
constexpr int64_t SPLIT_C_PER_G_HW_FACTOR_MAX = 2048;
// workspace段数：NC中间数据wsDs/wsDb/wsDgamma三段，sum1/sum2两行
constexpr int64_t WS_NC_BUF_COUNT = 3;
constexpr int64_t WS_SUM_BUF_COUNT = 2;
constexpr int64_t CONST_ONE = 1;
constexpr int64_t CONST_TWO = 2;
constexpr int64_t CONST_FOUR = 4;
constexpr int64_t CONST_SIXTY_THREE = 63;
constexpr int64_t CONST_SIXTY_FOUR = 64;
} // namespace

// bigNG重计算模板 tiling（优先级300，tilingKey 621~625）：NG分核、单核完整持有各组CperG、
// HW/CperG分块重计算。与small_hw/big_hw模板完全独立（不共用基类/tilingdata，用户决策后续再
// 考虑收敛优化）：相同静态函数复用group_norm_grad_tiling_common.h公共件，stage4复用
// ra_reduce_common公共件，其余逻辑独立实现。
// 覆盖范围：CperG>BIG_NG_CPERG_MIN(8000)（mix同条件让位，g_full_load可行时mix mode0单遍更优
// 不让位本模板不会被路由到）；NG不设门限（NG<=核数的同形状场景由small_hw(150)/big_hw(160)
// 先行接管，本模板实际承接NG>核数场景并兜底small/big PARAM_INVALID漏网）；支持任意超大
// CperG/HW（stage1/stage3按HwFactor分块、stage2组内按factor分块）
// 计算划分4个stage：stage1 reduce HW得ds/db（NC分核、HW分块主/折叠块+UpdataCache二分树，
//           整体复用big_hw方案）；stage2 NC reduce成NG（sum1/sum2）+ dgamma中间量（NG分核，
//           单核完整持有各组CperG，组内factor分块=轮复用主/折叠+UpdataCache机构，无partial GM、
//           无跨核reduce）；stage3 计算dx（NG分核、组内CperG/HW分块嵌套循环，无tile序号解码
//           定位）；stage4 NC reduce成C（复用ra_reduce_common）
class GroupNormGradBigNGRecomputeCpergHwTiling : public GroupNormGradTilingBase {
public:
    explicit GroupNormGradBigNGRecomputeCpergHwTiling(gert::TilingContext* context) : GroupNormGradTilingBase(context)
    {}

protected:
    // 1、获取INPUT/OUTPUT/ATTR信息（含HxW/require开关解析与dtype合法性校验）
    ge::graphStatus GetShapeAttrsInfo() override;
    // 3、模板能力自判（门限：CperG>BIG_NG_CPERG_MIN，mix同条件让位）
    bool IsCapable() override;
    // 4、计算数据切分TilingData（4个stage；不可行GRAPH_PARAM_INVALID透传给注册路由）
    ge::graphStatus DoOpTiling() override;
    // 6、计算TilingKey（620 + dtype组合后缀）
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
    // 按精确分配口径计算stage1单NC块（factor行）的UB占用量（字节），与big_hw一致
    int64_t Stage1FactorUbBytes(const int64_t factor, const int64_t chunkAlign, const int64_t tTypeBytes,
                                const int64_t cacheBufferCount, const int64_t binaryFoldSize) const;
    // stage2组内factor分块的UB可行性校验（ds/db/dgammaOut/partial/fold/cache/gamma/sum行）
    bool Stage2FactorFeasible(const int64_t factor) const;
    void SetTilingData();
    void PrintTilingData();

private:
    const char* opName = "GroupNormGrad";
    GroupNormGradBigNGRecomputeCpergHwTilingData tilingData;
    // shape派生量
    int64_t NxG_ = 0;
    int64_t NxC_ = 0;
    // stage1（NC分核与HW分块切分量，与big_hw一致）
    uint32_t stage1UsedCoreNum_ = 0;
    uint32_t stage1PerCore_ = 0;
    uint32_t stage1TailCore_ = 0; // 尾核处理的NC数量
    uint32_t stage1Factor_ = 0;
    uint32_t stage1HwAlign_ = 0;           // HW分块行pitch（UB行首对齐）
    int64_t stage1HwFactor_ = 0;           // HW轴分块长度（元素）
    int64_t stage1BasicBlock_ = 0;         // 主块轮数（二分树）
    int64_t stage1CacheBufferCount_ = 0;   // UpdataCache二分树cache层数
    int64_t stage1ResultCacheId_ = 0;      // 二分树最终结果所在cache层
    int64_t stage1BinaryTailQuotient_ = 0; // 尾块二分折叠前半段长度
    uint32_t stage1BinaryTailK_ = 0;       // 尾块二分折叠层数
    uint32_t stage1BinaryTailLastNum_ = 0; // 尾块二分折叠最终尾段长度
    // stage2（NG分核与组内CperG分块切分量）
    uint32_t stage2UsedCoreNum_ = 0;
    uint32_t stage2GroupsPerCore_ = 0;   // 主核处理NG组数
    uint32_t stage2GroupsTailCore_ = 0;  // 尾核处理NG组数
    uint32_t stage2Factor_ = 0;          // 组内CperG分块长度（元素）
    uint32_t stage2FactorAlign_ = 0;     // 分块行pitch（元素，32B对齐）
    int64_t stage2BasicBlock_ = 0;       // 组内主块轮数（二分树）
    int64_t stage2CacheBufferCount_ = 0; // 组内UpdataCache二分树cache层数
    int64_t stage2ResultCacheId_ = 0;    // 组内二分树最终结果所在cache层
    // stage3（NG分核与组内CperG/HW分块切分量）
    uint32_t stage3UsedCoreNum_ = 0;
    uint32_t stage3GroupsPerCore_ = 0;  // 主核处理NG组数
    uint32_t stage3GroupsTailCore_ = 0; // 尾核处理NG组数
    uint32_t stage3Factor_ = 0;         // 组内CperG分块长度（元素）
    uint32_t stage3HwAlign_ = 0;        // HW分块行pitch（UB行首对齐）
    int64_t stage3HwFactor_ = 0;        // HW轴分块长度（元素）
    // stage4（ra_reduce_common）
    ra_reduce_common raReduce_;
    uint32_t stage4CoreUsed_ = 0;
    uint32_t stage4Mode_ = 1;
    // workspace（float元素数）
    int64_t workSpaceSize_ = 0;
    uint32_t modeKey_ = 620;
};

ge::graphStatus GroupNormGradBigNGRecomputeCpergHwTiling::GetShapeAttrsInfo()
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

    // dtype合法性（与small_hw/big_hw一致）：GetTypeSize对非法dtype已输出详细错误日志，
    // 受支持dtype集合各regbase模板一致（float32/float16/bfloat16），直接失败
    OP_TILING_CHECK(
        GetTypeSize(context_, commonParams.tTypeStr) == 0 || GetTypeSize(context_, commonParams.uTypeStr) == 0,
        OP_LOGE(context_->GetNodeName(), "big_ng_recompute dtype not supported."), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

bool GroupNormGradBigNGRecomputeCpergHwTiling::IsCapable()
{
    // 平台信息 sanity（compile info异常时不可用）
    if (commonParams.ubSizePlatForm == 0 || commonParams.coreNum == 0 || commonParams.blockSize == 0 ||
        commonParams.vectorLen == 0) {
        return false;
    }

    // 门限：CperG>BIG_NG_CPERG_MIN（mix同条件让位——g_full_load不可行时mix返回false落本模板；
    // g_full_load可行时mix mode0单遍更优不让位，本模板不会被路由到）。NG不设门限：NG<=核数的
    // 同形状场景由small_hw(150)/big_hw(160)先行接管，本模板实际承接NG>核数场景，并兜底
    // small/big PARAM_INVALID漏网的任意NG场景
    return commonParams.CPerG > BIG_NG_CPERG_MIN;
}

ge::graphStatus GroupNormGradBigNGRecomputeCpergHwTiling::DoOpTiling()
{
    // 各stage分块预算不可行时GRAPH_PARAM_INVALID透传给注册路由（本模板优先级300为最末，
    // 之后无兜底模板；HwFactor/factor上限内单行分块必然可载，此处为兜底）
    ge::graphStatus status = Stage1Tiling();
    OP_TILING_CHECK(status != ge::GRAPH_SUCCESS,
                    OP_LOGI(context_->GetNodeName(), "big_ng_recompute stage1 tiling status %d", status),
                    return status);
    OP_TILING_CHECK(Stage2Tiling() != ge::GRAPH_SUCCESS,
                    OP_LOGI(context_->GetNodeName(), "big_ng_recompute stage2 not capable"),
                    return ge::GRAPH_PARAM_INVALID);
    status = Stage3Tiling();
    OP_TILING_CHECK(status != ge::GRAPH_SUCCESS,
                    OP_LOGI(context_->GetNodeName(), "big_ng_recompute stage3 tiling status %d", status),
                    return status);
    OP_TILING_CHECK(Stage4Tiling() != ge::GRAPH_SUCCESS,
                    OP_LOGI(context_->GetNodeName(), "big_ng_recompute stage4 not capable"),
                    return ge::GRAPH_PARAM_INVALID);
    return ge::GRAPH_SUCCESS;
}

uint64_t GroupNormGradBigNGRecomputeCpergHwTiling::GetTilingKey() const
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
    OP_LOGD(opName, "big_ng_recompute tilingKey = %lld.", tilingKey);
    return tilingKey;
}

ge::graphStatus GroupNormGradBigNGRecomputeCpergHwTiling::GetWorkspaceSize()
{
    // wsDs[NC] | wsDb[NC] | wsDgamma[NC] | sum1[NG] | sum2[NG]（单位：float）
    // 对比small/big：无partial段（单核完整持有一个CperG，无跨核同步），sum为[NG]两行
    workSpaceSize_ = WS_NC_BUF_COUNT * NxC_ + WS_SUM_BUF_COUNT * NxG_;
    auto workspaces = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, workspaces);
    size_t usrWorkspaceSize = static_cast<size_t>(workSpaceSize_) * FLOAT_DTYPE_BYTES;
    workspaces[0] = commonParams.sysWorkspaceSize + usrWorkspaceSize;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GroupNormGradBigNGRecomputeCpergHwTiling::PostTiling()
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

// stage1：NC分核、HW分块（整体复用big_hw方案，逐公式一致）
int64_t GroupNormGradBigNGRecomputeCpergHwTiling::Stage1FactorUbBytes(const int64_t factor, const int64_t chunkAlign,
                                                                      const int64_t tTypeBytes,
                                                                      const int64_t cacheBufferCount,
                                                                      const int64_t binaryFoldSize) const
{
    constexpr int64_t PARTIAL_BUF_COUNT = 4; // ds/db主块partial + ds/db折叠块partial
    constexpr int64_t OUT_BUF_COUNT = 4;     // ds/db搬出Que（双buffer）
    constexpr int64_t CACHE_BUF_COUNT = 2;   // ds/db二分树cache
    int64_t rowsAlign = Ops::Base::CeilAlign(factor, static_cast<int64_t>(commonParams.blockSize / FLOAT_DTYPE_BYTES));
    int64_t chunkBytes = CONST_FOUR * factor * chunkAlign * tTypeBytes;
    int64_t rowBytes = (PARTIAL_BUF_COUNT + OUT_BUF_COUNT + CACHE_BUF_COUNT * cacheBufferCount) * rowsAlign *
                       FLOAT_DTYPE_BYTES;
    return chunkBytes + rowBytes + binaryFoldSize + UB_RESERVE_SIZE;
}

ge::graphStatus GroupNormGradBigNGRecomputeCpergHwTiling::Stage1Tiling()
{
    int64_t nc = NxC_;
    int64_t coreNum = static_cast<int64_t>(commonParams.coreNum);
    int64_t ubSize = static_cast<int64_t>(commonParams.ubSizePlatForm);
    int64_t tTypeBytes = GetTypeSize(context_, commonParams.tTypeStr);
    OP_TILING_CHECK(tTypeBytes == 0, OP_LOGE(context_->GetNodeName(), "Calculated tTypeBytes is zero"),
                    return ge::GRAPH_FAILED);
    int64_t tPerBlock = commonParams.blockSize / tTypeBytes;

    // 分核：NC均分到各核，主核stage1PerCore个，尾核stage1TailCore个（单核处理其NC行的完整HW）
    stage1PerCore_ = static_cast<uint32_t>(Ops::Base::CeilDiv(nc, coreNum));
    stage1UsedCoreNum_ = static_cast<uint32_t>(Ops::Base::CeilDiv(nc, static_cast<int64_t>(stage1PerCore_)));
    stage1TailCore_ = static_cast<uint32_t>(nc - static_cast<int64_t>(stage1PerCore_) *
                                                     (static_cast<int64_t>(stage1UsedCoreNum_) - 1));

    // 公式：HW轴分块与行对齐（分块行首32B对齐，行宽=HwFactor而非整行HW）
    stage1HwFactor_ = std::min(commonParams.HxW, SPLIT_C_PER_G_HW_FACTOR_MAX);
    stage1HwAlign_ = static_cast<uint32_t>(Ops::Base::CeilAlign(stage1HwFactor_, tPerBlock));

    // 公式：HW分块内的二分折叠参数与临时空间（主块与整长折叠块共用HwFactor口径）
    int64_t binaryQuotient = 0;
    uint32_t binaryK = 0;
    uint32_t binaryLastNum = 0;
    CalBinaryParams(stage1HwFactor_, commonParams.vectorLen, binaryQuotient, binaryK, binaryLastNum);
    int64_t binaryFoldSize = CONST_TWO *
                             Ops::Base::CeilAlign(stage1HwFactor_ / CONST_TWO / CONST_TWO,
                                                  static_cast<int64_t>(commonParams.blockSize / FLOAT_DTYPE_BYTES)) *
                             FLOAT_DTYPE_BYTES;

    // 公式：尾块（HW%HwFactor）二分折叠参数（尾块<=VLen走Reg路径时参数不消费）
    int64_t hwTail = commonParams.HxW % stage1HwFactor_;
    CalBinaryParams(hwTail, commonParams.vectorLen, stage1BinaryTailQuotient_, stage1BinaryTailK_,
                    stage1BinaryTailLastNum_);

    // 公式：主块/折叠块轮数与UpdataCache二分树参数（完整HW按HwFactor切成rounds轮）
    int64_t rounds = Ops::Base::CeilDiv(commonParams.HxW, stage1HwFactor_);
    stage1BasicBlock_ = FindNearestPower2(rounds);
    stage1CacheBufferCount_ = (stage1BasicBlock_ != 0) ? CONST_SIXTY_FOUR - __builtin_clzl(stage1BasicBlock_) :
                                                         CONST_ONE;
    stage1ResultCacheId_ = (stage1BasicBlock_ != 0) ? GetCacheID(stage1BasicBlock_ - 1) : 0;

    // 切UB：每factor行的UB占用按精确分配口径推导factor上界，再自上而下校验，不可行则失败
    int64_t perFactorBytes = CONST_FOUR * stage1HwAlign_ * tTypeBytes +
                             (CONST_FOUR + CONST_FOUR + CONST_TWO * stage1CacheBufferCount_) * FLOAT_DTYPE_BYTES;
    int64_t factor = (ubSize - UB_RESERVE_SIZE - binaryFoldSize) / perFactorBytes;
    factor = std::min<int64_t>(factor, MAX_BLOCK_COUNT);
    while (factor > CONST_ONE &&
           Stage1FactorUbBytes(factor, stage1HwAlign_, tTypeBytes, stage1CacheBufferCount_, binaryFoldSize) > ubSize) {
        factor--;
    }
    if (Stage1FactorUbBytes(factor, stage1HwAlign_, tTypeBytes, stage1CacheBufferCount_, binaryFoldSize) > ubSize) {
        OP_LOGI(context_->GetNodeName(), "big_ng_recompute stage1 factor not feasible. HwFactor: %ld, HW: %ld",
                stage1HwFactor_, commonParams.HxW);
        return ge::GRAPH_PARAM_INVALID;
    }
    stage1Factor_ = static_cast<uint32_t>(factor);

    // 二分折叠参数直接落tilingdata（仅stage1内部使用）
    tilingData.cPerGStage1.set_stage1BinaryQuotient(static_cast<uint32_t>(binaryQuotient));
    tilingData.cPerGStage1.set_stage1BinaryK(binaryK);
    tilingData.cPerGStage1.set_stage1BinaryLastNum(binaryLastNum);
    tilingData.cPerGStage1.set_stage1BinaryTailQuotient(static_cast<uint32_t>(stage1BinaryTailQuotient_));
    tilingData.cPerGStage1.set_stage1BinaryTailK(stage1BinaryTailK_);
    tilingData.cPerGStage1.set_stage1BinaryTailLastNum(stage1BinaryTailLastNum_);
    tilingData.cPerGStage1.set_stage1BinaryFoldSize(static_cast<uint32_t>(binaryFoldSize));
    return ge::GRAPH_SUCCESS;
}

// stage2：NG分核（主核groupsPerCore组、尾核groupsTailCore组，单核按序处理各组完整CperG），
// 组内CperG按factor分块=轮（主/折叠配对+UpdataCache二分树，机构同stage1）
bool GroupNormGradBigNGRecomputeCpergHwTiling::Stage2FactorFeasible(const int64_t factor) const
{
    int64_t factorAlign = Ops::Base::CeilAlign(factor, STAGE2_ROW_ALIGN);
    uint32_t uTypeBytes = GetTypeSize(context_, commonParams.uTypeStr);
    // ds/db搬入Que（双buffer）+ ds/db主块partial + ds/db折叠块partial + gammaF32
    int64_t bytes = (CONST_TWO + CONST_TWO + CONST_TWO + CONST_ONE) * factorAlign * FLOAT_DTYPE_BYTES;
    if (commonParams.dgammaIsRequire) {
        // dgammaOut搬出Que（双buffer）
        bytes += CONST_TWO * factorAlign * FLOAT_DTYPE_BYTES;
    }
    if (commonParams.dxIsRequire) {
        // gamma搬入Que（双buffer，U类型）
        bytes += CONST_TWO * factorAlign * uTypeBytes;
        // ds/db二分树cache（层数随factor变化的轮数推导）
        int64_t rounds = Ops::Base::CeilDiv(commonParams.CPerG, factor);
        int64_t basicBlock = FindNearestPower2(rounds);
        int64_t cacheCount = (basicBlock != 0) ? CONST_SIXTY_FOUR - __builtin_clzl(basicBlock) : CONST_ONE;
        bytes += CONST_TWO * cacheCount * factorAlign * FLOAT_DTYPE_BYTES;
        // LastReduceSum折叠临时（按factorAlign冗余预算上界）
        bytes += factorAlign * FLOAT_DTYPE_BYTES;
        // sum1/sum2结果行[本核组数]
        bytes += CONST_TWO * static_cast<int64_t>(stage2GroupsPerCore_) * FLOAT_DTYPE_BYTES;
    }
    return bytes + UB_RESERVE_SIZE <= static_cast<int64_t>(commonParams.ubSizePlatForm);
}

ge::graphStatus GroupNormGradBigNGRecomputeCpergHwTiling::Stage2Tiling()
{
    int64_t ng = NxG_;
    int64_t coreNum = static_cast<int64_t>(commonParams.coreNum);

    // NG分核：组均分到各核（主核groupsPerCore组、尾核groupsTailCore组），单核按序处理各组
    // 完整CperG（各组CperG相同，主/尾核共用同一套组内切分参数）
    int64_t groupsPerCore = Ops::Base::CeilDiv(ng, coreNum);
    stage2GroupsPerCore_ = static_cast<uint32_t>(groupsPerCore);
    stage2UsedCoreNum_ = static_cast<uint32_t>(Ops::Base::CeilDiv(ng, groupsPerCore));
    stage2GroupsTailCore_ = static_cast<uint32_t>(ng - groupsPerCore * (static_cast<int64_t>(stage2UsedCoreNum_) - 1));

    // 切UB：2的幂递减找最大可行stage2Factor（组内CperG分块长度）
    int64_t cand = std::min(STAGE2_FACTOR_MAX, commonParams.CPerG);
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
        OP_LOGI(context_->GetNodeName(), "big_ng_recompute stage2 factor not feasible. CPerG: %ld, NG: %ld",
                commonParams.CPerG, ng);
        return ge::GRAPH_PARAM_INVALID;
    }

    // 公式：factor行对齐粒度（元素，32B对齐，同时满足fp32与b16）
    stage2FactorAlign_ = static_cast<uint32_t>(
        Ops::Base::CeilAlign(static_cast<int64_t>(stage2Factor_), STAGE2_ROW_ALIGN));

    // 公式：组内轮数与UpdataCache二分树参数（CperG按factor切成rounds轮，尾块必落折叠侧：
    // bb<rounds恒成立；各组CperG相同故主/尾核共用）
    int64_t rounds = Ops::Base::CeilDiv(commonParams.CPerG, static_cast<int64_t>(stage2Factor_));
    stage2BasicBlock_ = FindNearestPower2(rounds);
    stage2CacheBufferCount_ = (stage2BasicBlock_ != 0) ? CONST_SIXTY_FOUR - __builtin_clzl(stage2BasicBlock_) :
                                                         CONST_ONE;
    stage2ResultCacheId_ = (stage2BasicBlock_ != 0) ? GetCacheID(stage2BasicBlock_ - 1) : 0;
    return ge::GRAPH_SUCCESS;
}

// stage3：NG分核（同stage2的组均分）、组内CperG按factor分块 + 块内HW方向内循环分块
ge::graphStatus GroupNormGradBigNGRecomputeCpergHwTiling::Stage3Tiling()
{
    int64_t coreNum = static_cast<int64_t>(commonParams.coreNum);
    int64_t ubSize = static_cast<int64_t>(commonParams.ubSizePlatForm);
    int64_t tTypeBytes = GetTypeSize(context_, commonParams.tTypeStr);
    int64_t uTypeBytes = GetTypeSize(context_, commonParams.uTypeStr);
    OP_TILING_CHECK(tTypeBytes == 0 || uTypeBytes == 0,
                    OP_LOGE(context_->GetNodeName(), "Calculated dtype bytes is zero"), return ge::GRAPH_FAILED);
    int64_t tPerBlock = commonParams.blockSize / tTypeBytes;

    // 公式：HW轴分块与行对齐（同big_hw stage3：数据块内HW方向内循环，同一数据块各HW分块共享
    // gamma与sum1/sum2派生标量，只有最内层搬运/计算按分块进行）
    stage3HwFactor_ = std::min(commonParams.HxW, SPLIT_C_PER_G_HW_FACTOR_MAX);
    stage3HwAlign_ = static_cast<uint32_t>(Ops::Base::CeilAlign(stage3HwFactor_, tPerBlock));

    // 切UB：每factor行（C方向）的UB占用公式与big_hw stage3一致：
    // UseUB = 6*hwAlign*tBytes + uBytes + fp32（dy/x/dx双buffer共6行 + gamma两份）
    int64_t perFactorBytes = SMALL_UB_COPIES_3 * CONST_TWO * stage3HwAlign_ * tTypeBytes + uTypeBytes +
                             FLOAT_DTYPE_BYTES;
    int64_t factor = (ubSize - UB_RESERVE_SIZE) / perFactorBytes;
    factor = std::min<int64_t>(factor, MAX_BLOCK_COUNT);
    if (factor < CONST_ONE) {
        OP_LOGI(context_->GetNodeName(), "big_ng_recompute stage3 factor not feasible. HwFactor: %ld, HW: %ld",
                stage3HwFactor_, commonParams.HxW);
        return ge::GRAPH_PARAM_INVALID;
    }
    stage3Factor_ = static_cast<uint32_t>(factor);

    // NG分核（同stage2的组均分：单核按序处理其各组，直接嵌套循环无tile序号解码定位）
    int64_t groupsPerCore = Ops::Base::CeilDiv(NxG_, coreNum);
    stage3GroupsPerCore_ = static_cast<uint32_t>(groupsPerCore);
    stage3UsedCoreNum_ = static_cast<uint32_t>(Ops::Base::CeilDiv(NxG_, groupsPerCore));
    stage3GroupsTailCore_ = static_cast<uint32_t>(NxG_ -
                                                  groupsPerCore * (static_cast<int64_t>(stage3UsedCoreNum_) - 1));
    return ge::GRAPH_SUCCESS;
}

// stage4：NC reduce成C，复用ra_reduce_common（mode1不可行时落mode2，非本mode字段置0）
ge::graphStatus GroupNormGradBigNGRecomputeCpergHwTiling::Stage4Tiling()
{
    RaReduceCommonParam raParam;
    raParam.c = commonParams.C;                                      // 输出C总长（workspace行宽）
    raParam.reduceNCnt = commonParams.N;                             // reduce的N数量（workspace行数）
    raParam.elemSize = GetTypeSize(context_, commonParams.uTypeStr); // 输出dtype字节数
    // 本部分被允许使用的UB预算：与small/big一致（对半分再双buffer，块对齐）
    raParam.ubAllowedSize = static_cast<uint32_t>(
        (static_cast<int64_t>(commonParams.ubSizePlatForm) / 2 / 2 / commonParams.blockSize) * commonParams.blockSize);
    raParam.coreNum = commonParams.coreNum;     // 可用核数
    raParam.blockSize = commonParams.blockSize; // UB搬运对齐块大小
    OP_TILING_CHECK(NCreduceTiling(raParam, raReduce_) != ge::GRAPH_SUCCESS,
                    OP_LOGI(context_->GetNodeName(), "big_ng_recompute stage4 not capable"),
                    return ge::GRAPH_PARAM_INVALID);
    stage4CoreUsed_ = raReduce_.get_coreNum();
    stage4Mode_ = raReduce_.get_ReduceMode();
    return ge::GRAPH_SUCCESS;
}

void GroupNormGradBigNGRecomputeCpergHwTiling::SetTilingData()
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

    tilingData.cPerGStage1.set_stage1PerCore(stage1PerCore_);                          // stage1主核处理NC数量
    tilingData.cPerGStage1.set_stage1TailCore(stage1TailCore_);                        // stage1尾核处理NC数量
    tilingData.cPerGStage1.set_stage1Factor(stage1Factor_);                            // stage1单次处理NC数量
    tilingData.cPerGStage1.set_stage1HwFactor(static_cast<uint32_t>(stage1HwFactor_)); // HW轴分块长度
    tilingData.cPerGStage1.set_stage1HwAlign(stage1HwAlign_); // HW分块行pitch（UB行对齐）
    tilingData.cPerGStage1.set_stage1BasicBlock(static_cast<uint32_t>(stage1BasicBlock_)); // 主块轮数
    tilingData.cPerGStage1.set_stage1CacheBufferCount(
        static_cast<uint32_t>(stage1CacheBufferCount_));                                         // 二分树cache层数
    tilingData.cPerGStage1.set_stage1ResultCacheId(static_cast<uint32_t>(stage1ResultCacheId_)); // 结果cache层

    tilingData.cPerGStage2.set_stage2GroupsPerCore(stage2GroupsPerCore_);   // stage2主核处理NG组数
    tilingData.cPerGStage2.set_stage2GroupsTailCore(stage2GroupsTailCore_); // stage2尾核处理NG组数
    tilingData.cPerGStage2.set_stage2Factor(stage2Factor_);                 // 组内CperG分块长度
    tilingData.cPerGStage2.set_stage2FactorAlign(stage2FactorAlign_);       // 分块行对齐（32B对齐）
    tilingData.cPerGStage2.set_stage2BasicBlock(static_cast<uint32_t>(stage2BasicBlock_)); // 组内主块轮数
    tilingData.cPerGStage2.set_stage2CacheBufferCount(
        static_cast<uint32_t>(stage2CacheBufferCount_)); // 组内二分树cache层数
    tilingData.cPerGStage2.set_stage2ResultCacheId(static_cast<uint32_t>(stage2ResultCacheId_)); // 结果cache层

    tilingData.cPerGStage3.set_stage3GroupsPerCore(stage3GroupsPerCore_);              // stage3主核处理NG组数
    tilingData.cPerGStage3.set_stage3GroupsTailCore(stage3GroupsTailCore_);            // stage3尾核处理NG组数
    tilingData.cPerGStage3.set_stage3Factor(stage3Factor_);                            // 组内CperG分块长度
    tilingData.cPerGStage3.set_stage3HwFactor(static_cast<uint32_t>(stage3HwFactor_)); // HW轴分块长度
    tilingData.cPerGStage3.set_stage3HwAlign(stage3HwAlign_);                          // HW分块行pitch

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

void GroupNormGradBigNGRecomputeCpergHwTiling::PrintTilingData()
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
    OP_LOGD(opName, "stage1HwFactor:          %ld.", stage1HwFactor_);
    OP_LOGD(opName, "stage1HwAlign:           %d.", stage1HwAlign_);
    OP_LOGD(opName, "stage1BasicBlock:        %ld.", stage1BasicBlock_);
    OP_LOGD(opName, "stage1CacheBufferCount:  %ld.", stage1CacheBufferCount_);
    OP_LOGD(opName, "stage1ResultCacheId:     %ld.", stage1ResultCacheId_);
    OP_LOGD(opName, "stage1BinaryQuotient:    %d.", tilingData.cPerGStage1.get_stage1BinaryQuotient());
    OP_LOGD(opName, "stage1BinaryK:           %d.", tilingData.cPerGStage1.get_stage1BinaryK());
    OP_LOGD(opName, "stage1BinaryLastNum:     %d.", tilingData.cPerGStage1.get_stage1BinaryLastNum());
    OP_LOGD(opName, "stage1BinaryTailQuotient:%d.", tilingData.cPerGStage1.get_stage1BinaryTailQuotient());
    OP_LOGD(opName, "stage1BinaryTailK:       %d.", tilingData.cPerGStage1.get_stage1BinaryTailK());
    OP_LOGD(opName, "stage1BinaryTailLastNum: %d.", tilingData.cPerGStage1.get_stage1BinaryTailLastNum());
    OP_LOGD(opName, "stage1BinaryFoldSize:    %d.", tilingData.cPerGStage1.get_stage1BinaryFoldSize());
    OP_LOGD(opName, "stage2UsedCoreNum:       %d.", stage2UsedCoreNum_);
    OP_LOGD(opName, "stage2GroupsPerCore:     %d.", stage2GroupsPerCore_);
    OP_LOGD(opName, "stage2GroupsTailCore:    %d.", stage2GroupsTailCore_);
    OP_LOGD(opName, "stage2Factor:            %d.", stage2Factor_);
    OP_LOGD(opName, "stage2FactorAlign:       %d.", stage2FactorAlign_);
    OP_LOGD(opName, "stage2BasicBlock:        %ld.", stage2BasicBlock_);
    OP_LOGD(opName, "stage2CacheBufferCount:  %ld.", stage2CacheBufferCount_);
    OP_LOGD(opName, "stage2ResultCacheId:     %ld.", stage2ResultCacheId_);
    OP_LOGD(opName, "stage3UsedCoreNum:       %d.", stage3UsedCoreNum_);
    OP_LOGD(opName, "stage3GroupsPerCore:     %d.", stage3GroupsPerCore_);
    OP_LOGD(opName, "stage3GroupsTailCore:    %d.", stage3GroupsTailCore_);
    OP_LOGD(opName, "stage3Factor:            %d.", stage3Factor_);
    OP_LOGD(opName, "stage3HwFactor:          %ld.", stage3HwFactor_);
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
// 注册 bigNG重计算模板 tiling（优先级300：mix(200)在CperG>BIG_NG_CPERG_MIN且g_full_load
// 不可行时让位，small_hw=150/big_hw=160优先，本模板为其让位域的承接者）
REGISTER_TILING_TEMPLATE("GroupNormGrad", GroupNormGradBigNGRecomputeCpergHwTiling, 300);
} // namespace optiling
