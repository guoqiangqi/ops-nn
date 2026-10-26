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
 * \brief bigNG重计算模板（BigNGRecomputeCpergHW）tiling（优先级120，tilingKey 621~625）：
 * NGLoop/NGCpgLoop分核重计算CperG/HW，承接全部计算shape（含split_cperg设计所覆盖的
 * CperG/HW/NG全域；empty=100空tensor兜底之后、mix=200之前）。独立模板实现（不与
 * mix/full_load系列共用tilingdata，私有持有全部静态公共件），stage4复用ra_reduce_common。
 * 变量命名与切分设计（与kernel侧逐字对齐）：
 *   stage1：NC分核（主核stage1NcPerCore/尾核stage1NcTailCore，本核stage1NcCurCore行按
 *           stage1NcFactor切成stage1NcBasicBlockCnt主块+stage1NcTail尾块），HW方向二分折叠
 *           （stage1BasicBlockLoopCnt主块轮+stage1MainFoldCnt折叠块轮+stage1HwTail尾块，
 *           lngv3 transpose_gamma_beta Stage1样式，整体复用big_hw方案）
 *   stage2：NGLoop分核（N×G/GFactor个[GFactor,CpgFactor]数据块均分各核，非合轴）。tiling切分
 *           设计：假设stage2CpgFactor=2VL基于空间算最大可行stage2GFactor（blocksize对齐），
 *           一点不可行则stage2CpgFactor=VL再算，仍不可行报PARAM_INVALID
 *   stage3：NGCpgLoop分核（N×G×Cpg/CpgFactor个[CpgFactor,HW]数据块均分各核，非合轴）。
 *           切UB策略为cpg切UB：假设stage3HwFactor=2VL基于空间算最大可行stage3CpgFactor
 *           （blocksize对齐），一点不可行则stage3HwFactor=VL再算，仍不可行报PARAM_INVALID
 *   stage4：复用ra_reduce_common（NC reduce成C）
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
// G/Cpg方向blocksize对齐粒度（元素）：同时满足fp32(8)与b16(16)的32B对齐（尾轴对齐切分）
constexpr int64_t STAGE2_GF_ALIGN = 16;
constexpr int64_t STAGE3_CPG_ALIGN = 16;
constexpr uint32_t UB_RESERVE_SIZE = 1024;
// DataCopyPad的blockCount上限（多行一次搬运时行数不可超过该值，tiling侧钳制）
constexpr int64_t MAX_BLOCK_COUNT = 4095;
// stage1的HW分块长度上限（元素）：与big_hw一致，约束单次搬入的HW分块行宽
constexpr int64_t SPLIT_C_PER_G_HW_FACTOR_MAX = 2048;
// workspace段数：NC中间数据wsDs/wsDb/wsDgamma三段，c2/c3两行
constexpr int64_t WS_NC_BUF_COUNT = 3;
constexpr int64_t WS_NG_BUF_COUNT = 2;
constexpr int64_t CONST_ONE = 1;
constexpr int64_t CONST_TWO = 2;
constexpr int64_t CONST_FOUR = 4;
constexpr int64_t CONST_SIXTY_FOUR = 64;
} // namespace

// bigNG重计算模板 tiling（优先级120，tilingKey 621~625）：NGLoop/NGCpgLoop分核重计算，
// 承接全部计算shape。独立模板实现（不与mix/full_load系列共用tilingdata；私有持有
// GetTypeSize/FindNearestPower2/GetCacheID/CalBinaryParams静态公共件），stage4复用
// ra_reduce_common公共件。
// 覆盖范围：承接全部计算shape（优先级120在empty=100空tensor兜底之后、small_hw(150)/
// big_hw(160)/mix(200)之前，非空输入全部路由本模板；DoOpTiling不可行时按注册顺序回落）；
// 支持任意CperG/HW/NG（stage1按HwFactor分块、stage2/stage3按CpgFactor分块）
// 计算划分4个stage：stage1 reduce HW得ds/db（NC分核、HW二分折叠分块，整体复用big_hw方案）；
// stage2 NC reduce成NG（sum1/sum2）+ dgamma中间量 + c2/c3（NGLoop分核：[GFactor,CpgFactor]
// 数据块，Cpg二分折叠=轮，块末vector计算c2/c3落workspace）；stage3 计算dx（NGCpgLoop分核：
// [CpgFactor,HW]数据块，cpg切UB，rstd*gamma行驻留UB）；stage4 NC reduce成C（复用ra_reduce_common）
class GroupNormGradBigNGRecomputeCpergHwTiling : public GroupNormGradTilingBase {
public:
    explicit GroupNormGradBigNGRecomputeCpergHwTiling(gert::TilingContext* context) : GroupNormGradTilingBase(context)
    {}

protected:
    // 1、获取INPUT/OUTPUT/ATTR信息（含HxW/require开关解析与dtype合法性校验）
    ge::graphStatus GetShapeAttrsInfo() override;
    // 3、模板能力自判（平台sanity，承接全部计算shape）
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
    // bigNG私有静态公共件（master无group_norm_grad_tiling_common.h，本模板私有持有；
    // 与mix模板私有副本同源，后续模板收敛时再上提公共件）
    // dtype字节数（fp32=4/fp16=2/bf16=2；非法dtype输出详细错误日志并返回0）
    static inline uint32_t GetTypeSize(const gert::TilingContext* context, ge::DataType dtypeStr)
    {
        constexpr uint32_t FLOAT_DTYPE_BYTES = 4;
        constexpr uint32_t BFLOAT16_DTYPE_BYTES = 2;
        constexpr uint32_t FLOAT16_DTYPE_BYTES = 2;
        switch (dtypeStr) {
            case ge::DT_FLOAT:
                return FLOAT_DTYPE_BYTES;
            case ge::DT_BF16:
                return BFLOAT16_DTYPE_BYTES;
            case ge::DT_FLOAT16:
                return FLOAT16_DTYPE_BYTES;
            default:
                OP_LOGE_FOR_INVALID_DTYPE(context->GetNodeName(), "x",
                                          ge::TypeUtils::DataTypeToSerialString(dtypeStr).c_str(),
                                          "float32, float16 or bfloat16");
                return 0;
        }
    }

    // 不超过value的最近二次幂（0/1/2/4...；value<=1时为0）
    static inline int64_t FindNearestPower2(const int64_t value)
    {
        constexpr int64_t CONST_ZERO = 0;
        constexpr int64_t CONST_ONE = 1;
        constexpr int64_t CONST_TWO = 2;
        constexpr int64_t CONST_FOUR = 4;
        constexpr int64_t CONST_SIXTY_THREE = 63;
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

    // 二分树cache层索引：idx与idx+1异或的置位数-1
    static inline int64_t GetCacheID(const int64_t idx)
    {
        constexpr int64_t CONST_ONE = 1;
        return __builtin_popcountll(idx ^ (idx + CONST_ONE)) - CONST_ONE;
    }

    // 二分折叠参数（与GroupNormGradRegBaseMixTiling::CalBinaryParams一致，供二分折叠VF使用）：
    // binaryQuotient为折叠前半段长度，binaryK为前半段内部折叠层数，binaryLastNum为最终尾段长度
    static inline void CalBinaryParams(const int64_t reduceNum, const uint32_t vectorLen,
                                       int64_t& binaryQuotient, uint32_t& binaryK, uint32_t& binaryLastNum)
    {
        constexpr uint16_t BINARY_ADD_COEF = 2;
        binaryQuotient = vectorLen;
        while (binaryQuotient < reduceNum) {
            binaryQuotient *= BINARY_ADD_COEF;
        }
        binaryQuotient /= BINARY_ADD_COEF;                     // 二分折叠之后的长度
        int64_t quotientVcaddNum = binaryQuotient / vectorLen; // 预留空间大小，存放二分折叠临时变量
        if (quotientVcaddNum <= vectorLen) {
            binaryLastNum = static_cast<uint32_t>(quotientVcaddNum);
            binaryK = 0;
        } else {
            auto binaryAddNum = quotientVcaddNum / vectorLen;
            binaryK = __builtin_ctzl(binaryAddNum);
            binaryLastNum = vectorLen;
        }
    }

    ge::graphStatus Stage1Tiling();
    ge::graphStatus Stage2Tiling();
    ge::graphStatus Stage3Tiling();
    ge::graphStatus Stage4Tiling();
    // 按精确分配口径计算stage1单NC块（factor行）的UB占用量（字节），与big_hw一致
    int64_t Stage1FactorUbBytes(const int64_t factor, const int64_t chunkAlign, const int64_t tTypeBytes,
                                const int64_t cacheBufferCount, const int64_t binaryFoldSize) const;
    // 按精确分配口径计算stage2单GFactor的UB占用量（字节）：mean/rstd双buffer + ds/db/gamma
    // 三buffer[GF,CpgF]（主/折叠即双buffer本体）+ dgamma三buffer + cache两份 + c2/c3双buffer
    int64_t Stage2GFactorUbBytes(const int64_t gFactor, const int64_t cpgFactor) const;
    // 按精确分配口径计算stage3单CpgFactor的UB占用量（字节）：dy/x/dx双buffer + gamma双buffer +
    // rstd*gamma行（cpg切UB）
    int64_t Stage3CpgFactorUbBytes(const int64_t cpgFactor, const int64_t hwAlign) const;
    // 二分折叠主块轮数（rounds<=1时为rounds本身：单块整场景主块即唯一整块，保证kernel侧
    // “没有主块也至少处理1个尾块/首块尾块判定”以主块数量为据成立）
    static int64_t CalBasicBlockLoopCnt(const int64_t rounds);
    void SetTilingData();
    void PrintTilingData();

private:
    const char* opName = "GroupNormGrad";
    GroupNormGradBigNGRecomputeCpergHwTilingData tilingData;
    // shape派生量
    int64_t NxG_ = 0;
    int64_t NxC_ = 0;
    // stage1（NC分核与HW二分折叠分块切分量，与big_hw一致）
    uint32_t stage1UsedCoreNum_ = 0;
    uint32_t stage1NcPerCore_ = 0;
    uint32_t stage1NcTailCore_ = 0;        // 尾核处理的NC数量
    uint32_t stage1NcFactor_ = 0;          // NC方向标准块长度
    uint32_t stage1HwAlign_ = 0;           // HW分块行pitch（UB行首对齐）
    int64_t stage1HwFactor_ = 0;           // HW方向标准块长度（元素）
    int64_t stage1BasicBlockLoopCnt_ = 0;  // HW方向主块数量（二分树）
    int64_t stage1CacheBufferCount_ = 0;   // UpdataCache二分树cache层数
    int64_t stage1ResultCacheId_ = 0;      // 二分树最终结果所在cache层
    int64_t stage1BinaryTailQuotient_ = 0; // 尾块二分折叠前半段长度
    uint32_t stage1BinaryTailK_ = 0;       // 尾块二分折叠层数
    uint32_t stage1BinaryTailLastNum_ = 0; // 尾块二分折叠最终尾段长度
    // stage2（NGLoop分核与G/Cpg方向切分量）
    uint32_t stage2UsedCoreNum_ = 0;
    uint32_t stage2NGLoopPerCore_ = 0;       // 主核处理NGLoop块数
    uint32_t stage2NGLoopTailCore_ = 0;      // 尾核处理NGLoop块数
    uint32_t stage2GFactor_ = 0;             // G方向标准块长度（blocksize对齐）
    uint32_t stage2CpgFactor_ = 0;           // Cpg方向标准块长度（2VL或VL）
    int64_t stage2CpgBasicBlockLoopCnt_ = 0; // Cpg方向主块数量（二分树）
    int64_t stage2CacheBufferCount_ = 0;     // UpdataCache二分树cache层数
    int64_t stage2ResultCacheId_ = 0;        // 二分树最终结果所在cache层
    // stage3（NGCpgLoop分核与Cpg/HW方向切分量）
    uint32_t stage3UsedCoreNum_ = 0;
    uint32_t stage3NGCpgLoopPerCore_ = 0;  // 主核处理NGCpg块数
    uint32_t stage3NGCpgLoopTailCore_ = 0; // 尾核处理NGCpg块数
    uint32_t stage3CpgFactor_ = 0;         // Cpg方向标准块长度
    uint32_t stage3HwAlign_ = 0;           // HW分块行pitch（UB行首对齐）
    int64_t stage3HwFactor_ = 0;           // HW方向标准块长度（2VL或VL）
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

    // 承接全部计算shape（优先级120：empty=100空tensor兜底之后、mix(200)之前，非空输入全部
    // 路由本模板，覆盖split_cperg设计所面向的CperG/HW/NG全域；DoOpTiling不可行时按注册顺序
    // 回落后续模板）。
    // NG/CperG/HW均不设门限：stage1按HwFactor分块、stage2/stage3按CpgFactor分块，
    // 任意大小均可切分
    return true;
}

ge::graphStatus GroupNormGradBigNGRecomputeCpergHwTiling::DoOpTiling()
{
    // 各stage分块预算不可行时GRAPH_PARAM_INVALID透传给注册路由（本模板优先级120先于
    // small_hw/big_hw/mix，不可行时按注册顺序回落；HwFactor/factor上限内单行分块必然可载，
    // 此处为兜底）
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
    // wsDs[NC] | wsDb[NC] | wsDgamma[NC] | c2[NG] | c3[NG]（单位：float）
    // 对比small/big：无partial段（数据块单核完整处理，无跨核同步），c2/c3为[NG]两行
    // （stage2块末vector计算写入，stage3按ngIdx标量读回）
    workSpaceSize_ = WS_NC_BUF_COUNT * NxC_ + WS_NG_BUF_COUNT * NxG_;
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

// 二分折叠主块轮数：rounds<=1时为rounds本身（rounds=1时主块即唯一整块；rounds=0时无整块、
// 主块数量为0，kernel侧以主块数量判定“没有主块也至少处理1个尾块”）
int64_t GroupNormGradBigNGRecomputeCpergHwTiling::CalBasicBlockLoopCnt(const int64_t rounds)
{
    return (rounds <= CONST_ONE) ? rounds : FindNearestPower2(rounds);
}

// stage1：NC分核、HW二分折叠分块（整体复用big_hw方案，逐公式一致）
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

    // 分核：NC均分到各核，主核stage1NcPerCore个，尾核stage1NcTailCore个（单核处理其NC行的完整HW）
    stage1NcPerCore_ = static_cast<uint32_t>(Ops::Base::CeilDiv(nc, coreNum));
    stage1UsedCoreNum_ = static_cast<uint32_t>(Ops::Base::CeilDiv(nc, static_cast<int64_t>(stage1NcPerCore_)));
    stage1NcTailCore_ = static_cast<uint32_t>(nc - static_cast<int64_t>(stage1NcPerCore_) *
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

    // 公式：HW方向主块数量与UpdataCache二分树参数（完整HW按HwFactor切成rounds轮，
    // 主块轮/折叠块轮/尾块由kernel侧按lngv3样式派生配对）
    int64_t rounds = Ops::Base::CeilDiv(commonParams.HxW, stage1HwFactor_);
    stage1BasicBlockLoopCnt_ = CalBasicBlockLoopCnt(rounds);
    stage1CacheBufferCount_ = (stage1BasicBlockLoopCnt_ != 0) ?
                                  CONST_SIXTY_FOUR - __builtin_clzl(stage1BasicBlockLoopCnt_) :
                                  CONST_ONE;
    stage1ResultCacheId_ = (stage1BasicBlockLoopCnt_ != 0) ? GetCacheID(stage1BasicBlockLoopCnt_ - 1) : 0;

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
    stage1NcFactor_ = static_cast<uint32_t>(factor);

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

// stage2：按精确分配口径计算单GFactor的UB占用量（字节）——mean/rstd搬入Que双buffer[GFAlign] +
// meanF32/rstdF32行（cast/过渡目标，无条件分配）+ ds/db搬入Que双buffer[GF,CpgAlign]（主块/折叠块
// 即双buffer本体；CpgAlign为tile行pitch=CeilAlign(CpgF,16)，factor特别小时按向上对齐后的尺寸分配）
// + dgamma搬出Que双buffer[GF,CpgAlign] + gamma搬入Que双buffer[GF,CpgAlign]（U类型）+
// ds/db二分树cache [层数][GFAlign]两份 + 轮内reduce结果行 + c2/c3搬出Que双buffer[GFAlign]
int64_t GroupNormGradBigNGRecomputeCpergHwTiling::Stage2GFactorUbBytes(const int64_t gFactor,
                                                                       const int64_t cpgFactor) const
{
    int64_t uTypeBytes = GetTypeSize(context_, commonParams.uTypeStr);
    int64_t gfAlign = Ops::Base::CeilAlign(gFactor, STAGE2_GF_ALIGN);
    int64_t cpgAlign = Ops::Base::CeilAlign(cpgFactor, STAGE2_GF_ALIGN);
    int64_t rounds = Ops::Base::CeilDiv(commonParams.CPerG, cpgFactor);
    int64_t basicBlockLoopCnt = CalBasicBlockLoopCnt(rounds);
    int64_t cacheBufferCount = (basicBlockLoopCnt != 0) ? CONST_SIXTY_FOUR - __builtin_clzl(basicBlockLoopCnt) :
                                                          CONST_ONE;
    // mean/rstd搬入Que（双buffer，U类型）
    int64_t bytes = CONST_FOUR * gfAlign * uTypeBytes;
    // meanF32/rstdF32行（cast/过渡目标，kernel侧无条件分配）
    bytes += CONST_TWO * gfAlign * FLOAT_DTYPE_BYTES;
    // ds/db搬入Que（双buffer[GF,CpgAlign]，float：主块/折叠块即双buffer本体）
    bytes += CONST_FOUR * gFactor * cpgAlign * FLOAT_DTYPE_BYTES;
    if (commonParams.dgammaIsRequire) {
        // dgamma搬出Que（双buffer[GF,CpgAlign]）
        bytes += CONST_TWO * gFactor * cpgAlign * FLOAT_DTYPE_BYTES;
    }
    if (commonParams.dxIsRequire) {
        // gamma搬入Que（双buffer[GF,CpgAlign]，U类型）
        bytes += CONST_TWO * gFactor * cpgAlign * uTypeBytes;
        // ds/db二分树cache（[层数][GFAlign]两份）+ 轮内reduce结果行
        bytes += CONST_TWO * cacheBufferCount * gfAlign * FLOAT_DTYPE_BYTES;
        bytes += gfAlign * FLOAT_DTYPE_BYTES;
        // c2/c3搬出Que（双buffer[GFAlign]）+ LastReduceSum折叠临时占位[VecLen]
        bytes += CONST_TWO * gfAlign * FLOAT_DTYPE_BYTES;
        bytes += static_cast<int64_t>(commonParams.vectorLen) * FLOAT_DTYPE_BYTES;
    }
    return bytes;
}

// stage2：NGLoop分核（N×G/GFactor个[GFactor,CpgFactor]数据块均分各核，非合轴）。tiling切分设计：
// 假设stage2CpgFactor=2VL，基于空间计算最大可行stage2GFactor（按blocksize对齐后校验）；
// 一点不可行则stage2CpgFactor=VL再算；仍不可行报GRAPH_PARAM_INVALID
ge::graphStatus GroupNormGradBigNGRecomputeCpergHwTiling::Stage2Tiling()
{
    int64_t coreNum = static_cast<int64_t>(commonParams.coreNum);
    int64_t ubSize = static_cast<int64_t>(commonParams.ubSizePlatForm);

    // G/Cpg均为尾轴，按blocksize对齐切分（GFactor对齐粒度同时满足fp32(8)与b16(16)）；
    // CpgFactor两档候选：2VL与VL（均钳制到CperG，相同则只试一档）
    int64_t cpgFactorCandidates[2] = {
        std::min(CONST_TWO * static_cast<int64_t>(commonParams.vectorLen), commonParams.CPerG),
        std::min(static_cast<int64_t>(commonParams.vectorLen), commonParams.CPerG)};
    stage2GFactor_ = 0;
    for (int64_t candIdx = 0; candIdx < 2; candIdx++) {
        int64_t cpgFactor = cpgFactorCandidates[candIdx];
        if (candIdx == 1 && cpgFactor == cpgFactorCandidates[0]) {
            break; // 两档相同（CperG<=VL），只试一档
        }
        if (!commonParams.dxIsRequire && !commonParams.dgammaIsRequire) {
            // stage2整体无需计算，factor只需给出合法值
            stage2CpgFactor_ = static_cast<uint32_t>(cpgFactor);
            stage2GFactor_ = 1;
            break;
        }
        // 基于空间计算最大可行stage2GFactor：先按每GFactor系数除法粗解（fixed项单列），对齐
        // 粒度向下取整并钳制到G，再按精确分配口径自上而下校验（不可行则递减）
        int64_t uTypeBytes = GetTypeSize(context_, commonParams.uTypeStr);
        int64_t cpgAlign = Ops::Base::CeilAlign(cpgFactor, STAGE2_GF_ALIGN);
        int64_t rounds = Ops::Base::CeilDiv(commonParams.CPerG, cpgFactor);
        int64_t basicBlockLoopCnt = CalBasicBlockLoopCnt(rounds);
        int64_t cacheBufferCount = (basicBlockLoopCnt != 0) ? CONST_SIXTY_FOUR - __builtin_clzl(basicBlockLoopCnt) :
                                                              CONST_ONE;
        // 每GFactor系数：mean/rstd双buffer(U) + f32行两份 + ds/db双buffer[GF,CpgAlign] +
        // dgamma双buffer + gamma双buffer(U) + cache两份 + reduce行 + c2/c3双buffer
        int64_t perGfBytes = CONST_FOUR * uTypeBytes + (CONST_TWO + CONST_FOUR * cpgAlign) * FLOAT_DTYPE_BYTES;
        if (commonParams.dgammaIsRequire) {
            perGfBytes += CONST_TWO * cpgAlign * FLOAT_DTYPE_BYTES;
        }
        if (commonParams.dxIsRequire) {
            perGfBytes += CONST_TWO * cpgAlign * uTypeBytes + CONST_TWO * cacheBufferCount * FLOAT_DTYPE_BYTES +
                          CONST_FOUR * FLOAT_DTYPE_BYTES;
        }
        int64_t fixedBytes = commonParams.dxIsRequire ?
                                 static_cast<int64_t>(commonParams.vectorLen) * FLOAT_DTYPE_BYTES :
                                 0;
        int64_t gFactor = (ubSize - UB_RESERVE_SIZE - fixedBytes) / perGfBytes;
        gFactor = (gFactor >= STAGE2_GF_ALIGN) ? gFactor / STAGE2_GF_ALIGN * STAGE2_GF_ALIGN : gFactor;
        gFactor = std::min(gFactor, commonParams.G);
        while (gFactor >= CONST_ONE && Stage2GFactorUbBytes(gFactor, cpgFactor) + UB_RESERVE_SIZE > ubSize) {
            gFactor--;
        }
        if (gFactor >= CONST_ONE) {
            stage2CpgFactor_ = static_cast<uint32_t>(cpgFactor);
            stage2GFactor_ = static_cast<uint32_t>(gFactor);
            break;
        }
    }
    if (stage2GFactor_ == 0) {
        OP_LOGI(context_->GetNodeName(), "big_ng_recompute stage2 factor not feasible. CPerG: %ld, G: %ld",
                commonParams.CPerG, commonParams.G);
        return ge::GRAPH_PARAM_INVALID;
    }

    // 公式：Cpg方向二分折叠参数（CperG按CpgFactor切成rounds轮，尾块必落折叠侧：主块数<整块数
    // 恒成立），折叠块数/尾块由kernel侧派生
    int64_t rounds = Ops::Base::CeilDiv(commonParams.CPerG, static_cast<int64_t>(stage2CpgFactor_));
    stage2CpgBasicBlockLoopCnt_ = CalBasicBlockLoopCnt(rounds);
    stage2CacheBufferCount_ = (stage2CpgBasicBlockLoopCnt_ != 0) ?
                                  CONST_SIXTY_FOUR - __builtin_clzl(stage2CpgBasicBlockLoopCnt_) :
                                  CONST_ONE;
    stage2ResultCacheId_ = (stage2CpgBasicBlockLoopCnt_ != 0) ? GetCacheID(stage2CpgBasicBlockLoopCnt_ - 1) : 0;

    // NGLoop分核：N×G/GFactor个数据块均分各核（主核NGLoopPerCore块、尾核NGLoopTailCore块；
    // g方向非合轴分块，G尾块由kernel侧按stage2GLoopCnt定位）
    int64_t gLoopCnt = Ops::Base::CeilDiv(commonParams.G, static_cast<int64_t>(stage2GFactor_));
    int64_t ngLoopBlocks = commonParams.N * gLoopCnt;
    int64_t ngLoopPerCore = Ops::Base::CeilDiv(ngLoopBlocks, coreNum);
    stage2NGLoopPerCore_ = static_cast<uint32_t>(ngLoopPerCore);
    stage2UsedCoreNum_ = static_cast<uint32_t>(Ops::Base::CeilDiv(ngLoopBlocks, ngLoopPerCore));
    stage2NGLoopTailCore_ = static_cast<uint32_t>(ngLoopBlocks -
                                                  ngLoopPerCore * (static_cast<int64_t>(stage2UsedCoreNum_) - 1));
    return ge::GRAPH_SUCCESS;
}

// stage3：按精确分配口径计算单CpgFactor的UB占用量（字节）——dy/x/dx双buffer[CpgF,HwAlign] +
// gamma搬入Que双buffer[CpgFAlign]（U类型）+ rstd*gamma行[CpgFAlign]（cpg切UB，块内一次计算
// 块间复用，单buffer）
int64_t GroupNormGradBigNGRecomputeCpergHwTiling::Stage3CpgFactorUbBytes(const int64_t cpgFactor,
                                                                         const int64_t hwAlign) const
{
    constexpr int64_t UB_COPIES_3 = 3; // x/dy/dx三份
    constexpr int64_t UB_COPIES_2 = 2; // 双buffer
    int64_t tTypeBytes = GetTypeSize(context_, commonParams.tTypeStr);
    int64_t uTypeBytes = GetTypeSize(context_, commonParams.uTypeStr);
    int64_t cpgAlign = Ops::Base::CeilAlign(cpgFactor, STAGE3_CPG_ALIGN);
    int64_t bytes = UB_COPIES_3 * UB_COPIES_2 * cpgFactor * hwAlign * tTypeBytes;
    bytes += UB_COPIES_2 * cpgAlign * uTypeBytes;
    bytes += cpgAlign * FLOAT_DTYPE_BYTES;
    return bytes;
}

// stage3：NGCpgLoop分核（N×G×Cpg/CpgFactor个[CpgFactor,HW]数据块均分各核，非合轴）。
// tiling切分设计（cpg切UB）：假设stage3HwFactor=2VL，基于空间计算最大可行stage3CpgFactor
// （按blocksize对齐后校验）；一点不可行则stage3HwFactor=VL再算；仍不可行报GRAPH_PARAM_INVALID
ge::graphStatus GroupNormGradBigNGRecomputeCpergHwTiling::Stage3Tiling()
{
    int64_t coreNum = static_cast<int64_t>(commonParams.coreNum);
    int64_t ubSize = static_cast<int64_t>(commonParams.ubSizePlatForm);
    int64_t tTypeBytes = GetTypeSize(context_, commonParams.tTypeStr);
    OP_TILING_CHECK(tTypeBytes == 0, OP_LOGE(context_->GetNodeName(), "Calculated tTypeBytes is zero"),
                    return ge::GRAPH_FAILED);
    int64_t tPerBlock = commonParams.blockSize / tTypeBytes;

    // 公式：HW方向标准块两档候选（2VL/VL，均钳制到HW，相同则只试一档），行对齐pitch（分块行首
    // 32B对齐）
    int64_t hwFactorCandidates[2] = {
        std::min(CONST_TWO * static_cast<int64_t>(commonParams.vectorLen), commonParams.HxW),
        std::min(static_cast<int64_t>(commonParams.vectorLen), commonParams.HxW)};
    stage3CpgFactor_ = 0;
    for (int64_t candIdx = 0; candIdx < 2; candIdx++) {
        int64_t hwFactor = hwFactorCandidates[candIdx];
        if (candIdx == 1 && hwFactor == hwFactorCandidates[0]) {
            break; // 两档相同（HW<=VL），只试一档
        }
        int64_t hwAlign = Ops::Base::CeilAlign(hwFactor, tPerBlock);
        // 基于空间计算最大可行stage3CpgFactor：先按每CpgFactor系数除法粗解，对齐粒度向下取整
        // 并钳制到CperG，再按精确分配口径自上而下校验（不可行则递减）
        int64_t uTypeBytes = GetTypeSize(context_, commonParams.uTypeStr);
        int64_t perCpgBytes = 6 * hwAlign * tTypeBytes + CONST_TWO * uTypeBytes + FLOAT_DTYPE_BYTES;
        int64_t cpgFactor = (ubSize - UB_RESERVE_SIZE) / perCpgBytes;
        cpgFactor = (cpgFactor >= STAGE3_CPG_ALIGN) ? cpgFactor / STAGE3_CPG_ALIGN * STAGE3_CPG_ALIGN : cpgFactor;
        cpgFactor = std::min(cpgFactor, commonParams.CPerG);
        while (cpgFactor >= CONST_ONE && Stage3CpgFactorUbBytes(cpgFactor, hwAlign) + UB_RESERVE_SIZE > ubSize) {
            cpgFactor--;
        }
        if (cpgFactor >= CONST_ONE) {
            stage3HwFactor_ = hwFactor;
            stage3HwAlign_ = static_cast<uint32_t>(hwAlign);
            stage3CpgFactor_ = static_cast<uint32_t>(cpgFactor);
            break;
        }
    }
    if (stage3CpgFactor_ == 0) {
        OP_LOGI(context_->GetNodeName(), "big_ng_recompute stage3 factor not feasible. HW: %ld", commonParams.HxW);
        return ge::GRAPH_PARAM_INVALID;
    }

    // NGCpgLoop分核：N×G×Cpg/CpgFactor个数据块均分各核（主核NGCpgLoopPerCore块、尾核
    // NGCpgLoopTailCore块；Cpg尾块由kernel侧按stage3CpgLoopCnt定位）
    int64_t cpgLoopCnt = Ops::Base::CeilDiv(commonParams.CPerG, static_cast<int64_t>(stage3CpgFactor_));
    int64_t ngcpgLoopBlocks = NxG_ * cpgLoopCnt;
    int64_t ngcpgLoopPerCore = Ops::Base::CeilDiv(ngcpgLoopBlocks, coreNum);
    stage3NGCpgLoopPerCore_ = static_cast<uint32_t>(ngcpgLoopPerCore);
    stage3UsedCoreNum_ = static_cast<uint32_t>(Ops::Base::CeilDiv(ngcpgLoopBlocks, ngcpgLoopPerCore));
    stage3NGCpgLoopTailCore_ = static_cast<uint32_t>(ngcpgLoopBlocks -
                                                     ngcpgLoopPerCore * (static_cast<int64_t>(stage3UsedCoreNum_) - 1));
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

    tilingData.cPerGStage1.set_stage1NcPerCore(stage1NcPerCore_);                      // stage1主核处理NC数量
    tilingData.cPerGStage1.set_stage1NcTailCore(stage1NcTailCore_);                    // stage1尾核处理NC数量
    tilingData.cPerGStage1.set_stage1NcFactor(stage1NcFactor_);                        // stage1 NC方向标准块
    tilingData.cPerGStage1.set_stage1HwFactor(static_cast<uint32_t>(stage1HwFactor_)); // HW方向标准块
    tilingData.cPerGStage1.set_stage1HwAlign(stage1HwAlign_);                          // HW分块行pitch
    tilingData.cPerGStage1.set_stage1BasicBlockLoopCnt(
        static_cast<uint32_t>(stage1BasicBlockLoopCnt_)); // HW方向主块数量
    tilingData.cPerGStage1.set_stage1CacheBufferCount(
        static_cast<uint32_t>(stage1CacheBufferCount_));                                         // 二分树cache层数
    tilingData.cPerGStage1.set_stage1ResultCacheId(static_cast<uint32_t>(stage1ResultCacheId_)); // 结果cache层

    tilingData.cPerGStage2.set_stage2NGLoopPerCore(stage2NGLoopPerCore_);   // stage2主核NGLoop块数
    tilingData.cPerGStage2.set_stage2NGLoopTailCore(stage2NGLoopTailCore_); // stage2尾核NGLoop块数
    tilingData.cPerGStage2.set_stage2GFactor(stage2GFactor_);               // G方向标准块
    tilingData.cPerGStage2.set_stage2CpgFactor(stage2CpgFactor_);           // Cpg方向标准块
    tilingData.cPerGStage2.set_stage2CpgBasicBlockLoopCnt(
        static_cast<uint32_t>(stage2CpgBasicBlockLoopCnt_)); // Cpg方向主块数量
    tilingData.cPerGStage2.set_stage2CacheBufferCount(
        static_cast<uint32_t>(stage2CacheBufferCount_));                                         // 二分树cache层数
    tilingData.cPerGStage2.set_stage2ResultCacheId(static_cast<uint32_t>(stage2ResultCacheId_)); // 结果cache层

    tilingData.cPerGStage3.set_stage3NGCpgLoopPerCore(stage3NGCpgLoopPerCore_);        // stage3主核NGCpg块数
    tilingData.cPerGStage3.set_stage3NGCpgLoopTailCore(stage3NGCpgLoopTailCore_);      // stage3尾核NGCpg块数
    tilingData.cPerGStage3.set_stage3CpgFactor(stage3CpgFactor_);                      // Cpg方向标准块
    tilingData.cPerGStage3.set_stage3HwFactor(static_cast<uint32_t>(stage3HwFactor_)); // HW方向标准块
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
    OP_LOGD(opName, "stage1NcPerCore:         %d.", stage1NcPerCore_);
    OP_LOGD(opName, "stage1NcTailCore:        %d.", stage1NcTailCore_);
    OP_LOGD(opName, "stage1NcFactor:          %d.", stage1NcFactor_);
    OP_LOGD(opName, "stage1HwFactor:          %ld.", stage1HwFactor_);
    OP_LOGD(opName, "stage1HwAlign:           %d.", stage1HwAlign_);
    OP_LOGD(opName, "stage1BasicBlockLoopCnt: %ld.", stage1BasicBlockLoopCnt_);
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
    OP_LOGD(opName, "stage2NGLoopPerCore:     %d.", stage2NGLoopPerCore_);
    OP_LOGD(opName, "stage2NGLoopTailCore:    %d.", stage2NGLoopTailCore_);
    OP_LOGD(opName, "stage2GFactor:           %d.", stage2GFactor_);
    OP_LOGD(opName, "stage2CpgFactor:         %d.", stage2CpgFactor_);
    OP_LOGD(opName, "stage2CpgBasicBlockLoopCnt: %ld.", stage2CpgBasicBlockLoopCnt_);
    OP_LOGD(opName, "stage2CacheBufferCount:  %ld.", stage2CacheBufferCount_);
    OP_LOGD(opName, "stage2ResultCacheId:     %ld.", stage2ResultCacheId_);
    OP_LOGD(opName, "stage3UsedCoreNum:       %d.", stage3UsedCoreNum_);
    OP_LOGD(opName, "stage3NGCpgLoopPerCore:  %d.", stage3NGCpgLoopPerCore_);
    OP_LOGD(opName, "stage3NGCpgLoopTailCore: %d.", stage3NGCpgLoopTailCore_);
    OP_LOGD(opName, "stage3CpgFactor:         %d.", stage3CpgFactor_);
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
// 注册 bigNG重计算模板 tiling（优先级120：empty=100空tensor兜底之后、mix=200之前——
// 非空输入全部路由本模板，承接全部计算shape）
REGISTER_TILING_TEMPLATE("GroupNormGrad", GroupNormGradBigNGRecomputeCpergHwTiling, 120);
} // namespace optiling
