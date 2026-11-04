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
 * \file group_norm_grad_batch_group_recompute_tiling_arch35.cpp
 * \brief BatchGroupRecompute模板（原bigNG重计算模板，2026-11-04按模板定位更名并重设路由）tiling
 * （优先级120，tilingKey 621~625）：
 * 路由链（2026-11-04重设计）：empty(100) → BatchGroupFullLoad(110) → 本模板(120) →
 * mix(200)兜底。本模板只承接两个特性域（IsCapable域门限）：
 *   (a) 大Cpg域（Cpg>8000）：mix既有模板不支持（fuzz实测cpg 8192~65536全量128例旧mix
 *       基线INVALID_TILING），本模板按CpgFactor/HwFactor分块全量承接，无shape约束；
 *   (b) 小NG大Cpg分核域（NG<=核数/4且Cpg>=核数×2且单g工作量>=128K元素）：stage2
 *       NG分核/stage3 NGCpg分核的多核收益域（单g工作量下限防小形状误入）。
 * 其余域（HW大=旧recompute域、hw1中cpg=旧g_full/c_full域、小形状=旧g_full域等）全部
 * 回落mix(200)兜底；域内DoOpTiling不可行时同样按优先级回落mix。
 * 独立模板实现（不与mix/full_load系列共用tilingdata，私有持有全部静态公共件），
 * stage4复用ra_reduce_common。
 * 变量命名与切分设计（与kernel侧逐字对齐）：
 *   stage1：NC分核（主核stage1NcPerCore，尾核行数kernel侧派生；本核stage1NcCurCore行按
 *           stage1NcFactor切成stage1NcBasicBlockCnt主块+stage1NcTail尾块），HW方向二分折叠
 *           （stage1BasicBlockLoopCnt主块轮+stage1MainFoldCnt折叠块轮+stage1HwTail尾块，
 *           lngv3 transpose_gamma_beta Stage1样式）
 *   stage2：NGLoop分核（N×G/GFactor个[GFactor,CpgFactor]数据块均分各核，非合轴）。tiling切分
 *           设计：假设stage2CpgFactor=2VL基于空间算最大可行stage2GFactor（blocksize对齐），
 *           一点不可行则stage2CpgFactor=VL再算，仍不可行报PARAM_INVALID
 *   stage3：NGCpgLoop分核（N×G×Cpg/CpgFactor个[CpgFactor,HW]数据块均分各核，非合轴）。
 *           切分两步：先确定最大HW容量（以cpg名义基线64按UB预算反解2的幂档位，至少64、
 *           钳制到HW）；已知hw档位后反向算最大cpg（粗解钳CperG后精确口径向下校验，
 *           CperG小于该值时整块取不拆Cpg方向）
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
// ---- 模板定位域门限常量（2026-11-04 路由重设计） ----
// 大Cpg域边界：Cpg>8000（mix既有模板承载上限同源锚点；fuzz实测cpg 8192~65536全量
// 128例旧mix基线INVALID_TILING，仅本模板CpgFactor/HwFactor分块可承接）
constexpr int64_t RECOMPUTE_BIG_CPERG = 8000;
// 小NG大Cpg分核域的最小单g工作量（元素）：防小形状误入——NG<=核数/4且Cpg>=核数×2
// 但单g<128K的case实测1.1~1.7×劣化（多stage分核开销无分核收益可摊），归mix；
// 核数/4与核数×2锚点在IsCapable按coreNum动态计算
constexpr int64_t RECOMPUTE_MIN_PER_G_ELEMS = 131072;
// stage3切分两步策略：cpg名义基线固定初始值（CperG不足则砍半，仅用于hw档位反解）与
// HW factor 2的幂档位下限（元素）
constexpr int64_t STAGE3_CPG_FACTOR_INIT = 64;
constexpr int64_t STAGE3_HW_FACTOR_MIN = 64;
constexpr uint32_t UB_RESERVE_SIZE = 1024;
// DataCopyPad的blockCount上限（多行一次搬运时行数不可超过该值，tiling侧钳制）
constexpr int64_t MAX_BLOCK_COUNT = 4095;
// stage1的HW分块长度上限（元素）：约束单次搬入的HW分块行宽
constexpr int64_t SPLIT_C_PER_G_HW_FACTOR_MAX = 2048;
// workspace段数：NC中间数据wsDs/wsDb/wsDgamma三段，c2/c3两行
constexpr int64_t WS_NC_BUF_COUNT = 3;
constexpr int64_t WS_NG_BUF_COUNT = 2;
constexpr int64_t CONST_ONE = 1;
constexpr int64_t CONST_TWO = 2;
constexpr int64_t CONST_FOUR = 4;
constexpr int64_t CONST_SIXTY_FOUR = 64;
} // namespace

// BatchGroupRecompute模板 tiling（优先级120，tilingKey 621~625）：NGLoop/NGCpgLoop分核重计算。
// 独立模板实现（不与mix/full_load系列共用tilingdata；私有持有
// GetTypeSize/FindNearestPower2静态公共件），stage4复用
// ra_reduce_common公共件。
// 承接域（IsCapable域门限，2026-11-04路由重设计）：(a)大Cpg域Cpg>8000（mix不支持，
// 本模板全量承接）；(b)小NG大Cpg分核域（NG<=核数/4且Cpg>=核数×2且单g>=128K元素）。
// 其余域回落mix(200)兜底；域内DoOpTiling不可行时按注册顺序回落；
// 支持任意CperG/HW/NG（stage1按HwFactor分块、stage2/stage3按CpgFactor分块）
// 计算划分4个stage：stage1 reduce HW得ds/db（NC分核、HW二分折叠分块）；
// stage2 NC reduce成NG（sum1/sum2）+ dgamma中间量 + c2/c3（NGLoop分核：[GFactor,CpgFactor]
// 数据块，Cpg二分折叠=轮，块末vector计算c2/c3落workspace）；stage3 计算dx（NGCpgLoop分核：
// [CpgFactor,HW]数据块，cpg切UB，rstd*gamma行驻留UB）；stage4 NC reduce成C（复用ra_reduce_common）
class GroupNormGradBatchGroupRecomputeTiling : public GroupNormGradTilingBase {
public:
    explicit GroupNormGradBatchGroupRecomputeTiling(gert::TilingContext* context) : GroupNormGradTilingBase(context) {}

protected:
    // 1、获取INPUT/OUTPUT/ATTR信息（含HxW/require开关解析与dtype合法性校验）
    ge::graphStatus GetShapeAttrsInfo() override;
    // 3、模板能力自判（平台sanity + 大Cpg域/小NG大Cpg分核域门限）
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
    // batch_group_recompute私有静态公共件（master无group_norm_grad_tiling_common.h，本模板私有持有；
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

    ge::graphStatus Stage1Tiling();
    ge::graphStatus Stage2Tiling();
    ge::graphStatus Stage3Tiling();
    ge::graphStatus Stage4Tiling();
    // 按精确分配口径计算stage1单NC块（factor行）的UB占用量（字节）
    int64_t Stage1FactorUbBytes(const int64_t factor, const int64_t hwAlign, const int64_t tTypeBytes,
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
    GroupNormGradBatchGroupRecomputeTilingData tilingData;
    // shape派生量
    int64_t NxG_ = 0;
    int64_t NxC_ = 0;
    // stage1（NC分核与HW二分折叠分块切分量）
    uint32_t stage1UsedCoreNum_ = 0;
    uint32_t stage1NcPerCore_ = 0;        // 主核处理的NC数量
    uint32_t stage1NcFactor_ = 0;         // NC方向标准块长度
    int64_t stage1HwFactor_ = 0;          // HW方向标准块长度（元素）
    int64_t stage1BasicBlockLoopCnt_ = 0; // HW方向主块数量（二分树）
    // stage2（NGLoop分核与G/Cpg方向切分量）
    uint32_t stage2UsedCoreNum_ = 0;
    uint32_t stage2NGLoopPerCore_ = 0;       // 主核处理NGLoop块数
    uint32_t stage2GFactor_ = 0;             // G方向标准块长度（blocksize对齐）
    uint32_t stage2CpgFactor_ = 0;           // Cpg方向标准块长度（2VL或VL）
    int64_t stage2CpgBasicBlockLoopCnt_ = 0; // Cpg方向主块数量（二分树）
    // stage3（NGCpgLoop分核与Cpg/HW方向切分量）
    uint32_t stage3UsedCoreNum_ = 0;
    uint32_t stage3NGCpgLoopPerCore_ = 0; // 主核处理NGCpg块数
    uint32_t stage3CpgFactor_ = 0;        // Cpg方向标准块长度
    int64_t stage3HwFactor_ = 0;          // HW方向标准块长度（2VL或VL）
    // stage4（ra_reduce_common）
    ra_reduce_common raReduce_;
    uint32_t stage4CoreUsed_ = 0;
    uint32_t stage4Mode_ = 1;
    // workspace（float元素数）
    int64_t workSpaceSize_ = 0;
    uint32_t modeKey_ = 620;
};

ge::graphStatus GroupNormGradBatchGroupRecomputeTiling::GetShapeAttrsInfo()
{
    // ---- 域外早退（多模板共存host开销最小化，2026-11-04 A5实测标定） ----
    // 本模板优先级120先于mix(200)兜底被尝试，域外case若走完整GetShapeAttrsInfo+
    // GetPlatformInfo+IsCapable才退出，mix兜底case每次执行白付全量解析（A5实测mix
    // 小case整体+1~2.5us、最深1.46×）——两个特性域门限只依赖dy shape三个维、
    // num_groups与compileInfo的totalCoreNum，域外直接GRAPH_PARAM_INVALID回落，
    // 判定与IsCapable逐字同口径（quick gate通过集==IsCapable通过集）
    do {
        auto quickInfo = context_->GetCompileInfo<GroupNormGradCompileInfo>();
        if (quickInfo == nullptr) {
            break; // compileInfo异常交由后续完整流程报错
        }
        auto quickShape = context_->GetInputShape(INPUT_IDX_DY);
        const int64_t* quickG = context_->GetAttrs()->GetAttrPointer<int64_t>(0);
        if (quickShape == nullptr || quickG == nullptr || *quickG <= 0) {
            break; // 入参异常交由后续完整流程报详细错误
        }
        auto dyQuick = quickShape->GetStorageShape();
        const int64_t quickN = dyQuick.GetDim(DIM0);
        const int64_t quickCpg = dyQuick.GetDim(DIM1) / (*quickG);
        int64_t quickHw = 1;
        for (uint32_t dimIdx = 2; dimIdx < dyQuick.GetDimNum(); dimIdx++) {
            quickHw *= dyQuick.GetDim(dimIdx);
        }
        const int64_t quickCoreNum = static_cast<int64_t>(quickInfo->totalCoreNum);
        const bool quickInDomain = quickCpg > RECOMPUTE_BIG_CPERG ||
                                   (quickN * (*quickG) <= quickCoreNum / 4 && quickCpg >= 2 * quickCoreNum &&
                                    quickCpg * quickHw >= RECOMPUTE_MIN_PER_G_ELEMS);
        if (!quickInDomain) {
            return ge::GRAPH_PARAM_INVALID; // 域外早退：跳过本模板，框架按优先级回落mix
        }
    } while (false);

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

    // dtype合法性：GetTypeSize对非法dtype已输出详细错误日志，受支持dtype集合为
    // float32/float16/bfloat16，直接失败
    OP_TILING_CHECK(
        GetTypeSize(context_, commonParams.tTypeStr) == 0 || GetTypeSize(context_, commonParams.uTypeStr) == 0,
        OP_LOGE(context_->GetNodeName(), "batch_group_recompute dtype not supported."), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

bool GroupNormGradBatchGroupRecomputeTiling::IsCapable()
{
    // 平台信息 sanity（compile info异常时不可用）
    if (commonParams.ubSizePlatForm == 0 || commonParams.coreNum == 0 || commonParams.blockSize == 0 ||
        commonParams.vectorLen == 0) {
        return false;
    }

    // ---- 模板定位域门限（2026-11-04 路由重设计：empty=100 → BatchGroupFullLoad=110
    // → 本模板120 → mix=200兜底，按模板特性划分case从属） ----
    // 本模板（stage1 NC分核 + stage2 NG分核 + stage3 NGCpg分核）只承接两个特性域：
    // (a) 大Cpg域：CPerG>8000——mix既有模板不支持（fuzz实测cpg 8192~65536全量128例
    //     旧mix基线INVALID_TILING），本模板CpgFactor/HwFactor分块全量承接；
    // (b) 小NG大Cpg分核域：NG<=核数/4且CPerG>=核数×2且单g工作量>=128K元素——
    //     stage2 NG分核/stage3 NGCpg分核的多核收益域（单g工作量下限防小形状误入：
    //     NG<=核数/4且Cpg>=核数×2但单g<128K的case实测1.1~1.7×劣化，归mix）。
    // 其余域（HW大=旧recompute域、hw1中cpg=旧g_full/c_full域、小形状=旧g_full域等）
    // 全部回落mix(200)兜底；域内DoOpTiling各stage分块预算不可行时同样按优先级回落mix。
    if (commonParams.CPerG > RECOMPUTE_BIG_CPERG) {
        return true;
    }
    if (NxG_ <= static_cast<int64_t>(commonParams.coreNum) / 4 &&
        commonParams.CPerG >= 2 * static_cast<int64_t>(commonParams.coreNum) &&
        commonParams.CPerG * commonParams.HxW >= RECOMPUTE_MIN_PER_G_ELEMS) {
        return true;
    }
    return false;
}

ge::graphStatus GroupNormGradBatchGroupRecomputeTiling::DoOpTiling()
{
    // 各stage分块预算不可行时GRAPH_PARAM_INVALID透传给注册路由（本模板优先级120先于mix，
    // 不可行时按注册顺序回落；HwFactor/factor上限内单行分块必然可载，此处为兜底）
    ge::graphStatus status = Stage1Tiling();
    OP_TILING_CHECK(status != ge::GRAPH_SUCCESS,
                    OP_LOGI(context_->GetNodeName(), "batch_group_recompute stage1 tiling status %d", status),
                    return status);

    status = Stage2Tiling();
    OP_TILING_CHECK(status != ge::GRAPH_SUCCESS,
                    OP_LOGI(context_->GetNodeName(), "batch_group_recompute stage2 tiling status %d", status),
                    return status);

    status = Stage3Tiling();
    OP_TILING_CHECK(status != ge::GRAPH_SUCCESS,
                    OP_LOGI(context_->GetNodeName(), "batch_group_recompute stage3 tiling status %d", status),
                    return status);

    status = Stage4Tiling();
    OP_TILING_CHECK(status != ge::GRAPH_SUCCESS,
                    OP_LOGI(context_->GetNodeName(), "batch_group_recompute stage4 tiling status %d", status),
                    return status);
    return ge::GRAPH_SUCCESS;
}

uint64_t GroupNormGradBatchGroupRecomputeTiling::GetTilingKey() const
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
    OP_LOGD(opName, "batch_group_recompute tilingKey = %lld.", tilingKey);
    return tilingKey;
}

ge::graphStatus GroupNormGradBatchGroupRecomputeTiling::GetWorkspaceSize()
{
    // workspace布局（float元素）：wsDs[NC] | wsDb[NC] | wsDgamma[NC] | c2[NG] | c3[NG]
    // （数据块单核完整处理，无跨核同步；c2/c3两行stage2块末vector计算写入，
    // stage3按ngIdx标量读回）
    workSpaceSize_ = WS_NC_BUF_COUNT * NxC_ + WS_NG_BUF_COUNT * NxG_;
    auto workspaces = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, workspaces);
    size_t usrWorkspaceSize = static_cast<size_t>(workSpaceSize_) * FLOAT_DTYPE_BYTES;
    workspaces[0] = commonParams.sysWorkspaceSize + usrWorkspaceSize;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GroupNormGradBatchGroupRecomputeTiling::PostTiling()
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
int64_t GroupNormGradBatchGroupRecomputeTiling::CalBasicBlockLoopCnt(const int64_t rounds)
{
    return (rounds <= CONST_ONE) ? rounds : FindNearestPower2(rounds);
}

// stage1：按精确分配口径计算单NC块（factor行）的UB占用量（字节）——dy/x搬入Que双buffer
// [factor,HwAlign](T) + ds/db乘法物化fp32数据块两份[factor,HwAlign] + 轮内reduce结果行 +
// LastReduceSum折叠临时[factor x 对齐foldPoint] + ds/db搬出Que双buffer[rowsAlign] +
// ds/db二分树cache [层数][rowsAlign]两份
int64_t GroupNormGradBatchGroupRecomputeTiling::Stage1FactorUbBytes(const int64_t factor, const int64_t hwAlign,
                                                                    const int64_t tTypeBytes,
                                                                    const int64_t cacheBufferCount,
                                                                    const int64_t reduceTmpStrideElems) const
{
    constexpr int64_t OUT_BUF_COUNT = 4;   // ds/db搬出Que（双buffer）
    constexpr int64_t CACHE_BUF_COUNT = 2; // ds/db二分树cache
    int64_t rowsAlign = Ops::Base::CeilAlign(factor, static_cast<int64_t>(commonParams.blockSize / FLOAT_DTYPE_BYTES));
    int64_t dyxBlockBytes = CONST_FOUR * factor * hwAlign * tTypeBytes;
    int64_t dsDbBlockBytes = CONST_TWO * factor * hwAlign * FLOAT_DTYPE_BYTES;
    int64_t rowBytes = (CONST_ONE + OUT_BUF_COUNT + CACHE_BUF_COUNT * cacheBufferCount) * rowsAlign * FLOAT_DTYPE_BYTES;
    int64_t tmpBytes = factor * reduceTmpStrideElems * FLOAT_DTYPE_BYTES;
    return dyxBlockBytes + dsDbBlockBytes + rowBytes + tmpBytes + UB_RESERVE_SIZE;
}

ge::graphStatus GroupNormGradBatchGroupRecomputeTiling::Stage1Tiling()
{
    // ---------- 基础输入量 ----------
    int64_t nc = NxC_;
    int64_t coreNum = static_cast<int64_t>(commonParams.coreNum);
    int64_t ubSize = static_cast<int64_t>(commonParams.ubSizePlatForm);
    int64_t tTypeBytes = GetTypeSize(context_, commonParams.tTypeStr);
    OP_TILING_CHECK(tTypeBytes == 0, OP_LOGE(context_->GetNodeName(), "Calculated tTypeBytes is zero"),
                    return ge::GRAPH_FAILED);
    int64_t tPerBlock = commonParams.blockSize / tTypeBytes;

    // ---------- NC分核 ----------
    // NC均分到各核：主核stage1NcPerCore行（尾核行数kernel侧派生），单核处理其NC行的完整HW
    stage1NcPerCore_ = static_cast<uint32_t>(Ops::Base::CeilDiv(nc, coreNum));
    stage1UsedCoreNum_ = static_cast<uint32_t>(Ops::Base::CeilDiv(nc, static_cast<int64_t>(stage1NcPerCore_)));

    // ---------- HW方向切分 ----------
    // 标准块HwFactor=min(HW,上限)，行距hwAlign=按T类型32B对齐（kernel侧派生量，仅参与预算）
    stage1HwFactor_ = std::min(commonParams.HxW, SPLIT_C_PER_G_HW_FACTOR_MAX);
    int64_t hwAlign = Ops::Base::CeilAlign(stage1HwFactor_, tPerBlock);

    // ---------- 二分折叠轮数（lngv3样式） ----------
    // 完整HW按HwFactor切成rounds轮，下发主块数量；折叠块数/尾块/cache层数与结果层kernel侧派生，
    // cache层数此处仅预算用
    int64_t rounds = Ops::Base::CeilDiv(commonParams.HxW, stage1HwFactor_);
    stage1BasicBlockLoopCnt_ = CalBasicBlockLoopCnt(rounds);
    int64_t cacheBufferCount = (stage1BasicBlockLoopCnt_ != 0) ?
                                   CONST_SIXTY_FOUR - __builtin_clzl(stage1BasicBlockLoopCnt_) :
                                   CONST_ONE;

    // ---------- LastReduceSum折叠临时行距 ----------
    // 主块数据块按行reduce的中间量行距：对齐foldPoint（foldPoint=不超过ceil(HwF/VL)的二次幂）
    int64_t reduceTmpStrideElems = Ops::Base::CeilAlign(
        FindNearestPower2(Ops::Base::CeilDiv(stage1HwFactor_, static_cast<int64_t>(commonParams.vectorLen))),
        static_cast<int64_t>(commonParams.blockSize / FLOAT_DTYPE_BYTES));

    // ---------- 切UB：NC块factor上界推导与校验 ----------
    // 每factor行的UB占用按系数除法粗解上界，再按精确分配口径自上而下校验，不可行则失败
    int64_t perFactorBytes = CONST_FOUR * hwAlign * tTypeBytes + CONST_TWO * hwAlign * FLOAT_DTYPE_BYTES +
                             reduceTmpStrideElems * FLOAT_DTYPE_BYTES +
                             (CONST_ONE + CONST_FOUR + CONST_TWO * cacheBufferCount) * FLOAT_DTYPE_BYTES;
    int64_t factor = (ubSize - UB_RESERVE_SIZE) / perFactorBytes;
    factor = std::min<int64_t>(factor, MAX_BLOCK_COUNT);
    while (factor > CONST_ONE &&
           Stage1FactorUbBytes(factor, hwAlign, tTypeBytes, cacheBufferCount, reduceTmpStrideElems) > ubSize) {
        factor--;
    }
    if (Stage1FactorUbBytes(factor, hwAlign, tTypeBytes, cacheBufferCount, reduceTmpStrideElems) > ubSize) {
        OP_LOGI(context_->GetNodeName(), "batch_group_recompute stage1 factor not feasible. HwFactor: %ld, HW: %ld",
                stage1HwFactor_, commonParams.HxW);
        return ge::GRAPH_PARAM_INVALID;
    }
    stage1NcFactor_ = static_cast<uint32_t>(factor);
    return ge::GRAPH_SUCCESS;
}

// stage2：按精确分配口径计算单GFactor的UB占用量（字节）——mean/rstd搬入Que双buffer[GFAlign] +
// meanF32/rstdF32行（cast/过渡目标，无条件分配）+ ds/db搬入Que双buffer[GF,CpgAlign]（主块/折叠块
// 即双buffer本体；CpgAlign为数据块行距=CeilAlign(CpgF,16)，factor特别小时按向上对齐后的尺寸分配）
// + dgamma搬出Que双buffer[GF,CpgAlign] + gamma搬入Que双buffer[GF,CpgAlign]（U类型）+
// ds/db二分树cache [层数][GFAlign]两份 + 轮内reduce结果行 + c2/c3搬出Que双buffer[GFAlign]
int64_t GroupNormGradBatchGroupRecomputeTiling::Stage2GFactorUbBytes(const int64_t gFactor,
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
ge::graphStatus GroupNormGradBatchGroupRecomputeTiling::Stage2Tiling()
{
    // ---------- 基础输入量 ----------
    int64_t coreNum = static_cast<int64_t>(commonParams.coreNum);
    int64_t ubSize = static_cast<int64_t>(commonParams.ubSizePlatForm);

    // ---------- CpgFactor两档候选（G/Cpg均为尾轴，按blocksize对齐切分） ----------
    // 候选：2VL与VL（均钳制到CperG，相同则只试一档）；GFactor对齐粒度同时满足fp32(8)与b16(16)
    int64_t cpgFactorCandidates[2] = {
        std::min(CONST_TWO * static_cast<int64_t>(commonParams.vectorLen), commonParams.CPerG),
        std::min(static_cast<int64_t>(commonParams.vectorLen), commonParams.CPerG)};
    stage2GFactor_ = 0;
    for (int64_t candIdx = 0; candIdx < 2; candIdx++) {
        int64_t cpgFactor = cpgFactorCandidates[candIdx];
        if (candIdx == 1 && cpgFactor == cpgFactorCandidates[0]) {
            break; // 两档相同（CperG<=VL），只试一档
        }

        // ---------- stage2整体无需计算：factor只需给出合法值 ----------
        if (!commonParams.dxIsRequire && !commonParams.dgammaIsRequire) {
            stage2CpgFactor_ = static_cast<uint32_t>(cpgFactor);
            stage2GFactor_ = 1;
            break;
        }

        // ---------- 切UB：GFactor上界推导与校验 ----------
        // 每GFactor系数除法粗解（fixed项单列），对齐粒度向下取整并钳制到G，
        // 再按精确分配口径自上而下校验（不可行则递减）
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
        OP_LOGI(context_->GetNodeName(), "batch_group_recompute stage2 factor not feasible. CPerG: %ld, G: %ld",
                commonParams.CPerG, commonParams.G);
        return ge::GRAPH_PARAM_INVALID;
    }

    // ---------- Cpg方向二分折叠轮数（lngv3样式） ----------
    // CperG按CpgFactor切成rounds轮，下发主块数量；折叠块数/尾块/cache层数与结果层kernel侧派生
    int64_t rounds = Ops::Base::CeilDiv(commonParams.CPerG, static_cast<int64_t>(stage2CpgFactor_));
    stage2CpgBasicBlockLoopCnt_ = CalBasicBlockLoopCnt(rounds);

    // ---------- NGLoop分核 ----------
    // N×G/GFactor个数据块均分各核：主核NGLoopPerCore块（尾核块数kernel侧派生）；
    // g方向非合轴分块，G尾块由kernel侧按stage2GLoopCnt定位
    int64_t gLoopCnt = Ops::Base::CeilDiv(commonParams.G, static_cast<int64_t>(stage2GFactor_));
    int64_t ngLoopBlocks = commonParams.N * gLoopCnt;
    int64_t ngLoopPerCore = Ops::Base::CeilDiv(ngLoopBlocks, coreNum);
    stage2NGLoopPerCore_ = static_cast<uint32_t>(ngLoopPerCore);
    stage2UsedCoreNum_ = static_cast<uint32_t>(Ops::Base::CeilDiv(ngLoopBlocks, ngLoopPerCore));
    return ge::GRAPH_SUCCESS;
}

// stage3：按精确分配口径计算单CpgFactor的UB占用量（字节）——dy/x/dx双buffer[CpgF,HwAlign] +
// gamma搬入Que双buffer[CpgFAlign]（U类型）+ rstd*gamma行[CpgFAlign]（cpg切UB，块内一次计算
// 块间复用，单buffer）
int64_t GroupNormGradBatchGroupRecomputeTiling::Stage3CpgFactorUbBytes(const int64_t cpgFactor,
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
// tiling切分两步：①先确定最大HW容量——以cpg名义基线（固定初始值64，CperG不足64砍半至
// 不大于CperG）按UB预算反解HW factor的2的幂档位（至少64、钳制到HW）；②已知hw档位后反向
// 算最大cpg——粗解钳CperG后按精确字节口径向下校验（CperG小于该值时整块取，不拆Cpg方向）
ge::graphStatus GroupNormGradBatchGroupRecomputeTiling::Stage3Tiling()
{
    // ---------- 基础输入量 ----------
    int64_t coreNum = static_cast<int64_t>(commonParams.coreNum);
    int64_t ubSize = static_cast<int64_t>(commonParams.ubSizePlatForm);
    int64_t tTypeBytes = GetTypeSize(context_, commonParams.tTypeStr);
    OP_TILING_CHECK(tTypeBytes == 0, OP_LOGE(context_->GetNodeName(), "Calculated tTypeBytes is zero"),
                    return ge::GRAPH_FAILED);
    int64_t tPerBlock = commonParams.blockSize / tTypeBytes;
    int64_t uTypeBytes = GetTypeSize(context_, commonParams.uTypeStr);

    // ---------- 第〇步：cpg名义基线（固定初始值64，CperG不足则砍半至不大于CperG） ----------
    // 基线仅用于第一步的hw档位反解（CperG极小时hw档相应放大），最终cpg在第二步按hw档反向最大化
    int64_t cpgBase = STAGE3_CPG_FACTOR_INIT;
    while (cpgBase > commonParams.CPerG) {
        cpgBase /= CONST_TWO;
    }

    // ---------- 第一步：最大HW容量（2的幂档位，至少64、钳制到HW） ----------
    // 字节口径与Stage3CpgFactorUbBytes一致：6*hwAlign*T*cpg + 2*cpgAlign*U + cpgAlign*4
    // （6=dy/x/dx三Que双buffer），以cpg基线反解hwAlign上限后取不超过上限的最大2的幂
    constexpr int64_t UB_COPIES_3 = 3; // x/dy/dx三份
    constexpr int64_t UB_COPIES_2 = 2; // 双buffer
    int64_t cpgAlignBase = Ops::Base::CeilAlign(cpgBase, STAGE3_CPG_ALIGN);
    int64_t hwAlignCap = (ubSize - UB_RESERVE_SIZE - cpgAlignBase * (UB_COPIES_2 * uTypeBytes + FLOAT_DTYPE_BYTES)) /
                         (UB_COPIES_3 * UB_COPIES_2 * cpgBase * tTypeBytes);
    int64_t hwFactor = (hwAlignCap >= CONST_ONE) ? FindNearestPower2(hwAlignCap + CONST_ONE) : CONST_ONE;
    hwFactor = std::min(std::max(hwFactor, STAGE3_HW_FACTOR_MIN), commonParams.HxW);
    int64_t hwAlign = Ops::Base::CeilAlign(hwFactor, tPerBlock);

    // ---------- 第二步：已知hw档位反向算最大cpg ----------
    // 系数除法粗解（忽略cpg<16时的对齐差）钳制到CperG，再按Stage3CpgFactorUbBytes精确口径
    // 向下校验，得到该hw档下能放下的最大cpg（CperG小于该值时整块取，不拆Cpg方向）
    int64_t perCpgBytes = UB_COPIES_3 * UB_COPIES_2 * hwAlign * tTypeBytes + CONST_TWO * uTypeBytes + FLOAT_DTYPE_BYTES;
    int64_t cpgFactor = std::min(commonParams.CPerG, (ubSize - UB_RESERVE_SIZE) / perCpgBytes);
    while (cpgFactor > CONST_ONE && Stage3CpgFactorUbBytes(cpgFactor, hwAlign) + UB_RESERVE_SIZE > ubSize) {
        cpgFactor--;
    }
    if (Stage3CpgFactorUbBytes(cpgFactor, hwAlign) + UB_RESERVE_SIZE > ubSize) {
        OP_LOGI(context_->GetNodeName(), "batch_group_recompute stage3 factor not feasible. HwFactor: %ld, HW: %ld",
                hwFactor, commonParams.HxW);
        return ge::GRAPH_PARAM_INVALID;
    }
    stage3CpgFactor_ = static_cast<uint32_t>(cpgFactor);
    stage3HwFactor_ = hwFactor;

    // ---------- NGCpgLoop分核 ----------
    // N×G×Cpg/CpgFactor个数据块均分各核：主核NGCpgLoopPerCore块（尾核块数kernel侧派生）；
    // Cpg尾块由kernel侧按stage3CpgLoopCnt定位
    int64_t cpgLoopCnt = Ops::Base::CeilDiv(commonParams.CPerG, static_cast<int64_t>(stage3CpgFactor_));
    int64_t ngcpgLoopBlocks = NxG_ * cpgLoopCnt;
    int64_t ngcpgLoopPerCore = Ops::Base::CeilDiv(ngcpgLoopBlocks, coreNum);
    stage3NGCpgLoopPerCore_ = static_cast<uint32_t>(ngcpgLoopPerCore);
    stage3UsedCoreNum_ = static_cast<uint32_t>(Ops::Base::CeilDiv(ngcpgLoopBlocks, ngcpgLoopPerCore));
    return ge::GRAPH_SUCCESS;
}

// stage4：NC reduce成C，复用ra_reduce_common（mode1不可行时落mode2，非本mode字段置0）
ge::graphStatus GroupNormGradBatchGroupRecomputeTiling::Stage4Tiling()
{
    // ---------- ra_reduce公共件参数 ----------
    // 输出C总长（workspace行宽）、reduce的N数量（workspace行数）、输出dtype字节数
    RaReduceCommonParam raParam;
    raParam.c = commonParams.C;
    raParam.reduceNCnt = commonParams.N;
    raParam.elemSize = GetTypeSize(context_, commonParams.uTypeStr);
    // 本部分被允许使用的UB预算：对半分再双buffer，块对齐
    raParam.ubAllowedSize = static_cast<uint32_t>(
        (static_cast<int64_t>(commonParams.ubSizePlatForm) / 2 / 2 / commonParams.blockSize) * commonParams.blockSize);
    raParam.coreNum = commonParams.coreNum;     // 可用核数
    raParam.blockSize = commonParams.blockSize; // UB搬运对齐块大小

    // ---------- NC reduce切分（mode1不可行时落mode2，非本mode字段置0） ----------
    OP_TILING_CHECK(NCreduceTiling(raParam, raReduce_) != ge::GRAPH_SUCCESS,
                    OP_LOGI(context_->GetNodeName(), "batch_group_recompute stage4 not capable"),
                    return ge::GRAPH_PARAM_INVALID);
    stage4CoreUsed_ = raReduce_.get_coreNum();
    stage4Mode_ = raReduce_.get_ReduceMode();
    return ge::GRAPH_SUCCESS;
}

void GroupNormGradBatchGroupRecomputeTiling::SetTilingData()
{
    tilingData.cPerGBase.set_N(commonParams.N);                                         // N
    tilingData.cPerGBase.set_C(commonParams.C);                                         // C
    tilingData.cPerGBase.set_G(commonParams.G);                                         // G
    tilingData.cPerGBase.set_HW(commonParams.HxW);                                      // H*W
    tilingData.cPerGBase.set_ubSize(static_cast<int32_t>(commonParams.ubSizePlatForm)); // 平台UB大小
    tilingData.cPerGBase.set_dxIsRequire(commonParams.dxIsRequire ? 1 : 0);             // dx是否需要计算
    tilingData.cPerGBase.set_dgammaIsRequire(commonParams.dgammaIsRequire ? 1 : 0);     // dgamma是否需要计算
    tilingData.cPerGBase.set_dbetaIsRequire(commonParams.dbetaIsRequire ? 1 : 0);       // dbeta是否需要计算
    tilingData.cPerGBase.set_stage1UsedCoreNum(stage1UsedCoreNum_);                     // stage1使用的核数
    tilingData.cPerGBase.set_stage2UsedCoreNum(stage2UsedCoreNum_);                     // stage2使用的核数
    tilingData.cPerGBase.set_stage3UsedCoreNum(stage3UsedCoreNum_);                     // stage3使用的核数

    tilingData.cPerGStage1.set_stage1NcPerCore(stage1NcPerCore_);                      // stage1主核处理NC数量
    tilingData.cPerGStage1.set_stage1NcFactor(stage1NcFactor_);                        // stage1 NC方向标准块
    tilingData.cPerGStage1.set_stage1HwFactor(static_cast<uint32_t>(stage1HwFactor_)); // HW方向标准块
    tilingData.cPerGStage1.set_stage1BasicBlockLoopCnt(
        static_cast<uint32_t>(stage1BasicBlockLoopCnt_)); // HW方向主块数量

    tilingData.cPerGStage2.set_stage2NGLoopPerCore(stage2NGLoopPerCore_); // stage2主核NGLoop块数
    tilingData.cPerGStage2.set_stage2GFactor(stage2GFactor_);             // G方向标准块
    tilingData.cPerGStage2.set_stage2CpgFactor(stage2CpgFactor_);         // Cpg方向标准块
    tilingData.cPerGStage2.set_stage2CpgBasicBlockLoopCnt(
        static_cast<uint32_t>(stage2CpgBasicBlockLoopCnt_)); // Cpg方向主块数量

    tilingData.cPerGStage3.set_stage3NGCpgLoopPerCore(stage3NGCpgLoopPerCore_);        // stage3主核NGCpg块数
    tilingData.cPerGStage3.set_stage3CpgFactor(stage3CpgFactor_);                      // Cpg方向标准块
    tilingData.cPerGStage3.set_stage3HwFactor(static_cast<uint32_t>(stage3HwFactor_)); // HW方向标准块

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

void GroupNormGradBatchGroupRecomputeTiling::PrintTilingData()
{
    OP_LOGD(opName, "N:                       %ld.", commonParams.N);
    OP_LOGD(opName, "C:                       %ld.", commonParams.C);
    OP_LOGD(opName, "G:                       %ld.", commonParams.G);
    OP_LOGD(opName, "HxW:                     %ld.", commonParams.HxW);
    OP_LOGD(opName, "NxG:                     %ld.", NxG_);
    OP_LOGD(opName, "dxIsRequire:             %d.", commonParams.dxIsRequire);
    OP_LOGD(opName, "dgammaIsRequire:         %d.", commonParams.dgammaIsRequire);
    OP_LOGD(opName, "dbetaIsRequire:          %d.", commonParams.dbetaIsRequire);
    OP_LOGD(opName, "stage1UsedCoreNum:       %d.", stage1UsedCoreNum_);
    OP_LOGD(opName, "stage1NcPerCore:         %d.", stage1NcPerCore_);
    OP_LOGD(opName, "stage1NcFactor:          %d.", stage1NcFactor_);
    OP_LOGD(opName, "stage1HwFactor:          %ld.", stage1HwFactor_);
    OP_LOGD(opName, "stage1BasicBlockLoopCnt: %ld.", stage1BasicBlockLoopCnt_);
    OP_LOGD(opName, "stage2UsedCoreNum:       %d.", stage2UsedCoreNum_);
    OP_LOGD(opName, "stage2NGLoopPerCore:     %d.", stage2NGLoopPerCore_);
    OP_LOGD(opName, "stage2GFactor:           %d.", stage2GFactor_);
    OP_LOGD(opName, "stage2CpgFactor:         %d.", stage2CpgFactor_);
    OP_LOGD(opName, "stage2CpgBasicBlockLoopCnt: %ld.", stage2CpgBasicBlockLoopCnt_);
    OP_LOGD(opName, "stage3UsedCoreNum:       %d.", stage3UsedCoreNum_);
    OP_LOGD(opName, "stage3NGCpgLoopPerCore:  %d.", stage3NGCpgLoopPerCore_);
    OP_LOGD(opName, "stage3CpgFactor:         %d.", stage3CpgFactor_);
    OP_LOGD(opName, "stage3HwFactor:          %ld.", stage3HwFactor_);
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
// 注册 BatchGroupRecompute 模板 tiling（优先级120：BatchGroupFullLoad=110之后、mix=200兜底之前——
// 只承接大Cpg域(Cpg>8000)与小NG大Cpg分核域，其余回落mix）
REGISTER_TILING_TEMPLATE("GroupNormGrad", GroupNormGradBatchGroupRecomputeTiling, 120);
} // namespace optiling
