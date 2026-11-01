/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file group_norm_grad_g_full_load_perf_tiling_arch35.cpp
 * \brief gFullLoadPerf模板（小CPG×小HW域FuseStage123）tiling（优先级110，tilingKey 631~635）：
 * 承接名义门限CPerG<=128且HxW<=128（两轴各自判定）且NG<=2M（empty=100空tensor兜底之后、
 * bigNG=120之前）。真正准入为UB精确口径校验自然拒绝：g批全加载（[gF,CpgAlign]各块）放不下则
 * gFactor收缩到1，仍放不下返回GRAPH_PARAM_INVALID，框架按优先级自动回落bigNG/mix兜底。
 * kernel主体为FuseStage123架构（bigNG的stage1~stage3融合为单loop：每核NGLoop块loop，块=
 * [fusedGFactor]组，块内一遍完成ds/db→dgamma/dbeta→sum1/sum2→c2/c3→dx；per-g tile按
 * fusedCpgChunk行Cpg方向分块搬运），stage4复用ra_reduce_common公共件做dgamma/dbeta的N轴
 * reduce。
 * tiling职责（bigNG stage2样式）：fusedCpgChunk（单tile buffer按fp32字节基准不超TILE_CAP_BYTES）
 * →fusedGFactor三重上限（UB精确口径最大值 ∩ G ∩ 并行度上限G/ceil(coreNum/N)）→NGLoop分核
 * （N×G/GFactor个数据块均分各核，主核fusedNGLoopPerCore块、尾核块数kernel侧派生）→派生量
 * 下发（各轴对齐行距gF/Cpg的Block与HW、fusedGLoopCnt/fusedGTailBlockLen、sInv按最终gFactor
 * 算好下发，kernel侧零派生计算；行距统一Block对齐——矢量VL跨步尾段由mask正确处理）；
 * stage4的ra_reduce按公共件入参预算切分（ubAllowedSize按平台全量UB）。
 * workspace布局（float元素）：wsDb[NC] | wsDg[NC]（stage4的[N][C]输入约定）。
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
// 名义门限（2026-10-30晚扩域拍板）：CPerG<=128且HxW<=8→128（两轴各自判定，名义域）；
// 真正准入为DoOpTiling内UB精确口径校验（g批全加载[gF,CpgAlign]各块放不下则gFactor一路
// 收缩到1，仍放不下返回GRAPH_PARAM_INVALID，框架按优先级自动回落bigNG(120)/mix兜底）
constexpr int64_t SMALL_GROUP_SIMT_CPG_MAX = 128;
constexpr int64_t SMALL_GROUP_SIMT_HW_MAX = 128;
// per-g tile的Cpg方向分块行数上限推导口径：单tile buffer（fp32字节基准）不超过该值
constexpr int64_t TILE_CAP_BYTES = 8 * 1024;
// NG上限（组数保护：超大数据（NG千万级）在大L同门限下应走bigNG；该门限内总工作量
// NG*L*~8 ops 有界）
constexpr int64_t SMALL_GROUP_SIMT_NG_MAX = 2 * 1024 * 1024;
// G/Cpg方向blocksize对齐粒度（元素，与kernel侧GF_CPG_ALIGN_ELEMS一致）：同时满足fp32(8)
// 与b16(16)的32B对齐
constexpr int64_t FUSED_GF_ALIGN = 16;
// UB预留（与bigNG同款：pool分配余量）
constexpr uint32_t UB_RESERVE_SIZE = 1024;
// workspace段数：wsDb/wsDg两段[NC]（stage4输入）
constexpr int64_t WS_NC_BUF_COUNT = 2;
constexpr int64_t CONST_ONE = 1;
// UB份数口径（与kernel侧Init的buffer分配逐项对应）
constexpr int64_t UB_COPIES_1 = 1;  // 单buffer
constexpr int64_t UB_COPIES_2 = 2;  // 双buffer
constexpr int64_t UB_COPIES_4 = 4;  // 双队列×双buffer
} // namespace

// gFullLoadPerf模板 tiling（优先级110，tilingKey 631~635）：小CPG×小HW域FuseStage123。
// 独立模板实现（不与mix/full_load/bigNG系列共用tilingdata），stage4复用ra_reduce_common。
// 覆盖范围：CPerG<=8 && HxW<=8（两轴各自判定）&& NG<=2M（非空输入；门限外回落bigNG）。
// 计算划分2段：FuseStage（融合stage1~3：per-g ds/db→dgamma/dbeta→sum1/sum2→c2/c3→dx，
// NGLoop分核） + stage4（NC reduce成C，复用ra_reduce_common）
class GroupNormGradGFullLoadPerfTiling : public GroupNormGradTilingBase {
public:
    explicit GroupNormGradGFullLoadPerfTiling(gert::TilingContext* context) : GroupNormGradTilingBase(context) {}

protected:
    // 1、获取INPUT/OUTPUT/ATTR信息（含HxW/require开关解析与dtype合法性校验）
    ge::graphStatus GetShapeAttrsInfo() override;
    // 3、模板能力自判（小CPG×小HW门限；平台sanity）
    bool IsCapable() override;
    // 4、计算数据切分TilingData（FuseStage的gFactor与NGLoop分核 + stage4的ra_reduce切分）
    ge::graphStatus DoOpTiling() override;
    // 6、计算TilingKey（630 + dtype组合后缀）
    uint64_t GetTilingKey() const override;
    // 7、计算Workspace大小（wsDb[NC] | wsDg[NC]）
    ge::graphStatus GetWorkspaceSize() override;
    // 8、保存Tiling数据
    ge::graphStatus PostTiling() override;

private:
    // dtype字节数（fp32=4/fp16=2/bf16=2；非法dtype输出详细错误日志并返回0；与bigNG同源）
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

    void SetTilingData();
    void PrintTilingData();
    // 按精确分配口径计算FuseStage单gFactor的UB占用量（字节，与kernel侧Init的buffer分配
    // 逐项一致）
    int64_t FusedGFactorUbBytes(const int64_t gFactor) const;

private:
    const char* opName = "GroupNormGrad";
    GroupNormGradGFullLoadPerfTilingData tilingData;
    // shape派生量
    int64_t NxG_ = 0;
    int64_t NxC_ = 0;
    // FuseStage切分（NGLoop分核：主核fusedNGLoopPerCore_块，尾核块数kernel侧派生）
    uint32_t fusedUsedCoreNum_ = 0;
    uint32_t fusedGFactor_ = 0;
    uint32_t fusedNGLoopPerCore_ = 0;
    uint32_t fusedCpgChunk_ = 0;
    // 派生量下发（kernel侧零派生计算；按最终gFactor与shape算好，与FusedGFactorUbBytes口径一致）
    int64_t fusedGFactorAlignBlock_ = 0;
    int64_t fusedGLoopCnt_ = 0;
    int64_t fusedGTailBlockLen_ = 0;
    int64_t fusedCpgAlignBlock_ = 0;
    int64_t fusedHwAlign_ = 0;
    float sInv_ = 1.0f;
    // stage4（ra_reduce_common）
    ra_reduce_common raReduce_;
    uint32_t stage4UsedCoreNum_ = 0;
    // workspace（float元素数）
    int64_t workSpaceSize_ = 0;
    uint32_t modeKey_ = 640;
};

ge::graphStatus GroupNormGradGFullLoadPerfTiling::GetShapeAttrsInfo()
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

    // dtype合法性：GetTypeSize对非法dtype已输出详细错误日志，受支持dtype集合为
    // float32/float16/bfloat16，直接失败
    OP_TILING_CHECK(
        GetTypeSize(context_, commonParams.tTypeStr) == 0 || GetTypeSize(context_, commonParams.uTypeStr) == 0,
        OP_LOGE(context_->GetNodeName(), "g_full_load_perf dtype not supported."), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

bool GroupNormGradGFullLoadPerfTiling::IsCapable()
{
    // 平台信息 sanity（compile info异常时不可用）
    if (commonParams.ubSizePlatForm == 0 || commonParams.coreNum == 0 || commonParams.blockSize == 0 ||
        commonParams.vectorLen == 0) {
        return false;
    }

    // 架构门限：本模板仅在DAV_3510/DAV_5102验证（其余regbase架构回落bigNG/mix既有模板，
    // 避免未验证路径）
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context_->GetPlatformInfo());
    auto npuArch = ascendcPlatform.GetCurNpuArch();
    if (npuArch != NpuArch::DAV_3510 && npuArch != NpuArch::DAV_5102) {
        return false;
    }

    // 承接名义门限：CPerG<=128 && HxW<=128（两轴各自判定），NG<=2M组数保护；门限内放不下由
    // DoOpTiling的UB校验自然拒绝（返回失败，框架自动回落bigNG/mix，不影响既有路由）
    if (commonParams.CPerG > SMALL_GROUP_SIMT_CPG_MAX || commonParams.HxW > SMALL_GROUP_SIMT_HW_MAX) {
        return false;
    }
    // 融合VF（tile级ds/db行归约）的两段式上限：HxW<=2*VL（单段/两段装载乘归约；支持架构
    // VL>=64即2VL>=128覆盖全门限域，其余架构回落bigNG/mix不影响正确性）
    if (commonParams.HxW > 2 * static_cast<int64_t>(commonParams.vectorLen)) {
        return false;
    }
    if (NxG_ > SMALL_GROUP_SIMT_NG_MAX) {
        return false;
    }
    return true;
}

// 按精确分配口径计算FuseStage单gFactor的UB占用量（字节，与kernel侧Init的buffer分配逐项
// 一致；行距统一block对齐——矢量VL跨步的尾段由mask正确处理，无需VL对齐分配）：per-g dy/x
// tile双buffer + dx tile双buffer(dx) + mean/rstd双buffer[U]与fp32行(dgamma||dx) + gamma双
// buffer[U]与fp32块(dx) + dgamma/db块双buffer + ds/db块 + sum1/sum2与
// c2/c3行(dx) + LastReduceSum折叠临时占位[VecLen]
int64_t GroupNormGradGFullLoadPerfTiling::FusedGFactorUbBytes(const int64_t gFactor) const
{
    int64_t tTypeBytes = GetTypeSize(context_, commonParams.tTypeStr);
    int64_t uTypeBytes = GetTypeSize(context_, commonParams.uTypeStr);
    // 行距统一block对齐（与kernel侧逐字对齐；矢量VL跨步的尾段由mask正确处理）
    int64_t fusedGFactorAlignBlock = Ops::Base::CeilAlign(gFactor, FUSED_GF_ALIGN);
    int64_t fusedCpgAlignBlock = Ops::Base::CeilAlign(commonParams.CPerG, FUSED_GF_ALIGN);
    int64_t hwAlign = Ops::Base::CeilAlign(commonParams.HxW, commonParams.blockSize / tTypeBytes);
    // per-g tile的分块行数（fp32字节基准，单buffer不超TILE_CAP_BYTES）
    int64_t chunkCap = TILE_CAP_BYTES / (hwAlign * FLOAT_DTYPE_BYTES);
    // HW>1时chunk一律切到批容量（tile跨整g行拼接：Cpg=1为[g批,HwAlign]G轴g批、Cpg>1为
    // [gPerTile*Cpg,HwAlign]多g整批——GM的[gF,Cpg,HW]块跨g整块连续，一次CopyIn抵多g；
    // chunkCap<CPerG时自动等价单g分块）；HW=1且g行跨距32B整倍数（Cpg*tTypeBytes%blockSize==0，
    // 融合VF flat批LoadAlign逐g行对齐前提）切(gF,Cpg)flat元素批——均同预算同记账；HW=1未对齐
    // 域与Cpg=1且HW=1交叉域维持C轴per-g chunk
    int64_t cpgChunk = (commonParams.HxW > CONST_ONE ||
                        (commonParams.HxW == CONST_ONE && commonParams.CPerG > CONST_ONE &&
                         (commonParams.CPerG * tTypeBytes) % commonParams.blockSize == 0)) ?
                           chunkCap : std::min(commonParams.CPerG, chunkCap);
    if (cpgChunk < CONST_ONE) {
        cpgChunk = CONST_ONE;
    }
    // per-g tile队列：dy/x双buffer×2队列 + dx双buffer(dx)（分块后[fusedCpgChunk,HwAlign]，
    // 共(4+dx?2)份buffer——此处曾按3份少算导致cpg=128实际分配超UB）
    int64_t bytes = (UB_COPIES_4 + (commonParams.dxIsRequire ? UB_COPIES_2 : 0)) * cpgChunk * hwAlign *
                    tTypeBytes;
    // mean/rstd：U行双buffer×2队列 + fp32行×2（gFAlignBlock统一口径；dgamma或dx才消费）
    if (commonParams.dgammaIsRequire || commonParams.dxIsRequire) {
        bytes += UB_COPIES_4 * fusedGFactorAlignBlock * uTypeBytes;
        bytes += UB_COPIES_2 * fusedGFactorAlignBlock * FLOAT_DTYPE_BYTES;
    }
    // gamma：U块双buffer[gF,CpgAlignBlock] + fp32块[gF,CpgAlignBlock]统一口径（dx才消费）
    if (commonParams.dxIsRequire) {
        bytes += UB_COPIES_2 * gFactor * fusedCpgAlignBlock * uTypeBytes;
        bytes += gFactor * fusedCpgAlignBlock * FLOAT_DTYPE_BYTES;
        // sum1/sum2 + c2/c3行（gFAlignBlock统一口径）
        bytes += UB_COPIES_4 * fusedGFactorAlignBlock * FLOAT_DTYPE_BYTES;
    }
    // dgamma/db块双buffer（各自require）
    if (commonParams.dgammaIsRequire) {
        bytes += UB_COPIES_2 * gFactor * fusedCpgAlignBlock * FLOAT_DTYPE_BYTES;
    }
    if (commonParams.dbetaIsRequire) {
        bytes += UB_COPIES_2 * gFactor * fusedCpgAlignBlock * FLOAT_DTYPE_BYTES;
    }
    // ds/db块（tile级ds/db行和由融合VF直接写块，无物化tile）
    bytes += UB_COPIES_2 * gFactor * fusedCpgAlignBlock * FLOAT_DTYPE_BYTES;
    // LastReduceSum折叠临时占位
    bytes += static_cast<int64_t>(commonParams.vectorLen) * FLOAT_DTYPE_BYTES;
    return bytes;
}

ge::graphStatus GroupNormGradGFullLoadPerfTiling::DoOpTiling()
{
    // ---------- 基础输入量 ----------
    int64_t coreNum = static_cast<int64_t>(commonParams.coreNum);
    int64_t ubSize = static_cast<int64_t>(commonParams.ubSizePlatForm);
    int64_t tTypeBytes = GetTypeSize(context_, commonParams.tTypeStr);
    int64_t uTypeBytes = GetTypeSize(context_, commonParams.uTypeStr);
    // Cpg方向块行距（block对齐，与FusedGFactorUbBytes/kernel侧一致；矢量VL尾段由mask处理）
    int64_t fusedCpgAlignBlock = Ops::Base::CeilAlign(commonParams.CPerG, FUSED_GF_ALIGN);
    int64_t hwAlign = Ops::Base::CeilAlign(commonParams.HxW, commonParams.blockSize / tTypeBytes);

    // ---------- fusedCpgChunk：per-g tile的分块行数（fp32字节基准；Cpg=1且HW>1为G轴g批，
    // Cpg>1且HW=1为(gF,Cpg)flat元素批） ----------
    int64_t chunkCap = TILE_CAP_BYTES / (hwAlign * FLOAT_DTYPE_BYTES);
    // HW>1时chunk一律切到批容量（tile跨整g行拼接：Cpg=1为[g批,HwAlign]G轴g批、Cpg>1为
    // [gPerTile*Cpg,HwAlign]多g整批——GM的[gF,Cpg,HW]块跨g整块连续，一次CopyIn抵多g；
    // chunkCap<CPerG时自动等价单g分块）；HW=1且g行跨距32B整倍数（Cpg*tTypeBytes%blockSize==0，
    // 融合VF flat批LoadAlign逐g行对齐前提）切(gF,Cpg)flat元素批——均同预算同记账；HW=1未对齐
    // 域与Cpg=1且HW=1交叉域维持C轴per-g chunk
    int64_t cpgChunk = (commonParams.HxW > CONST_ONE ||
                        (commonParams.HxW == CONST_ONE && commonParams.CPerG > CONST_ONE &&
                         (commonParams.CPerG * tTypeBytes) % commonParams.blockSize == 0)) ?
                           chunkCap : std::min(commonParams.CPerG, chunkCap);
    if (cpgChunk < CONST_ONE) {
        cpgChunk = CONST_ONE;
    }
    fusedCpgChunk_ = static_cast<uint32_t>(cpgChunk);

    // ---------- fusedGFactor：UB最大可行 ∩ G ∩ 并行度上限 ----------
    // 每gFactor系数粗解（fixed项单列，tile按分块后口径），对齐粒度向下取整并钳制到G，再按
    // 精确分配口径自上而下校验（不可行则递减；bigNG Stage2Tiling样式）
    int64_t perGfBytes = 0;
    if (commonParams.dgammaIsRequire || commonParams.dxIsRequire) {
        perGfBytes += UB_COPIES_4 * uTypeBytes + UB_COPIES_2 * FLOAT_DTYPE_BYTES;
    }
    if (commonParams.dxIsRequire) {
        perGfBytes += UB_COPIES_2 * fusedCpgAlignBlock * uTypeBytes + fusedCpgAlignBlock *
                      FLOAT_DTYPE_BYTES + UB_COPIES_4 * FLOAT_DTYPE_BYTES;
    }
    if (commonParams.dgammaIsRequire) {
        perGfBytes += UB_COPIES_2 * fusedCpgAlignBlock * FLOAT_DTYPE_BYTES;
    }
    if (commonParams.dbetaIsRequire) {
        perGfBytes += UB_COPIES_2 * fusedCpgAlignBlock * FLOAT_DTYPE_BYTES;
    }
    perGfBytes += UB_COPIES_2 * fusedCpgAlignBlock * FLOAT_DTYPE_BYTES;
    int64_t fixedBytes = (UB_COPIES_4 + (commonParams.dxIsRequire ? UB_COPIES_2 : 0)) * cpgChunk * hwAlign *
                              tTypeBytes + static_cast<int64_t>(commonParams.vectorLen) * FLOAT_DTYPE_BYTES;
    int64_t gFactor = (ubSize - UB_RESERVE_SIZE - fixedBytes) / perGfBytes;
    if (gFactor >= FUSED_GF_ALIGN) {
        gFactor = gFactor / FUSED_GF_ALIGN * FUSED_GF_ALIGN;
    }
    gFactor = std::min(gFactor, commonParams.G);
    // 并行度上限：N×ceil(G/gF) ≥ coreNum（每n至少ceil(coreNum/N)个g块；钳制后块数仍保证
    // N×ceil(coreNum/N) ≥ coreNum）
    int64_t gBlocksPerN = Ops::Base::CeilDiv(coreNum, commonParams.N);
    if (gBlocksPerN > CONST_ONE) {
        gFactor = std::min(gFactor, std::max(CONST_ONE, commonParams.G / gBlocksPerN));
    }
    // 精确口径校验（递减；gF/Cpg的Block对齐台阶项在此兜底）
    while (gFactor >= CONST_ONE && FusedGFactorUbBytes(gFactor) + UB_RESERVE_SIZE > ubSize) {
        gFactor--;
    }
    OP_TILING_CHECK(gFactor < CONST_ONE,
                    OP_LOGI(context_->GetNodeName(), "g_full_load_perf fused gFactor not feasible. CPerG: %ld, G: %ld",
                            commonParams.CPerG, commonParams.G),
                    return ge::GRAPH_PARAM_INVALID);
    fusedGFactor_ = static_cast<uint32_t>(gFactor);

    // ---------- 派生量下发（kernel侧零派生计算）：G方向派生 + 各轴对齐行距 + sInv ----------
    // 各量按最终gFactor计算；Cpg/HW行距复用DoOpTiling开头的同口径局部量
    fusedGLoopCnt_ = Ops::Base::CeilDiv(commonParams.G, gFactor);
    fusedGTailBlockLen_ = commonParams.G % gFactor;
    fusedGFactorAlignBlock_ = Ops::Base::CeilAlign(gFactor, FUSED_GF_ALIGN);
    fusedCpgAlignBlock_ = fusedCpgAlignBlock;
    fusedHwAlign_ = hwAlign;
    sInv_ = 1.0f / static_cast<float>(commonParams.CPerG * commonParams.HxW);

    // ---------- NGLoop分核 ----------
    // N×G/GFactor个数据块均分各核：主核fusedNGLoopPerCore块（尾核块数kernel侧派生）；
    // g方向非合轴分块，G尾块由kernel侧按fusedGLoopCnt定位
    int64_t ngLoopBlocks = commonParams.N * fusedGLoopCnt_;
    int64_t ngLoopPerCore = Ops::Base::CeilDiv(ngLoopBlocks, coreNum);
    fusedNGLoopPerCore_ = static_cast<uint32_t>(ngLoopPerCore);
    fusedUsedCoreNum_ = static_cast<uint32_t>(Ops::Base::CeilDiv(ngLoopBlocks, ngLoopPerCore));

    // ---------- stage4（NC reduce成C，复用ra_reduce_common公共件） ----------
    // 输出C总长（workspace行宽）、reduce的N数量（workspace行数）、输出dtype字节数；
    // UB预算按平台全量UB对半分再双buffer，块对齐（bigNG stage4同款，无SIMT DataCache预留）
    RaReduceCommonParam raParam;
    raParam.c = commonParams.C;
    raParam.reduceNCnt = commonParams.N;
    raParam.elemSize = GetTypeSize(context_, commonParams.uTypeStr);
    raParam.ubAllowedSize =
        static_cast<uint32_t>((ubSize / 2 / 2 / commonParams.blockSize) * commonParams.blockSize);
    raParam.coreNum = commonParams.coreNum;
    raParam.blockSize = commonParams.blockSize;
    OP_TILING_CHECK(NCreduceTiling(raParam, raReduce_) != ge::GRAPH_SUCCESS,
                    OP_LOGI(context_->GetNodeName(), "g_full_load_perf stage4 not capable"),
                    return ge::GRAPH_PARAM_INVALID);
    stage4UsedCoreNum_ = raReduce_.get_coreNum();
    return ge::GRAPH_SUCCESS;
}

uint64_t GroupNormGradGFullLoadPerfTiling::GetTilingKey() const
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
    OP_LOGD(opName, "g_full_load_perf tilingKey = %lld.", tilingKey);
    return tilingKey;
}

ge::graphStatus GroupNormGradGFullLoadPerfTiling::GetWorkspaceSize()
{
    // workspace布局（float元素）：wsDb[NC] | wsDg[NC]（FuseStage块内直写，stage4按[N][C]行读）
    workSpaceSize_ = WS_NC_BUF_COUNT * NxC_;
    auto workspaces = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, workspaces);
    size_t usrWorkspaceSize = static_cast<size_t>(workSpaceSize_) * FLOAT_DTYPE_BYTES;
    workspaces[0] = commonParams.sysWorkspaceSize + usrWorkspaceSize;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GroupNormGradGFullLoadPerfTiling::PostTiling()
{
    SetTilingData();
    PrintTilingData();
    // blockDim覆盖FuseStage与stage4两者的用核数
    uint32_t blockDim = std::max(fusedUsedCoreNum_, stage4UsedCoreNum_);
    context_->SetBlockDim(blockDim);
    // kernel含SyncAll（FuseStage→stage4的工作区交换），必须schedule mode 1
    context_->SetScheduleMode(1);
    tilingData.SaveToBuffer(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity());
    context_->GetRawTilingData()->SetDataSize(tilingData.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

void GroupNormGradGFullLoadPerfTiling::SetTilingData()
{
    tilingData.gFullLoadPerfBase.set_N(commonParams.N);
    tilingData.gFullLoadPerfBase.set_C(commonParams.C);
    tilingData.gFullLoadPerfBase.set_G(commonParams.G);
    tilingData.gFullLoadPerfBase.set_HW(commonParams.HxW);
    tilingData.gFullLoadPerfBase.set_ubSize(static_cast<int32_t>(commonParams.ubSizePlatForm));
    tilingData.gFullLoadPerfBase.set_dxIsRequire(commonParams.dxIsRequire ? 1 : 0);
    tilingData.gFullLoadPerfBase.set_dgammaIsRequire(commonParams.dgammaIsRequire ? 1 : 0);
    tilingData.gFullLoadPerfBase.set_dbetaIsRequire(commonParams.dbetaIsRequire ? 1 : 0);
    tilingData.gFullLoadPerfBase.set_fusedUsedCoreNum(fusedUsedCoreNum_);
    tilingData.gFullLoadPerfBase.set_fusedGFactor(fusedGFactor_);
    tilingData.gFullLoadPerfBase.set_fusedNGLoopPerCore(fusedNGLoopPerCore_);
    tilingData.gFullLoadPerfBase.set_fusedCpgChunk(fusedCpgChunk_);
    tilingData.gFullLoadPerfBase.set_fusedGFactorAlignBlock(static_cast<uint32_t>(fusedGFactorAlignBlock_));
    tilingData.gFullLoadPerfBase.set_fusedGLoopCnt(static_cast<uint32_t>(fusedGLoopCnt_));
    tilingData.gFullLoadPerfBase.set_fusedGTailBlockLen(static_cast<uint32_t>(fusedGTailBlockLen_));
    tilingData.gFullLoadPerfBase.set_fusedCpgAlignBlock(static_cast<uint32_t>(fusedCpgAlignBlock_));
    tilingData.gFullLoadPerfBase.set_fusedHwAlign(static_cast<uint32_t>(fusedHwAlign_));
    tilingData.gFullLoadPerfBase.set_sInv(sInv_);

    // stage4公共件切分量逐字段拷贝（tilingData.raReduceCommon初值为全0，不拷贝则kernel侧
    // stage4读到N=0/C=0直接空转，dgamma/dbeta不落盘）
    tilingData.raReduceCommon.set_N(raReduce_.get_N());
    tilingData.raReduceCommon.set_C(raReduce_.get_C());
    tilingData.raReduceCommon.set_CPerCore(raReduce_.get_CPerCore());
    tilingData.raReduceCommon.set_CTailCore(raReduce_.get_CTailCore());
    tilingData.raReduceCommon.set_coreNum(raReduce_.get_coreNum());
    tilingData.raReduceCommon.set_CFactorAlign(raReduce_.get_CFactorAlign());
    tilingData.raReduceCommon.set_ReduceMode(raReduce_.get_ReduceMode());
    tilingData.raReduceCommon.set_binaryAddQuotient(raReduce_.get_binaryAddQuotient());
    tilingData.raReduceCommon.set_binaryAddK(raReduce_.get_binaryAddK());
    tilingData.raReduceCommon.set_BasicBlock(raReduce_.get_BasicBlock());
    tilingData.raReduceCommon.set_ResultCacheId(raReduce_.get_ResultCacheId());
    tilingData.raReduceCommon.set_NFactor(raReduce_.get_NFactor());
    tilingData.raReduceCommon.set_cacheBufferCount(raReduce_.get_cacheBufferCount());
}

void GroupNormGradGFullLoadPerfTiling::PrintTilingData()
{
    OP_LOGD(opName, "g_full_load_perf N:                 %ld.", commonParams.N);
    OP_LOGD(opName, "g_full_load_perf C:                 %ld.", commonParams.C);
    OP_LOGD(opName, "g_full_load_perf G:                 %ld.", commonParams.G);
    OP_LOGD(opName, "g_full_load_perf HW:                %ld.", commonParams.HxW);
    OP_LOGD(opName, "g_full_load_perf CPerG:             %ld.", commonParams.CPerG);
    OP_LOGD(opName, "g_full_load_perf ubSize:            %ld.", static_cast<int64_t>(commonParams.ubSizePlatForm));
    OP_LOGD(opName, "g_full_load_perf dxIsRequire:       %d.", commonParams.dxIsRequire ? 1 : 0);
    OP_LOGD(opName, "g_full_load_perf dgammaIsRequire:   %d.", commonParams.dgammaIsRequire ? 1 : 0);
    OP_LOGD(opName, "g_full_load_perf dbetaIsRequire:    %d.", commonParams.dbetaIsRequire ? 1 : 0);
    OP_LOGD(opName, "g_full_load_perf fusedUsedCoreNum:  %u.", fusedUsedCoreNum_);
    OP_LOGD(opName, "g_full_load_perf fusedGFactor:      %u.", fusedGFactor_);
    OP_LOGD(opName, "g_full_load_perf fusedNGLoopPerCore:%u.", fusedNGLoopPerCore_);
    OP_LOGD(opName, "g_full_load_perf fusedCpgChunk:     %u.", fusedCpgChunk_);
    OP_LOGD(opName, "g_full_load_perf fusedGFactorAlignBlock: %ld.", fusedGFactorAlignBlock_);
    OP_LOGD(opName, "g_full_load_perf fusedGLoopCnt:          %ld.", fusedGLoopCnt_);
    OP_LOGD(opName, "g_full_load_perf fusedGTailBlockLen:     %ld.", fusedGTailBlockLen_);
    OP_LOGD(opName, "g_full_load_perf fusedCpgAlignBlock:     %ld.", fusedCpgAlignBlock_);
    OP_LOGD(opName, "g_full_load_perf fusedHwAlign:           %ld.", fusedHwAlign_);
    OP_LOGD(opName, "g_full_load_perf sInv:                  %f.", sInv_);
    OP_LOGD(opName, "g_full_load_perf stage4UsedCoreNum: %u.", stage4UsedCoreNum_);
}

// 注册 gFullLoadPerf 模板 tiling（优先级110：empty=100空tensor兜底之后、bigNG=120之前，
// 小CPG×小HW极小组场景由本类接管，门限外回落bigNG/mix）
REGISTER_TILING_TEMPLATE("GroupNormGrad", GroupNormGradGFullLoadPerfTiling, 110);
} // namespace optiling
