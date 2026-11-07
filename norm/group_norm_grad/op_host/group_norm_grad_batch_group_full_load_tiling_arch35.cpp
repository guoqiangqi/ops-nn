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
 * \file group_norm_grad_batch_group_full_load_tiling_arch35.cpp
 * \brief BatchGroupFullLoad模板 tiling（tilingKey 641~645，FuseStage123 新方案，2026-11-05 重写）
 * 路由链：empty(100) → 本模板(110) → BatchGroupRecompute(120) → mix(200)兜底。
 * 准入完全由"cpg×hw 全载能力"决定（无 NG/HxW/Cpg 名义门限）：单 g 的 (Cpg,HW) 与 gFactor 批的
 * dy/x/dx tile、ds/db/gamma 块与 mean/rstd/sum/c2/c3 行、HW/Cpg 折叠临时全部可入 UB
 * 且 gFactor>=1；放不下即 GRAPH_PARAM_INVALID 透传注册路由按优先级回落。
 * tiling 职责（kernel 侧零派生计算）：
 *   1) 全载 UB 口径按 gFactor 单调，二分求解最大可行 gFactor；再按多核收益收缩块大小——
 *      取满足 N×ceil(G/gFactor)>=coreNum 的最大块（最小到 1，减到 1 仍不满核则不再收缩）；
 *   2) 派生 gLoopCnt/gTailBlockLen/ngLoopPerCore/usedCoreNum、各轴行距与折叠临时账务；
 *   3) stage4（NC reduce 成 C）复用 ra_reduce_common 公共件，入参直传。
 * workspace布局（float元素）：wsDb[NC] | wsDg[NC]（stage4的[N][C]输入约定）。
 */
#include "group_norm_grad_tiling.h"
#include "group_norm_grad_tiling_common.h"
#include "op_host/tiling_templates_registry.h"

namespace optiling {
namespace {
constexpr uint32_t FLOAT_DTYPE_BYTES = 4;
// 受支持最小dtype字节数（fp16/bf16同为2B）：G/Cpg对齐粒度=blockSize/该值（A5为16），
// 受支持dtype中粒度最大，保证任意dtype行首32B对齐
constexpr uint32_t FLOAT16_DTYPE_BYTES = 2;
// UB 预留：pool 分配余量（与 batch_group_recompute 同款）
constexpr uint32_t UB_RESERVE_SIZE = 1024;
// workspace 段数：wsDb/wsDg 两段 [NC]（stage4 输入）
constexpr int64_t WS_NC_BUF_COUNT = 2;
constexpr int64_t CONST_ONE = 1;
constexpr int64_t CONST_TWO = 2;
constexpr int64_t CONST_FOUR = 4;
} // namespace

// BatchGroupFullLoad模板 tiling（优先级110，tilingKey 641~645）：cpg×hw 全载域。
// 独立模板实现（不与 mix/BatchGroupRecompute 系列共用 tilingdata），静态公共件用
// group_norm_grad_tiling_common.h，stage4 复用 ra_reduce_common 公共件。
// 计算划分 2 段：FuseStage（stage1~3 融合单遍：dy/x 搬入一次驻留 UB，ds/db→dgamma/dbeta→
// sum1/sum2→c2/c3→dx） + stage4（NC reduce 成 C）
class GroupNormGradBatchGroupFullLoadTiling : public GroupNormGradTilingBase {
public:
    explicit GroupNormGradBatchGroupFullLoadTiling(gert::TilingContext* context) : GroupNormGradTilingBase(context) {}

protected:
    // 1、获取INPUT/OUTPUT/ATTR信息：复用基类（HxW/require 开关解析与 InputCheck/ParamsCheck 收敛在基类）
    // 3、模板能力自判（shape 能力由 DoOpTiling 的全载 UB 口径精确判定）
    bool IsCapable() override;
    // 4、计算数据切分TilingData（全载 gFactor 二分求解 + 派生量下发 + stage4 切分）
    ge::graphStatus DoOpTiling() override;
    // 6、计算TilingKey（640 + dtype组合后缀）
    uint64_t GetTilingKey() const override;
    // 7、计算Workspace大小（wsDb[NC] | wsDg[NC]）
    ge::graphStatus GetWorkspaceSize() override;
    // 8、保存Tiling数据
    ge::graphStatus PostTiling() override;

private:
    ge::graphStatus FuseStageTiling();
    ge::graphStatus Stage4Tiling();
    // FuseStage：按精确分配口径计算单块（gFactor个g）的UB占用量（字节）——布局派生量由
    // FuseStageTiling 开头一次求解，本函数只按gFactor线性折算，供二分求解（对gFactor单调）
    int64_t FuseStageUbBytes(const int64_t gFactor) const;
    void SetTilingData();
    void PrintTilingData();

private:
    const char* opName = "GroupNormGrad";
    GroupNormGradBatchGroupFullLoadTilingData tilingData;
    // 布局派生（FuseStageTiling 开头一次求解，FuseStageUbBytes 全程复用）
    int64_t hwAlign_ = 0;            // tile 行距（相邻行首的元素间隔）
    int64_t cpgAlign_ = 0;           // 块行分配对齐
    int64_t cpgRowStride_ = 0;       // 块内相邻行首的元素间隔（Cpg==1 的扁平块为 1）
    int64_t hwFoldPoint_ = 0;        // HW 折叠逻辑点数（每行折叠部分和个数，0=不折叠）
    int64_t hwReduceTmpBuffer_ = 0;  // HW 归约折叠临时的行距（0=不折叠）
    int64_t cpgReduceTmpBuffer_ = 0; // Cpg 归约折叠临时的行距（0=不折叠）
    // FuseStage 切分（最终档）
    int64_t usedCoreNum_ = 0;
    int64_t gFactor_ = 0;
    int64_t gFactorAlign_ = 0;
    int64_t gLoopCnt_ = 0;
    int64_t gTailBlockLen_ = 0;
    int64_t ngLoopPerCore_ = 0;
    int64_t ngLoopTailCore_ = 0; // 尾核 NGLoop 块数（=总块数-主核块数×(参与核数-1)）
    uint32_t blockElems_ = 0;
    uint32_t hwFoldTmpElems_ = 0;
    uint32_t cpgFoldTmpElems_ = 0;
    float sInv_ = 1.0f;
    // stage4（ra_reduce_common 公共件）计算结果载体（计算阶段不触碰 tilingdata 结构体）
    RaReduceCommonComputeParam raReduce_;
    int64_t stage4UsedCoreNum_ = 0;
    // workspace（float 元素数）
    int64_t workSpaceSize_ = 0;
    uint32_t modeKey_ = 640; // tilingKey 基座（+dtype 组合后缀 1~5）
};

bool GroupNormGradBatchGroupFullLoadTiling::IsCapable()
{
    // 不做架构判断：TilingGroupNormGrad 已按 isRegBase 收敛，只有 regbase 架构（DAV_3510/5102/9201/9202/
    // 5162，即 arch35 内核产品）会进入注册路由，与 empty/BatchGroupRecompute/mix 同口径；
    // shape 能力由 DoOpTiling 的全载 UB 口径精确判定（放不下返回 PARAM_INVALID，框架按注册优先级回落
    // batch_group_recompute(120)/mix(200)）
    return true;
}

// FuseStage：按精确分配口径计算单块（gFactor个g）的UB占用量（字节）——dy/x/dx搬入搬出Que双buffer
// [gF*Cpg,hwAlign](T，末尾GUARD_ELEMS满寄存器读保护；ds融合在stage1 VF内不物化) + gamma块U与fp32块
// （dx）+ mean/rstd的U行与fp32行（dgamma||dx）+ sum1/sum2/c2/c3行（dx）+ dgamma/db搬出Que双buffer
// （各自require）+ ds/db块（无条件驻留）+ HW/Cpg折叠临时
int64_t GroupNormGradBatchGroupFullLoadTiling::FuseStageUbBytes(const int64_t gFactor) const
{
    // ---------- dtype字节数与require开关 ----------
    int64_t tTypeBytes = GetTypeSize(context_, commonParams.tTypeStr);
    int64_t uTypeBytes = GetTypeSize(context_, commonParams.uTypeStr);

    // ---------- 块行对齐粒度（元素）：同时满足fp32(8)与b16(16)行首32B对齐 ----------
    int64_t fp16PerBlock = static_cast<int64_t>(commonParams.blockSize / FLOAT16_DTYPE_BYTES);

    // ---------- 单块tile（dy/x/dx，深度2）：HW==1为[gF,cpgAlign]，HW>1为[gF*Cpg,hwAlign] ----------
    // 末尾留一个矢量寄存器的元素数（fp32域=commonParams.vectorLenElems，与kernel侧GUARD_ELEMS=VecLen_同口径）：
    // tile装载走整寄存器LoadAlign/LoadUnAlign，末块也按整寄存器读出，最多越过逻辑末尾一个VL
    // HW==1：块为 [gF, cpgAlign]（尾轴对齐，与 ds/db/gamma 块同布局）；HW>1：[gF*Cpg, hwAlign]
    int64_t tileElems = (commonParams.HxW == CONST_ONE) ? (gFactor * cpgAlign_) :
                                                          (gFactor * commonParams.CPerG * hwAlign_);
    int64_t tileBytes = (tileElems + static_cast<int64_t>(commonParams.vectorLenElems)) * tTypeBytes;

    // ---------- 块形buffer（[gF,CpgAlign]）：gamma块U/fp32块、ds块、db块、dgamma/db搬出块 ----------
    int64_t gFactorCpgAlignElems = gFactor * cpgAlign_;
    int64_t gFactorCpgAlignF32Bytes = gFactorCpgAlignElems * FLOAT_DTYPE_BYTES;

    // ---------- G方向行向量buffer（[gFactorAlign]）：mean/rstd的U行与fp32行、sum1/sum2/c2/c3行 ----------
    int64_t gFactorAlign = Ops::Base::CeilAlign(gFactor, fp16PerBlock); // 单条gF行向量buffer的G方向行距
    int64_t gFactorAlignF32Bytes = gFactorAlign * FLOAT_DTYPE_BYTES;

    // dy/x 无条件搬运（ds/db 无条件计算），各深度2
    int64_t bytes = CONST_FOUR * tileBytes;
    // ds/db 块无条件驻留
    bytes += CONST_TWO * gFactorCpgAlignF32Bytes;
    // mean/rstd（stage2 dgamma 与 stage3 dx 需要）：U行各双份（MTE2双发），fp32行属计算流各一份
    if (commonParams.dgammaIsRequire || commonParams.dxIsRequire) {
        bytes += CONST_FOUR * gFactorAlign * uTypeBytes + CONST_TWO * gFactorAlignF32Bytes;
    }
    if (commonParams.dxIsRequire) {
        bytes += CONST_TWO * tileBytes; // dx深度2
        // gamma：U块双份（MTE2双发）；fp32块属计算流（cast目标），一份
        bytes += CONST_TWO * gFactorCpgAlignElems * uTypeBytes + gFactorCpgAlignF32Bytes;
        bytes += CONST_FOUR * gFactorAlignF32Bytes; // sum1/sum2 + c2/c3
    }
    // dgamma/db搬出块，各自require，各深度2
    int64_t outBlockNum = (commonParams.dgammaIsRequire ? CONST_ONE : 0) +
                          (commonParams.dbetaIsRequire ? CONST_ONE : 0);
    bytes += CONST_TWO * outBlockNum * gFactorCpgAlignF32Bytes;
    // 折叠临时（与kernel侧同口径：不需要折叠时为[VecLen]占位，仅保持传参非空）
    if (commonParams.HxW > CONST_ONE) {
        // 折叠行距恒定、行间无洞 → 整块 gF*Cpg 行一次折叠写完
        int64_t hwFoldRows = gFactor * commonParams.CPerG;
        // 固定按两份算（融合双流的 ds/db 部分和并驻；单流路径复用前半份）
        int64_t hwFoldTmpElems = (hwReduceTmpBuffer_ > 0) ? (CONST_TWO * hwFoldRows * hwReduceTmpBuffer_) :
                                                            static_cast<int64_t>(commonParams.vectorLenElems);
        bytes += hwFoldTmpElems * FLOAT_DTYPE_BYTES;
    }
    if (commonParams.dxIsRequire && commonParams.CPerG > CONST_ONE) {
        int64_t cpgFoldTmpElems = (cpgReduceTmpBuffer_ > 0) ? (gFactor * cpgReduceTmpBuffer_) :
                                                              static_cast<int64_t>(commonParams.vectorLenElems);
        bytes += cpgFoldTmpElems * FLOAT_DTYPE_BYTES;
    }
    return bytes;
}

// FuseStage tiling：布局派生 → 全载 UB 口径二分求最大 gFactor → 并行度上限 → 派生量下发 → NGLoop 分核
ge::graphStatus GroupNormGradBatchGroupFullLoadTiling::FuseStageTiling()
{
    // ---------- 基础输入量 ----------
    int64_t hw = commonParams.HxW;
    int64_t cPerG = commonParams.CPerG;
    int64_t vlElems = static_cast<int64_t>(commonParams.vectorLenElems); // 一个VReg的元素数（fp32域，A5=64）
    int64_t tTypeBytes = GetTypeSize(context_, commonParams.tTypeStr);
    OP_TILING_CHECK(tTypeBytes == 0, OP_LOGE(context_->GetNodeName(), "Calculated tTypeBytes is zero"),
                    return ge::GRAPH_FAILED);
    int64_t tPerBlock = commonParams.blockSize / tTypeBytes;
    int64_t f32PerBlock = static_cast<int64_t>(commonParams.blockSize / FLOAT_DTYPE_BYTES);
    int64_t fp16PerBlock = static_cast<int64_t>(commonParams.blockSize / FLOAT16_DTYPE_BYTES);
    int64_t ubSize = static_cast<int64_t>(commonParams.ubSizePlatForm);
    int64_t coreNum = static_cast<int64_t>(commonParams.coreNum);

    // ---------- tile行距（hwAlign）：HW 一律向上对齐到 32B 整元素数 ----------
    // 全部布局的行首地址因此恒 32B 对齐（cpgAlign 同样是 32B 整），VF 侧只需对齐原语，
    // 不再存在“行距取真实 HW”的 flat 布局与非对齐装载；HW==1 时 tile 为 [gF, cpgAlign]，无行距概念
    if (hw == CONST_ONE) {
        hwAlign_ = CONST_ONE;
    } else {
        hwAlign_ = Ops::Base::CeilAlign(hw, tPerBlock);
    }

    // ---------- 块行分配对齐与块行距 ----------
    // cpgAlign=块行分配对齐（CeilAlign(Cpg,blockSize/2B)，同时满足fp32(8)与b16(16)行首32B对齐）；
    // cpgRowStride=块内相邻两行行首的元素间隔：默认=cpgAlign；Cpg==1时整块是扁平[gF]，行距取1
    cpgAlign_ = Ops::Base::CeilAlign(cPerG, fp16PerBlock);
    cpgRowStride_ = (cPerG == CONST_ONE) ? CONST_ONE : cpgAlign_;

    // ---------- HW/Cpg二分折叠临时行距（kernel侧hwReduceTmpBuf/cpgReduceTmpBuf的行距） ----------
    // foldPoint=严格小于ceil(轴长/VL)的最大2的幂（与LastReduceSum同口径），收尾走SmallR需
    // foldPoint<=2VL（UB墙下已自然限制，此处防御兜底），超限本模板不承接
    hwFoldPoint_ = 0;
    hwReduceTmpBuffer_ = 0;
    if (hw > CONST_TWO * vlElems) {
        hwFoldPoint_ = FindNearestPower2(Ops::Base::CeilDiv(hw, vlElems));
        OP_TILING_CHECK(hwFoldPoint_ > CONST_TWO * vlElems,
                        OP_LOGI(context_->GetNodeName(), "batch_group_full_load HW fold 2VL limit. HxW: %ld", hw),
                        return ge::GRAPH_PARAM_INVALID);
        hwReduceTmpBuffer_ = Ops::Base::CeilAlign(hwFoldPoint_, f32PerBlock);
    }
    cpgReduceTmpBuffer_ = 0;
    if (cPerG > CONST_TWO * vlElems) {
        int64_t cpgFoldPoint = FindNearestPower2(Ops::Base::CeilDiv(cPerG, vlElems));
        OP_TILING_CHECK(cpgFoldPoint > CONST_TWO * vlElems,
                        OP_LOGI(context_->GetNodeName(), "batch_group_full_load Cpg fold 2VL limit. CPerG: %ld", cPerG),
                        return ge::GRAPH_PARAM_INVALID);
        cpgReduceTmpBuffer_ = Ops::Base::CeilAlign(cpgFoldPoint, f32PerBlock);
    }

    // ---------- 全载能力：二分求解最大可行 gFactor（FuseStageUbBytes对gFactor单调） ----------
    int64_t lo = CONST_ONE;
    int64_t hi = commonParams.G;
    int64_t maxGroupNum = 0;
    while (lo <= hi) {
        int64_t mid = lo + (hi - lo) / CONST_TWO;
        if (FuseStageUbBytes(mid) + UB_RESERVE_SIZE <= ubSize) {
            maxGroupNum = mid;
            lo = mid + CONST_ONE;
        } else {
            hi = mid - CONST_ONE;
        }
    }
    // 单g都放不下：本模板不承接（回落 batch_group_recompute(120)/mix(200)）
    OP_TILING_CHECK(
        maxGroupNum < CONST_ONE,
        OP_LOGI(context_->GetNodeName(),
                "batch_group_full_load full-load not feasible. CPerG: %ld, HxW: %ld, ubSize: %ld", cPerG, hw, ubSize),
        return ge::GRAPH_PARAM_INVALID);

    // ---------- 并行度：按多核收益收缩G方向数据块大小 ----------
    // 判据 N×ceil(G/gFactor) >= coreNum（NGLoop块数铺满核）；ceil(G/g) 对 g 单调不增 → 满足判据
    // 的 g 构成前缀，二分取其中最大的块（块越大单块开销摊薄越好）；块最小到 1——减到 1 仍铺不满
    // 核时不再收缩（核数比总块数还多，多核收益已到顶）
    int64_t paraLo = CONST_ONE;
    int64_t paraHi = maxGroupNum;
    gFactor_ = CONST_ONE;
    while (paraLo <= paraHi) {
        int64_t mid = paraLo + (paraHi - paraLo) / CONST_TWO;
        if (commonParams.N * Ops::Base::CeilDiv(commonParams.G, mid) >= coreNum) {
            gFactor_ = mid;
            paraLo = mid + CONST_ONE;
        } else {
            paraHi = mid - CONST_ONE;
        }
    }

    // ---------- NGLoop 分核：N×gLoopCnt 个数据块均分各核 ----------
    // 主核取 ngLoopPerCore 块、尾核取余量块（余量<ngLoopPerCore），参与核数=usedCoreNum
    gLoopCnt_ = Ops::Base::CeilDiv(commonParams.G, gFactor_);
    gTailBlockLen_ = commonParams.G % gFactor_;
    int64_t ngLoopBlocks = commonParams.N * gLoopCnt_;
    ngLoopPerCore_ = Ops::Base::CeilDiv(ngLoopBlocks, coreNum);
    usedCoreNum_ = Ops::Base::CeilDiv(ngLoopBlocks, ngLoopPerCore_);
    ngLoopTailCore_ = ngLoopBlocks - ngLoopPerCore_ * (usedCoreNum_ - CONST_ONE);

    // ---------- 派生量下发（kernel侧零派生计算） ----------
    gFactorAlign_ = Ops::Base::CeilAlign(gFactor_, fp16PerBlock);
    blockElems_ = static_cast<uint32_t>(gFactor_ * cpgAlign_);
    // 折叠临时：HW轴融合双流折叠需ds/db两份部分和（各 整块行数×折叠收尾行距；折叠行距恒定，
    // 行间无洞，故整块一次折叠写完）；不折叠走SmallR不消费，[VecLen]占位
    int64_t hwFoldRows = gFactor_ * cPerG;
    hwFoldTmpElems_ = static_cast<uint32_t>(hwReduceTmpBuffer_ > 0 ? CONST_TWO * hwFoldRows * hwReduceTmpBuffer_ :
                                                                     vlElems);
    cpgFoldTmpElems_ = static_cast<uint32_t>(cpgReduceTmpBuffer_ > 0 ? gFactor_ * cpgReduceTmpBuffer_ : vlElems);
    sInv_ = 1.0f / static_cast<float>(cPerG * hw);
    return ge::GRAPH_SUCCESS;
}

// stage4：NC reduce 成 C（dgamma/dbeta 两流），复用 ra_reduce_common 公共件——全量 UB/全量核/
// VL/blockSize 与两流 require 经 prepare 直传，流数感知的预算切分收敛在 NCreduceTiling 内部
ge::graphStatus GroupNormGradBatchGroupFullLoadTiling::Stage4Tiling()
{
    RaReduceCommonPrepareParam raParam;
    raParam.c = commonParams.C;
    raParam.reduceNCnt = commonParams.N;
    raParam.elemSize = GetTypeSize(context_, commonParams.uTypeStr);
    raParam.ubSize = static_cast<uint32_t>(commonParams.ubSizePlatForm);
    raParam.coreNum = commonParams.coreNum;
    raParam.blockSize = commonParams.blockSize;
    raParam.vectorLenElems = commonParams.vectorLenElems;
    raParam.isReqDgamma = commonParams.dgammaIsRequire;
    raParam.isReqDbeta = commonParams.dbetaIsRequire;
    OP_TILING_CHECK(NCreduceTiling(raParam, raReduce_) != ge::GRAPH_SUCCESS,
                    OP_LOGI(context_->GetNodeName(), "batch_group_full_load stage4 not capable"),
                    return ge::GRAPH_PARAM_INVALID);
    stage4UsedCoreNum_ = raReduce_.coreNum;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GroupNormGradBatchGroupFullLoadTiling::DoOpTiling()
{
    // 各段切分不可行时 GRAPH_PARAM_INVALID 透传给注册路由（本模板优先级 110 先于
    // BatchGroupRecompute/mix，不可行时按注册顺序回落）
    ge::graphStatus status = FuseStageTiling();
    OP_TILING_CHECK(status != ge::GRAPH_SUCCESS,
                    OP_LOGI(context_->GetNodeName(), "batch_group_full_load fuse stage tiling status %d", status),
                    return status);
    status = Stage4Tiling();
    OP_TILING_CHECK(status != ge::GRAPH_SUCCESS,
                    OP_LOGI(context_->GetNodeName(), "batch_group_full_load stage4 tiling status %d", status),
                    return status);
    return ge::GRAPH_SUCCESS;
}

uint64_t GroupNormGradBatchGroupFullLoadTiling::GetTilingKey() const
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
    OP_LOGD(opName, "batch_group_full_load tilingKey = %lld.", tilingKey);
    return tilingKey;
}

ge::graphStatus GroupNormGradBatchGroupFullLoadTiling::GetWorkspaceSize()
{
    // workspace 布局（float 元素）：wsDb[NC] | wsDg[NC]（FuseStage 块内直写，stage4 按 [N][C] 行读）
    workSpaceSize_ = WS_NC_BUF_COUNT * (commonParams.N * commonParams.C);
    auto workspaces = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, workspaces);
    size_t usrWorkspaceSize = static_cast<size_t>(workSpaceSize_) * FLOAT_DTYPE_BYTES;
    workspaces[0] = commonParams.sysWorkspaceSize + usrWorkspaceSize;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GroupNormGradBatchGroupFullLoadTiling::PostTiling()
{
    SetTilingData();
    PrintTilingData();
    // blockDim 覆盖 FuseStage 与 stage4 两者的用核数
    uint32_t blockDim = static_cast<uint32_t>(std::max(usedCoreNum_, stage4UsedCoreNum_));
    context_->SetBlockDim(blockDim);
    // kernel 含 SyncAll（FuseStage→stage4 的工作区交换），必须 schedule mode 1
    context_->SetScheduleMode(1);
    tilingData.SaveToBuffer(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity());
    context_->GetRawTilingData()->SetDataSize(tilingData.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

void GroupNormGradBatchGroupFullLoadTiling::SetTilingData()
{
    // ---------- shape 与 require 开关 ----------
    tilingData.batchGroupFullLoadBase.set_N(commonParams.N);                                         // N
    tilingData.batchGroupFullLoadBase.set_C(commonParams.C);                                         // C
    tilingData.batchGroupFullLoadBase.set_G(commonParams.G);                                         // G（组数）
    tilingData.batchGroupFullLoadBase.set_HW(commonParams.HxW);                                      // H*W
    tilingData.batchGroupFullLoadBase.set_ubSize(static_cast<int32_t>(commonParams.ubSizePlatForm)); // 平台UB字节数
    tilingData.batchGroupFullLoadBase.set_dxIsRequire(commonParams.dxIsRequire ? 1 : 0);             // 是否需要dx
    tilingData.batchGroupFullLoadBase.set_dgammaIsRequire(commonParams.dgammaIsRequire ? 1 : 0); // 是否需要dgamma
    tilingData.batchGroupFullLoadBase.set_dbetaIsRequire(commonParams.dbetaIsRequire ? 1 : 0);   // 是否需要dbeta

    // ---------- 分核 ----------
    tilingData.batchGroupFullLoadBase.set_usedCoreNum(static_cast<uint32_t>(usedCoreNum_));       // 参与核数
    tilingData.batchGroupFullLoadBase.set_ngLoopPerCore(static_cast<uint32_t>(ngLoopPerCore_));   // 主核块数
    tilingData.batchGroupFullLoadBase.set_ngLoopTailCore(static_cast<uint32_t>(ngLoopTailCore_)); // 尾核块数

    // ---------- 各轴长度、方向块大小与buffer行距/容量 ----------
    // G轴
    tilingData.batchGroupFullLoadBase.set_gFactor(static_cast<uint32_t>(gFactor_));           // 单块g数
    tilingData.batchGroupFullLoadBase.set_gFactorAlign(static_cast<uint32_t>(gFactorAlign_)); // gF行距（块对齐）
    tilingData.batchGroupFullLoadBase.set_gLoopCnt(static_cast<uint32_t>(gLoopCnt_));         // G方向块数
    tilingData.batchGroupFullLoadBase.set_gTailBlockLen(static_cast<uint32_t>(gTailBlockLen_)); // G尾块g数
    // HW轴
    tilingData.batchGroupFullLoadBase.set_hwFactorAlign(static_cast<uint32_t>(hwAlign_)); // tile行距
    // Cpg轴
    tilingData.batchGroupFullLoadBase.set_cpgFactorAlign(static_cast<uint32_t>(cpgRowStride_)); // 块行距
    tilingData.batchGroupFullLoadBase.set_blockElems(blockElems_); // 块形buffer元素容量

    // ---------- 归约折叠临时账务 ----------
    tilingData.batchGroupFullLoadBase.set_hwFoldPoint(static_cast<uint32_t>(hwFoldPoint_)); // HW折叠逻辑点数
    tilingData.batchGroupFullLoadBase.set_hwFoldPointAlign(static_cast<uint32_t>(hwReduceTmpBuffer_)); // HW折叠行距
    tilingData.batchGroupFullLoadBase.set_cpgFoldPointAlign(static_cast<uint32_t>(cpgReduceTmpBuffer_)); // Cpg折叠行距
    tilingData.batchGroupFullLoadBase.set_hwFoldTmpElems(hwFoldTmpElems_);   // HW折叠临时元素数
    tilingData.batchGroupFullLoadBase.set_cpgFoldTmpElems(cpgFoldTmpElems_); // Cpg折叠临时元素数

    // ---------- c2/c3 系数 ----------
    tilingData.batchGroupFullLoadBase.set_sInv(sInv_); // 1/(Cpg*HW)
    // stage4：计算结果经专职函数一次性落盘（tilingData.raReduceCommon 初值为全 0，不落盘则 kernel
    // 侧 stage4 读到 N=0/C=0 直接空转，dgamma/dbeta 不落盘；非本 mode 字段置 0 由 NCreduceTiling 保证）
    NCreduceSetTilingData(tilingData.raReduceCommon, raReduce_);
}

void GroupNormGradBatchGroupFullLoadTiling::PrintTilingData()
{
    OP_LOGD(opName, "N:                       %ld.", commonParams.N);
    OP_LOGD(opName, "C:                       %ld.", commonParams.C);
    OP_LOGD(opName, "G:                       %ld.", commonParams.G);
    OP_LOGD(opName, "HW:                      %ld.", commonParams.HxW);
    OP_LOGD(opName, "CPerG:                   %ld.", commonParams.CPerG);
    OP_LOGD(opName, "ubSize:                  %ld.", static_cast<int64_t>(commonParams.ubSizePlatForm));
    OP_LOGD(opName, "dxIsRequire:             %d.", commonParams.dxIsRequire ? 1 : 0);
    OP_LOGD(opName, "dgammaIsRequire:         %d.", commonParams.dgammaIsRequire ? 1 : 0);
    OP_LOGD(opName, "dbetaIsRequire:          %d.", commonParams.dbetaIsRequire ? 1 : 0);
    OP_LOGD(opName, "usedCoreNum:             %ld.", usedCoreNum_);
    OP_LOGD(opName, "gFactor:                 %ld.", gFactor_);
    OP_LOGD(opName, "gFactorAlign:            %ld.", gFactorAlign_);
    OP_LOGD(opName, "gLoopCnt:                %ld.", gLoopCnt_);
    OP_LOGD(opName, "gTailBlockLen:           %ld.", gTailBlockLen_);
    OP_LOGD(opName, "ngLoopPerCore:           %ld.", ngLoopPerCore_);
    OP_LOGD(opName, "ngLoopTailCore:          %ld.", ngLoopTailCore_);
    OP_LOGD(opName, "hwFactorAlign:           %ld.", hwAlign_);
    OP_LOGD(opName, "cpgFactorAlign:          %ld.", cpgRowStride_);
    OP_LOGD(opName, "blockElems:              %u.", blockElems_);
    OP_LOGD(opName, "hwFoldPoint:             %ld.", hwFoldPoint_);
    OP_LOGD(opName, "hwFoldPointAlign:        %ld.", hwReduceTmpBuffer_);
    OP_LOGD(opName, "cpgFoldPointAlign:       %ld.", cpgReduceTmpBuffer_);
    OP_LOGD(opName, "hwFoldTmpElems:          %u.", hwFoldTmpElems_);
    OP_LOGD(opName, "cpgFoldTmpElems:         %u.", cpgFoldTmpElems_);
    OP_LOGD(opName, "sInv:                    %f.", sInv_);
    OP_LOGD(opName, "stage4UsedCoreNum:       %ld.", stage4UsedCoreNum_);
    OP_LOGD(opName, "ubBytes(gFactor):        %ld.", FuseStageUbBytes(gFactor_));
}

// 注册 BatchGroupFullLoad 模板 tiling（优先级 110：empty=100 空 tensor 兜底之后、
// BatchGroupRecompute=120 之前，cpg×hw 全载域由本类接管，域外回落 recompute/mix）
REGISTER_TILING_TEMPLATE("GroupNormGrad", GroupNormGradBatchGroupFullLoadTiling, 110);
} // namespace optiling
