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
 * \file group_norm_grad_cpg_hw_recompute_tiling_arch35.cpp
 * \brief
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
// ---- 模板定位域门限常量（2026-11-04 路由重设计） ----
constexpr int64_t RECOMPUTE_BIG_CPERG = 8000;
// 小NG大Cpg分核域的最小单g工作量（元素）：防小形状误入——NG<=核数/4且Cpg>=核数×2
constexpr int64_t RECOMPUTE_MIN_PER_G_ELEMS = 131072;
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
constexpr int64_t CONST_EIGHT = 8;
} // namespace

// CpgHwRecompute模板 tiling（优先级120，tilingKey 701~705）：NGLoop/NGCpgLoop 分核重计算，
// 承接大Cpg域与小NG大Cpg分核域，其余域回落mix；stage4 复用 ra_reduce_common 公共件
class GroupNormGradCpgHwRecomputeTiling : public GroupNormGradTilingBase {
public:
    explicit GroupNormGradCpgHwRecomputeTiling(gert::TilingContext* context) : GroupNormGradTilingBase(context) {}

protected:
    bool IsCapable() override;
    ge::graphStatus DoOpTiling() override;
    uint64_t GetTilingKey() const override;
    ge::graphStatus GetWorkspaceSize() override;
    ge::graphStatus PostTiling() override;

private:
    ge::graphStatus Stage1Tiling();
    ge::graphStatus Stage2Tiling();
    ge::graphStatus Stage3Tiling();
    ge::graphStatus Stage4Tiling();
    int64_t Stage1FactorUbBytes(const int64_t factor, const int64_t hwAlign, const int64_t tTypeBytes,
                                const int64_t cacheBufferCount, const int64_t tmpSizeElems) const;
    int64_t Stage2GFactorUbBytes(const int64_t gFactor, const int64_t cpgFactor) const;
    int64_t Stage3CpgFactorUbBytes(const int64_t cpgFactor, const int64_t hwAlign) const;
    void SetTilingData();
    void PrintTilingData();

private:
    const char* opName = "GroupNormGrad";
    GroupNormGradCpgHwRecomputeTilingData tilingData;
    // stage1（NC分核与HW二分折叠分块切分量）
    uint32_t stage1UsedCoreNum_ = 0;
    uint32_t stage1NcPerCore_ = 0;        // 主核处理的NC数量
    uint32_t stage1NcTailCore_ = 0;       // 尾核处理的NC数量
    uint32_t stage1NcFactor_ = 0;         // NC方向标准块长度
    int64_t stage1HwFactor_ = 0;          // HW方向标准块长度（元素）
    int64_t stage1BasicBlockLoopCnt_ = 0; // HW方向主块数量（二分树）
    uint32_t stage1ReduceTmpSize_ = 0; // LastReduceSum折叠临时行距（元素，按fp32块对齐后下发，kernel不再推导）
    uint32_t stage1ResultCacheId_ = 0; // 二分树最终结果所在cache层（层数=本值+1）
    // stage2（NGLoop分核与G/Cpg方向切分量）
    uint32_t stage2UsedCoreNum_ = 0;
    uint32_t stage2NGLoopPerCore_ = 0;
    uint32_t stage2NGLoopTailCore_ = 0;
    uint32_t stage2GFactor_ = 0;
    uint32_t stage2GLoopCnt_ = 0;
    uint32_t stage2GTailBlockLen_ = 0;
    uint32_t stage2GFactorAlign_ = 0;
    uint32_t stage2CpgFactor_ = 0;
    uint32_t stage2CpgFactorAlign_ = 0;
    int64_t stage2CpgBasicBlockLoopCnt_ = 0;
    uint32_t stage2CpgFullBlockCnt_ = 0;
    uint32_t stage2CpgMainFoldCnt_ = 0;
    uint32_t stage2CpgTailBlockLen_ = 0;
    uint32_t stage2ResultCacheId_ = 0;
    uint32_t stage2CacheBufferCount_ = 0;
    uint32_t stage2CpgFoldPoint_ = 0;
    uint32_t stage2CpgReduceTmpSize_ = 0;
    // stage3（NGCpgLoop分核与Cpg/HW方向切分量）
    uint32_t stage3UsedCoreNum_ = 0;
    uint32_t stage3NGCpgLoopPerCore_ = 0; // 主核处理NGCpg块数
    uint32_t stage3CpgFactor_ = 0;        // Cpg方向标准块长度
    int64_t stage3HwFactor_ = 0; // HW方向标准块长度（VL倍数，同时即行距——VL倍数天然行首32B对齐）
    // stage4（ra_reduce_common公共件）计算结果载体：Stage4Tiling算入，SetTilingData经
    // NCreduceSetTilingData落盘——计算阶段不触碰tilingdata结构体
    RaReduceCommonComputeParam raReduce_;
    uint32_t stage4CoreUsed_ = 0;
    uint32_t stage4Mode_ = 1;
    // workspace（float元素数）
    int64_t workSpaceSize_ = 0;
    uint32_t modeKey_ = 700;
};

bool GroupNormGradCpgHwRecomputeTiling::IsCapable()
{
    // ---- 模板定位域门限：（a）大Cpg域；（b）小NG大Cpg分核域 ----
    if (commonParams.CPerG > RECOMPUTE_BIG_CPERG) {
        return true;
    }
    if (commonParams.N * commonParams.G <= static_cast<int64_t>(commonParams.coreNum) / 4 &&
        commonParams.CPerG >= 2 * static_cast<int64_t>(commonParams.coreNum) &&
        commonParams.CPerG * commonParams.HxW >= RECOMPUTE_MIN_PER_G_ELEMS) {
        return true;
    }
    return false;
}

ge::graphStatus GroupNormGradCpgHwRecomputeTiling::DoOpTiling()
{
    // 各stage分块预算不可行时GRAPH_PARAM_INVALID透传给注册路由（本模板优先级120先于mix，
    // 不可行时按注册顺序回落；HwFactor/factor上限内单行分块必然可载，此处为兜底）
    ge::graphStatus status = Stage1Tiling();
    OP_TILING_CHECK(status != ge::GRAPH_SUCCESS,
                    OP_LOGI(context_->GetNodeName(), "cpg_hw_recompute stage1 tiling status %d", status),
                    return status);

    status = Stage2Tiling();
    OP_TILING_CHECK(status != ge::GRAPH_SUCCESS,
                    OP_LOGI(context_->GetNodeName(), "cpg_hw_recompute stage2 tiling status %d", status),
                    return status);

    status = Stage3Tiling();
    OP_TILING_CHECK(status != ge::GRAPH_SUCCESS,
                    OP_LOGI(context_->GetNodeName(), "cpg_hw_recompute stage3 tiling status %d", status),
                    return status);

    status = Stage4Tiling();
    OP_TILING_CHECK(status != ge::GRAPH_SUCCESS,
                    OP_LOGI(context_->GetNodeName(), "cpg_hw_recompute stage4 tiling status %d", status),
                    return status);
    return ge::GRAPH_SUCCESS;
}

uint64_t GroupNormGradCpgHwRecomputeTiling::GetTilingKey() const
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
    OP_LOGD(opName, "cpg_hw_recompute tilingKey = %lld.", tilingKey);
    return tilingKey;
}

ge::graphStatus GroupNormGradCpgHwRecomputeTiling::GetWorkspaceSize()
{
    // workspace布局（float元素）：wsDs[NC] | wsDb[NC] | wsDgamma[NC] | c2[NG] | c3[NG]
    workSpaceSize_ = WS_NC_BUF_COUNT * (commonParams.N * commonParams.C) +
                     WS_NG_BUF_COUNT * (commonParams.N * commonParams.G);
    auto workspaces = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, workspaces);
    size_t usrWorkspaceSize = static_cast<size_t>(workSpaceSize_) * FLOAT_DTYPE_BYTES;
    workspaces[0] = commonParams.sysWorkspaceSize + usrWorkspaceSize;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GroupNormGradCpgHwRecomputeTiling::PostTiling()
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

// stage1：按精确分配口径计算单NC块（factor行）的UB占用量（字节）——dy/x搬入Que双buffer
// LastReduceSum折叠临时[factor x 对齐foldPoint] + ds/db搬出Que双buffer[rowsAlign] +
int64_t GroupNormGradCpgHwRecomputeTiling::Stage1FactorUbBytes(const int64_t factor, const int64_t hwAlign,
                                                               const int64_t tTypeBytes, const int64_t cacheBufferCount,
                                                               const int64_t tmpSizeElems) const
{
    constexpr int64_t OUT_BUF_COUNT = 4;   // ds/db搬出Que（双buffer）
    constexpr int64_t CACHE_BUF_COUNT = 2; // ds/db二分树cache
    int64_t rowsAlign = Ops::Base::CeilAlign(factor, static_cast<int64_t>(commonParams.blockSize / FLOAT_DTYPE_BYTES));
    int64_t dyxBlockBytes = CONST_FOUR * factor * hwAlign * tTypeBytes;
    int64_t dsDbBlockBytes = CONST_TWO * factor * hwAlign * FLOAT_DTYPE_BYTES;
    int64_t rowBytes = (CONST_ONE + OUT_BUF_COUNT + CACHE_BUF_COUNT * cacheBufferCount) * rowsAlign * FLOAT_DTYPE_BYTES;
    int64_t tmpBytes = factor * tmpSizeElems * FLOAT_DTYPE_BYTES;
    return dyxBlockBytes + dsDbBlockBytes + rowBytes + tmpBytes + UB_RESERVE_SIZE;
}

ge::graphStatus GroupNormGradCpgHwRecomputeTiling::Stage1Tiling()
{
    // ---------- 基础输入量 ----------
    int64_t nc = commonParams.N * commonParams.C;
    int64_t coreNum = static_cast<int64_t>(commonParams.coreNum);
    int64_t ubSize = static_cast<int64_t>(commonParams.ubSizePlatForm);
    int64_t tTypeBytes = GetTypeSize(context_, commonParams.tTypeStr);
    OP_TILING_CHECK(tTypeBytes == 0, OP_LOGE(context_->GetNodeName(), "Calculated tTypeBytes is zero"),
                    return ge::GRAPH_FAILED);
    int64_t tPerBlock = commonParams.blockSize / tTypeBytes;

    // ---------- NC分核 ----------
    // NC均分到各核：主核stage1NcPerCore行，尾核stage1NcTailCore行，单核处理其NC行的完整HW
    stage1NcPerCore_ = static_cast<uint32_t>(Ops::Base::CeilDiv(nc, coreNum));
    stage1UsedCoreNum_ = static_cast<uint32_t>(Ops::Base::CeilDiv(nc, static_cast<int64_t>(stage1NcPerCore_)));
    stage1NcTailCore_ = static_cast<uint32_t>(nc - static_cast<int64_t>(stage1NcPerCore_) *
                                                       (static_cast<int64_t>(stage1UsedCoreNum_) - 1));

    // ---------- HW方向切分 ----------
    // 标准块HwFactor=min(HW,上限)，行距hwAlign=按T类型32B对齐（kernel侧派生量，仅参与预算）
    stage1HwFactor_ = std::min(commonParams.HxW, SPLIT_C_PER_G_HW_FACTOR_MAX);
    int64_t hwAlign = Ops::Base::CeilAlign(stage1HwFactor_, tPerBlock);

    // ---------- 二分折叠轮数 ----------
    int64_t rounds = Ops::Base::CeilDiv(commonParams.HxW, stage1HwFactor_);
    stage1BasicBlockLoopCnt_ = CalBasicBlockLoopCnt(rounds);
    int64_t cacheBufferCount = CalCacheBufferCount(stage1BasicBlockLoopCnt_);
    stage1ResultCacheId_ = static_cast<uint32_t>(cacheBufferCount - 1); // 结果层=层数-1，随tiling下发

    // ---------- LastReduceSum折叠临时行距 ----------
    // 主块数据块按行reduce的中间量行距：对齐foldPoint（foldPoint=不超过ceil(HwF/VL)的二次幂），
    stage1ReduceTmpSize_ = static_cast<uint32_t>(Ops::Base::CeilAlign(
        FindNearestPower2(Ops::Base::CeilDiv(stage1HwFactor_, static_cast<int64_t>(commonParams.vectorLenElems))),
        static_cast<int64_t>(commonParams.blockSize / FLOAT_DTYPE_BYTES)));

    // ---------- 切UB：NC块factor上界推导与校验 ----------
    // 每factor行的UB占用按系数除法粗解上界，再按精确分配口径自上而下校验，不可行则失败
    int64_t perFactorBytes = CONST_FOUR * hwAlign * tTypeBytes + CONST_TWO * hwAlign * FLOAT_DTYPE_BYTES +
                             stage1ReduceTmpSize_ * FLOAT_DTYPE_BYTES +
                             (CONST_ONE + CONST_FOUR + CONST_TWO * cacheBufferCount) * FLOAT_DTYPE_BYTES;
    int64_t factor = (ubSize - UB_RESERVE_SIZE) / perFactorBytes;
    factor = std::min<int64_t>(factor, MAX_BLOCK_COUNT);
    while (factor > CONST_ONE &&
           Stage1FactorUbBytes(factor, hwAlign, tTypeBytes, cacheBufferCount, stage1ReduceTmpSize_) > ubSize) {
        factor--;
    }
    if (Stage1FactorUbBytes(factor, hwAlign, tTypeBytes, cacheBufferCount, stage1ReduceTmpSize_) > ubSize) {
        OP_LOGI(context_->GetNodeName(), "cpg_hw_recompute stage1 factor not feasible. HwFactor: %ld, HW: %ld",
                stage1HwFactor_, commonParams.HxW);
        return ge::GRAPH_PARAM_INVALID;
    }
    stage1NcFactor_ = static_cast<uint32_t>(factor);
    return ge::GRAPH_SUCCESS;
}

// stage2：按精确分配口径计算单GFactor的UB占用量（字节）——mean/rstd搬入Que双buffer[GFAlign] +
// 即双buffer本体；CpgAlign为数据块行距=CeilAlign(CpgF,16)，factor特别小时按向上对齐后的尺寸分配）
// LastReduceSum折叠临时（CpgFactor>2VL为[GF,对齐foldPoint]，<=2VL为[VecLen]占位）
int64_t GroupNormGradCpgHwRecomputeTiling::Stage2GFactorUbBytes(const int64_t gFactor, const int64_t cpgFactor) const
{
    int64_t uTypeBytes = GetTypeSize(context_, commonParams.uTypeStr);
    int64_t gfCpgAlign = commonParams.blockSize / FLOAT16_DTYPE_BYTES;
    int64_t gfAlign = Ops::Base::CeilAlign(gFactor, gfCpgAlign);
    int64_t cpgAlign = Ops::Base::CeilAlign(cpgFactor, gfCpgAlign);
    int64_t rounds = Ops::Base::CeilDiv(commonParams.CPerG, cpgFactor);
    int64_t basicBlockLoopCnt = CalBasicBlockLoopCnt(rounds);
    int64_t cacheBufferCount = CalCacheBufferCount(basicBlockLoopCnt);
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
        // c2/c3搬出Que（双buffer[GFAlign]）
        bytes += CONST_TWO * gfAlign * FLOAT_DTYPE_BYTES;
        // LastReduceSum折叠临时：CpgFactor>2VL通用路径[GF x 对齐foldPoint]（每行ceil(CpgF/VL)段
        // 二分配对折叠为foldPoint个部分和落二维中间态再SmallR收尾，行距blocksize/fp32对齐吸收
        if (cpgFactor > CONST_TWO * static_cast<int64_t>(commonParams.vectorLenElems)) {
            int64_t foldStrideElems = Ops::Base::CeilAlign(
                FindNearestPower2(Ops::Base::CeilDiv(cpgFactor, static_cast<int64_t>(commonParams.vectorLenElems))),
                static_cast<int64_t>(commonParams.blockSize / FLOAT_DTYPE_BYTES));
            bytes += gFactor * foldStrideElems * FLOAT_DTYPE_BYTES;
        } else {
            bytes += static_cast<int64_t>(commonParams.vectorLenElems) * FLOAT_DTYPE_BYTES;
        }
    }
    return bytes;
}

// stage2：NGLoop分核（N×G/GFactor个[GFactor,CpgFactor]数据块均分各核，非合轴）。tiling切分设计：
// （G方向非对齐——数据块gF为行数无需对齐，mean/rstd/cache/sumPart/c2c3等单条gF行向量buffer
// 按GFAlign=CeilAlign(GF,16)计空间，由精确口径校验承接）；一档不可行则降档再算；
ge::graphStatus GroupNormGradCpgHwRecomputeTiling::Stage2Tiling()
{
    // ---------- 基础输入量 ----------
    int64_t coreNum = static_cast<int64_t>(commonParams.coreNum);
    int64_t ubSize = static_cast<int64_t>(commonParams.ubSizePlatForm);

    // ---------- CpgFactor四档候选 ----------
    // 不增，相邻去重即覆盖全部重复；后续更小档仍继续尝试）；行距对齐粒度同时满足fp32(8)与b16(16)
    constexpr int64_t cpgFactorCandidateCnt = 4;
    int64_t cpgFactorCandidates[cpgFactorCandidateCnt] = {
        std::min(CONST_EIGHT * static_cast<int64_t>(commonParams.vectorLenElems), commonParams.CPerG),
        std::min(CONST_FOUR * static_cast<int64_t>(commonParams.vectorLenElems), commonParams.CPerG),
        std::min(CONST_TWO * static_cast<int64_t>(commonParams.vectorLenElems), commonParams.CPerG),
        std::min(static_cast<int64_t>(commonParams.vectorLenElems), commonParams.CPerG)};
    stage2GFactor_ = 0;
    for (int64_t candIdx = 0; candIdx < cpgFactorCandidateCnt; candIdx++) {
        int64_t cpgFactor = cpgFactorCandidates[candIdx];
        if (candIdx > 0 && cpgFactor == cpgFactorCandidates[candIdx - 1]) {
            continue; // 与前一档相同（钳制到CperG所致），同值只试一次
        }

        // ---------- stage2无需计算：factor取合法值 ----------
        if (!commonParams.dxIsRequire && !commonParams.dgammaIsRequire) {
            stage2CpgFactor_ = static_cast<uint32_t>(cpgFactor);
            stage2GFactor_ = 1;
            break;
        }

        // ---------- 切UB：GFactor上界推导与校验 ----------
        // 钳制到G后再按精确分配口径自上而下校验（不可行则递减）
        int64_t uTypeBytes = GetTypeSize(context_, commonParams.uTypeStr);
        int64_t gfCpgAlign = commonParams.blockSize / FLOAT16_DTYPE_BYTES;
        int64_t cpgAlign = Ops::Base::CeilAlign(cpgFactor, gfCpgAlign);
        int64_t rounds = Ops::Base::CeilDiv(commonParams.CPerG, cpgFactor);
        int64_t basicBlockLoopCnt = CalBasicBlockLoopCnt(rounds);
        int64_t cacheBufferCount = CalCacheBufferCount(basicBlockLoopCnt);
        // 每GFactor系数：mean/rstd双buffer(U) + f32行两份 + ds/db双buffer[GF,CpgAlign] +
        // [VecLen]占位仅精确口径记账，粗解不单列）
        int64_t perGfBytes = CONST_FOUR * uTypeBytes + (CONST_TWO + CONST_FOUR * cpgAlign) * FLOAT_DTYPE_BYTES;
        if (commonParams.dgammaIsRequire) {
            perGfBytes += CONST_TWO * cpgAlign * FLOAT_DTYPE_BYTES;
        }
        if (commonParams.dxIsRequire) {
            perGfBytes += CONST_TWO * cpgAlign * uTypeBytes + CONST_TWO * cacheBufferCount * FLOAT_DTYPE_BYTES +
                          CONST_FOUR * FLOAT_DTYPE_BYTES;
            if (cpgFactor > CONST_TWO * static_cast<int64_t>(commonParams.vectorLenElems)) {
                // 折叠临时行距：对齐foldPoint（foldPoint=不超过ceil(CpgF/VL)的二次幂），blocksize/fp32对齐
                int64_t foldStrideElems = Ops::Base::CeilAlign(
                    FindNearestPower2(Ops::Base::CeilDiv(cpgFactor, static_cast<int64_t>(commonParams.vectorLenElems))),
                    static_cast<int64_t>(commonParams.blockSize / FLOAT_DTYPE_BYTES));
                perGfBytes += foldStrideElems * FLOAT_DTYPE_BYTES;
            }
        }
        int64_t gFactor = (ubSize - UB_RESERVE_SIZE) / perGfBytes;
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
        OP_LOGI(context_->GetNodeName(), "cpg_hw_recompute stage2 factor not feasible. CPerG: %ld, G: %ld",
                commonParams.CPerG, commonParams.G);
        return ge::GRAPH_PARAM_INVALID;
    }

    // ---------- Cpg方向二分折叠轮数 ----------
    // CperG按CpgFactor切成rounds轮，下发主块数量；折叠块数/尾块/cache层数与结果层kernel侧派生
    int64_t rounds = Ops::Base::CeilDiv(commonParams.CPerG, static_cast<int64_t>(stage2CpgFactor_));
    stage2CpgBasicBlockLoopCnt_ = CalBasicBlockLoopCnt(rounds);

    // ---------- NGLoop分核 ----------
    int64_t gLoopCnt = Ops::Base::CeilDiv(commonParams.G, static_cast<int64_t>(stage2GFactor_));
    int64_t ngLoopBlocks = commonParams.N * gLoopCnt;
    int64_t ngLoopPerCore = Ops::Base::CeilDiv(ngLoopBlocks, coreNum);
    stage2NGLoopPerCore_ = static_cast<uint32_t>(ngLoopPerCore);
    stage2UsedCoreNum_ = static_cast<uint32_t>(Ops::Base::CeilDiv(ngLoopBlocks, ngLoopPerCore));

    // ---------- 其余派生量（kernel 侧零计算） ----------
    const int64_t gfAlign = commonParams.blockSize / FLOAT16_DTYPE_BYTES;
    stage2NGLoopTailCore_ = static_cast<uint32_t>(ngLoopBlocks - ngLoopPerCore * (stage2UsedCoreNum_ - 1));
    stage2GLoopCnt_ = static_cast<uint32_t>(gLoopCnt);
    stage2GTailBlockLen_ = static_cast<uint32_t>(commonParams.G % stage2GFactor_);
    stage2GFactorAlign_ = static_cast<uint32_t>(Ops::Base::CeilAlign(static_cast<int64_t>(stage2GFactor_), gfAlign));
    stage2CpgFactorAlign_ = static_cast<uint32_t>(
        Ops::Base::CeilAlign(static_cast<int64_t>(stage2CpgFactor_), gfAlign));
    stage2CpgFullBlockCnt_ = static_cast<uint32_t>(commonParams.CPerG / stage2CpgFactor_);
    stage2CpgTailBlockLen_ = static_cast<uint32_t>(commonParams.CPerG % stage2CpgFactor_);
    stage2CpgMainFoldCnt_ = stage2CpgFullBlockCnt_ - static_cast<uint32_t>(stage2CpgBasicBlockLoopCnt_);
    const int64_t mainLoopCnt = stage2CpgBasicBlockLoopCnt_;
    stage2ResultCacheId_ = static_cast<uint32_t>(
        __builtin_popcountll(static_cast<unsigned long long>((mainLoopCnt - 1) ^ mainLoopCnt)) - 1);
    stage2CacheBufferCount_ = stage2ResultCacheId_ + 1;
    stage2CpgFoldPoint_ = 0;
    stage2CpgReduceTmpSize_ = static_cast<uint32_t>(commonParams.vectorLenElems);
    if (static_cast<int64_t>(stage2CpgFactor_) > CONST_TWO * static_cast<int64_t>(commonParams.vectorLenElems)) {
        stage2CpgFoldPoint_ = static_cast<uint32_t>(FindNearestPower2(Ops::Base::CeilDiv(
            static_cast<int64_t>(stage2CpgFactor_), static_cast<int64_t>(commonParams.vectorLenElems))));
        stage2CpgReduceTmpSize_ = static_cast<uint32_t>(
            Ops::Base::CeilAlign(static_cast<int64_t>(stage2CpgFoldPoint_),
                                 static_cast<int64_t>(commonParams.blockSize / FLOAT_DTYPE_BYTES)));
    }
    return ge::GRAPH_SUCCESS;
}

// stage3：按精确分配口径计算单CpgFactor的UB占用量（字节）——dy/x/dx双buffer[CpgF,HwAlign] +
int64_t GroupNormGradCpgHwRecomputeTiling::Stage3CpgFactorUbBytes(const int64_t cpgFactor, const int64_t hwAlign) const
{
    constexpr int64_t UB_COPIES_3 = 3; // x/dy/dx三份
    constexpr int64_t UB_COPIES_2 = 2; // 双buffer
    int64_t tTypeBytes = GetTypeSize(context_, commonParams.tTypeStr);
    int64_t uTypeBytes = GetTypeSize(context_, commonParams.uTypeStr);
    int64_t gfCpgAlign = commonParams.blockSize / FLOAT16_DTYPE_BYTES;
    int64_t cpgAlign = Ops::Base::CeilAlign(cpgFactor, gfCpgAlign);
    int64_t bytes = UB_COPIES_3 * UB_COPIES_2 * cpgFactor * hwAlign * tTypeBytes;
    bytes += UB_COPIES_2 * cpgAlign * uTypeBytes;
    bytes += cpgAlign * FLOAT_DTYPE_BYTES;
    return bytes;
}

// stage3：NGCpgLoop分核（N×G×Cpg/CpgFactor个[CpgFactor,HW]数据块均分各核，非合轴）。
// FloorAlign(cap,VL)))——HW向上对齐VL与cap向下对齐VL取小，元素很少时至少一个VL（例HW=250/
// cap=513→256）；VL倍数天然行首32B对齐，hwFactor即hwAlign（kernel侧派生CeilAlign恒等）；
// 钳CPerG再按精确字节口径向下校验
ge::graphStatus GroupNormGradCpgHwRecomputeTiling::Stage3Tiling()
{
    // ---------- 基础输入量 ----------
    int64_t coreNum = static_cast<int64_t>(commonParams.coreNum);
    int64_t ubSize = static_cast<int64_t>(commonParams.ubSizePlatForm);
    int64_t tTypeBytes = GetTypeSize(context_, commonParams.tTypeStr);
    OP_TILING_CHECK(tTypeBytes == 0, OP_LOGE(context_->GetNodeName(), "Calculated tTypeBytes is zero"),
                    return ge::GRAPH_FAILED);
    int64_t uTypeBytes = GetTypeSize(context_, commonParams.uTypeStr);
    int64_t vectorLenElems = static_cast<int64_t>(commonParams.vectorLenElems);

    // ---------- step1：cpg名义基线 ----------
    int64_t cpgBase = vectorLenElems;
    if (commonParams.CPerG < cpgBase) {
        cpgBase = commonParams.CPerG;
    }

    // ---------- step2：解HW（VL倍数制） ----------
    // 字节口径与Stage3CpgFactorUbBytes一致：6*hwAlign*T*cpg + 2*cpgAlign*U + cpgAlign*4
    // min(HW向上对齐VL, cap向下对齐VL)，兜底至少一个VL（HW元素很少/cap极小时）
    constexpr int64_t UB_COPIES_3 = 3; // x/dy/dx三份
    constexpr int64_t UB_COPIES_2 = 2; // 双buffer
    int64_t gfCpgAlign = commonParams.blockSize / FLOAT16_DTYPE_BYTES;
    int64_t cpgAlignBase = Ops::Base::CeilAlign(cpgBase, gfCpgAlign);
    int64_t hwAlignCap = (ubSize - UB_RESERVE_SIZE - cpgAlignBase * (UB_COPIES_2 * uTypeBytes + FLOAT_DTYPE_BYTES)) /
                         (UB_COPIES_3 * UB_COPIES_2 * cpgBase * tTypeBytes);
    int64_t hwAlign = std::min(Ops::Base::CeilAlign(commonParams.HxW, vectorLenElems),
                               hwAlignCap / vectorLenElems * vectorLenElems);
    hwAlign = std::max(hwAlign, vectorLenElems);

    // ---------- step3/4：已知hw档位反向算最大cpg ----------
    // 对齐差）钳制到CperG，再按Stage3CpgFactorUbBytes精确口径向下校验得到该hw档下能放下的最大cpg
    int64_t cpgFactor = cpgBase;
    if (cpgBase != commonParams.CPerG) {
        int64_t perCpgBytes = UB_COPIES_3 * UB_COPIES_2 * hwAlign * tTypeBytes + CONST_TWO * uTypeBytes +
                              FLOAT_DTYPE_BYTES;
        cpgFactor = std::min(commonParams.CPerG, (ubSize - UB_RESERVE_SIZE) / perCpgBytes);
        while (cpgFactor > CONST_ONE && Stage3CpgFactorUbBytes(cpgFactor, hwAlign) + UB_RESERVE_SIZE > ubSize) {
            cpgFactor--;
        }
    }
    // 末次总校验兜底（可行域上恒过：skip路径由cap构造保证、迭代路径由while保证；防极小UB平台
    // cap<VL时hwAlign兜底到VL超账的病态场景，拦下走GRAPH_PARAM_INVALID回落）
    if (Stage3CpgFactorUbBytes(cpgFactor, hwAlign) + UB_RESERVE_SIZE > ubSize) {
        OP_LOGI(context_->GetNodeName(), "cpg_hw_recompute stage3 factor not feasible. HwAlign: %ld, HW: %ld", hwAlign,
                commonParams.HxW);
        return ge::GRAPH_PARAM_INVALID;
    }
    stage3CpgFactor_ = static_cast<uint32_t>(cpgFactor);
    stage3HwFactor_ = hwAlign;

    // ---------- NGCpgLoop分核 ----------
    int64_t cpgLoopCnt = Ops::Base::CeilDiv(commonParams.CPerG, static_cast<int64_t>(stage3CpgFactor_));
    int64_t ngcpgLoopBlocks = commonParams.N * commonParams.G * cpgLoopCnt;
    int64_t ngcpgLoopPerCore = Ops::Base::CeilDiv(ngcpgLoopBlocks, coreNum);
    stage3NGCpgLoopPerCore_ = static_cast<uint32_t>(ngcpgLoopPerCore);
    stage3UsedCoreNum_ = static_cast<uint32_t>(Ops::Base::CeilDiv(ngcpgLoopBlocks, ngcpgLoopPerCore));
    return ge::GRAPH_SUCCESS;
}

// stage4：NC reduce成C，复用ra_reduce_common（mode1不可行时落mode2，非本mode字段置0）
ge::graphStatus GroupNormGradCpgHwRecomputeTiling::Stage4Tiling()
{
    // ---------- ra_reduce公共件参数 ----------
    RaReduceCommonPrepareParam raParam;
    raParam.c = commonParams.C;
    raParam.reduceNCnt = commonParams.N;
    raParam.elemSize = GetTypeSize(context_, commonParams.uTypeStr);
    raParam.ubSize = static_cast<uint32_t>(commonParams.ubSizePlatForm);
    raParam.coreNum = commonParams.coreNum;               // 全量可用核数
    raParam.blockSize = commonParams.blockSize;           // UB搬运对齐块大小
    raParam.vectorLenElems = commonParams.vectorLenElems; // 矢量寄存器长度（fp32元素数）
    raParam.isReqDgamma = commonParams.dgammaIsRequire;
    raParam.isReqDbeta = commonParams.dbetaIsRequire;

    // ---------- NC reduce切分 ----------
    OP_TILING_CHECK(NCreduceTiling(raParam, raReduce_) != ge::GRAPH_SUCCESS,
                    OP_LOGI(context_->GetNodeName(), "cpg_hw_recompute stage4 not capable"),
                    return ge::GRAPH_PARAM_INVALID);
    stage4CoreUsed_ = static_cast<uint32_t>(raReduce_.coreNum);
    stage4Mode_ = static_cast<uint32_t>(raReduce_.ReduceMode);
    return ge::GRAPH_SUCCESS;
}

void GroupNormGradCpgHwRecomputeTiling::SetTilingData()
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
    tilingData.cPerGStage1.set_stage1NcTailCore(stage1NcTailCore_);                    // stage1尾核处理NC数量
    tilingData.cPerGStage1.set_stage1NcFactor(stage1NcFactor_);                        // stage1 NC方向标准块
    tilingData.cPerGStage1.set_stage1HwFactor(static_cast<uint32_t>(stage1HwFactor_)); // HW方向标准块
    tilingData.cPerGStage1.set_stage1BasicBlockLoopCnt(
        static_cast<uint32_t>(stage1BasicBlockLoopCnt_));                 // HW方向主块数量
    tilingData.cPerGStage1.set_stage1ReduceTmpSize(stage1ReduceTmpSize_); // 折叠临时行距（元素）
    tilingData.cPerGStage1.set_stage1ResultCacheId(stage1ResultCacheId_); // 二分树结果层

    tilingData.cPerGStage2.set_stage2NGLoopPerCore(stage2NGLoopPerCore_);
    tilingData.cPerGStage2.set_stage2NGLoopTailCore(stage2NGLoopTailCore_);
    tilingData.cPerGStage2.set_stage2GFactor(stage2GFactor_);
    tilingData.cPerGStage2.set_stage2GLoopCnt(stage2GLoopCnt_);
    tilingData.cPerGStage2.set_stage2GTailBlockLen(stage2GTailBlockLen_);
    tilingData.cPerGStage2.set_stage2GFactorAlign(stage2GFactorAlign_);
    tilingData.cPerGStage2.set_stage2CpgFactor(stage2CpgFactor_);
    tilingData.cPerGStage2.set_stage2CpgFactorAlign(stage2CpgFactorAlign_);
    tilingData.cPerGStage2.set_stage2CpgBasicBlockLoopCnt(static_cast<uint32_t>(stage2CpgBasicBlockLoopCnt_));
    tilingData.cPerGStage2.set_stage2CpgFullBlockCnt(stage2CpgFullBlockCnt_);
    tilingData.cPerGStage2.set_stage2CpgMainFoldCnt(stage2CpgMainFoldCnt_);
    tilingData.cPerGStage2.set_stage2CpgTailBlockLen(stage2CpgTailBlockLen_);
    tilingData.cPerGStage2.set_stage2ResultCacheId(stage2ResultCacheId_);
    tilingData.cPerGStage2.set_stage2CacheBufferCount(stage2CacheBufferCount_);
    tilingData.cPerGStage2.set_stage2CpgFoldPoint(stage2CpgFoldPoint_);
    tilingData.cPerGStage2.set_stage2CpgReduceTmpSize(stage2CpgReduceTmpSize_);

    tilingData.cPerGStage3.set_stage3NGCpgLoopPerCore(stage3NGCpgLoopPerCore_);        // stage3主核NGCpg块数
    tilingData.cPerGStage3.set_stage3CpgFactor(stage3CpgFactor_);                      // Cpg方向标准块
    tilingData.cPerGStage3.set_stage3HwFactor(static_cast<uint32_t>(stage3HwFactor_)); // HW方向标准块

    // stage4：计算结果经专职函数一次性落盘（13字段一一写入，int64→int32收口于此；
    // 非本mode字段置0由NCreduceTiling保证）
    NCreduceSetTilingData(tilingData.raReduceCommon, raReduce_);
}

void GroupNormGradCpgHwRecomputeTiling::PrintTilingData()
{
    OP_LOGD(opName, "N:                       %ld.", commonParams.N);
    OP_LOGD(opName, "C:                       %ld.", commonParams.C);
    OP_LOGD(opName, "G:                       %ld.", commonParams.G);
    OP_LOGD(opName, "HxW:                     %ld.", commonParams.HxW);
    OP_LOGD(opName, "NxG:                     %ld.", commonParams.N * commonParams.G);
    OP_LOGD(opName, "dxIsRequire:             %d.", commonParams.dxIsRequire);
    OP_LOGD(opName, "dgammaIsRequire:         %d.", commonParams.dgammaIsRequire);
    OP_LOGD(opName, "dbetaIsRequire:          %d.", commonParams.dbetaIsRequire);
    OP_LOGD(opName, "stage1UsedCoreNum:       %d.", stage1UsedCoreNum_);
    OP_LOGD(opName, "stage1NcPerCore:         %d.", stage1NcPerCore_);
    OP_LOGD(opName, "stage1NcTailCore:        %d.", stage1NcTailCore_);
    OP_LOGD(opName, "stage1NcFactor:          %d.", stage1NcFactor_);
    OP_LOGD(opName, "stage1HwFactor:          %ld.", stage1HwFactor_);
    OP_LOGD(opName, "stage1BasicBlockLoopCnt: %ld.", stage1BasicBlockLoopCnt_);
    OP_LOGD(opName, "stage1ReduceTmpSize:     %d.", stage1ReduceTmpSize_);
    OP_LOGD(opName, "stage1ResultCacheId:     %d.", stage1ResultCacheId_);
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
    OP_LOGD(opName, "stage4N:                 %ld.", raReduce_.N);
    OP_LOGD(opName, "stage4C:                 %ld.", raReduce_.C);
    OP_LOGD(opName, "stage4CPerCore:          %ld.", raReduce_.CPerCore);
    OP_LOGD(opName, "stage4CTailCore:         %ld.", raReduce_.CTailCore);
    OP_LOGD(opName, "stage4CoreUsed:          %d.", stage4CoreUsed_);
    OP_LOGD(opName, "stage4CFactorAlign:      %ld.", raReduce_.CFactorAlign);
    OP_LOGD(opName, "stage4BasicBlock:        %ld.", raReduce_.BasicBlock);
    OP_LOGD(opName, "stage4ResultCacheId:     %ld.", raReduce_.ResultCacheId);
    OP_LOGD(opName, "stage4NFactor:           %ld.", raReduce_.NFactor);
    OP_LOGD(opName, "stage4CacheBufferCount:  %ld.", raReduce_.cacheBufferCount);
    OP_LOGD(opName, "workSpaceSize:           %ld.", workSpaceSize_);
}
// 注册 CpgHwRecompute 模板 tiling（优先级120：BatchGroupFullLoad=110之后、mix=200兜底之前——
// 只承接大Cpg域(Cpg>8000)与小NG大Cpg分核域，其余回落mix）
REGISTER_TILING_TEMPLATE("GroupNormGrad", GroupNormGradCpgHwRecomputeTiling, 120);
} // namespace optiling
