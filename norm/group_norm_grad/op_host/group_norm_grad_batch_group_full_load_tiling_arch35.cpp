/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. Please do not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file group_norm_grad_batch_group_full_load_tiling_arch35.cpp
 * \brief BatchGroupFullLoad模板（原gFullLoadPerf，2026-11-04按模板定位更名并重设路由）tiling
 * （优先级110，tilingKey 641~645）：批全载甜点域。
 * 路由链（2026-11-04重设计）：empty(100) → 本模板(110) → BatchGroupRecompute(120) → mix(200)兜底。
 * 甜点域门限（IsCapable）：NG>512（批载摊薄下界）+ HxW<=256（<=2*VL融合VF单/两段直通域与
 * (2VL,256]折叠双流域）+ Cpg<=4096（更大归大Cpg域）；折叠带(2VL,256]另限Cpg<=16（未对齐HxW的
 * padded 2D拷贝MTE慢路径在大cpg时惩罚超赢面）。gPerTile>=1可载性等结构校验由DoOpTiling承接，
 * 不可行时GRAPH_PARAM_INVALID透传注册路由按优先级回落。
 * kernel主体为FuseStage123架构（BatchGroupRecompute的stage1~3融合为单loop：每核NGLoop块loop，
 * 块=[fusedGFactor]组，块内一遍完成ds/db→dgamma/dbeta→sum1/sum2→c2/c3→dx；per-g tile按
 * fusedCpgChunk行Cpg方向分块搬运），stage4复用ra_reduce_common公共件做dgamma/dbeta的N轴reduce。
 * tiling职责：FuseStage两遍求解——第一遍gFactor优先（tile按保底档预留，三重上限UB精确口径
 * 最大值∩G∩并行度上限）；第二遍tile按UB剩余预算自适应放大（域条件两分支：gFactor优先域
 * gFactor不动tile吃余额 / tile优先角落域tile尽量整g、gFactor按余量重解）→派生量下发（kernel侧
 * 零派生计算）→NGLoop分核；stage4按公共件入参直传（全量UB/全量核/VL/blockSize与两流require
 * 经prepare传入，单流一套buffer的预算切分收敛在公共件内部）。
 * workspace布局（float元素）：wsDb[NC] | wsDg[NC]（stage4的[N][C]输入约定）。
 */
#include "group_norm_grad_tiling.h"
#include "group_norm_grad_tiling_common.h"
#include "op_host/tiling_templates_registry.h"

namespace optiling {
namespace {
constexpr uint32_t FLOAT_DTYPE_BYTES = 4;
// ---- 模板定位域门限常量（2026-11-04 路由重设计，A5=56核/VL=64实测标定） ----
// 单g尺寸上限：Cpg>4096为大Cpg域（归BatchGroupRecompute/mix）
constexpr int64_t FULL_LOAD_MAX_CPERG = 4096;
// 空间维上限：HxW>256为折叠路径实测劣化带（fuzz fzx族1.06~1.38×）；(2VL,256]折叠带为bc33
// 核心赢面域（bc25 HW=136 11.6×/bc18 HW=192 8.2×/bc15 HW=167 7.2× vs旧mix实测）——对齐HxW
// 折叠全赢，未对齐HxW折叠padded 2D拷贝有MTE慢路径但赢面足够大；flat域修复限定HxW<=2*VL
// （折叠路径无flat VF，hwAlign改HxW会破坏LoadAlign行首对齐）
constexpr int64_t FULL_LOAD_MAX_HW = 256;
// 折叠带(2VL,256]的cpg上限：未对齐HxW折叠走padded 2D拷贝有MTE慢路径，cpg大（数据量大）时
// 惩罚超赢面（fzp_n32_g32_c64_h129 cpg=64实测1.71×回归）；bc33全量cpg=1不受影响，
// 赢面case cpg<=12（fzu_n46_g33_c7_h167 0.66×/fzu_n135_g41_c12_h156f 0.57×）
constexpr int64_t FULL_LOAD_FOLD_MAX_CPERG = 16;
// NG批载摊薄下界：NG<=512的hw1/小单g族实测1.08~1.9×劣化（块数少批摊薄不足，为旧mix
// g_full/c_full one-pass强域）；gPerTile>=1的可载性由DoOpTiling结构校验承接
constexpr int64_t FULL_LOAD_MIN_NXG = 512;
// per-g tile的Cpg方向分块行数两档口径（单tile buffer，fp32字节基准）：
// TILE_FLOOR_BYTES保底档——第一遍gFactor优先求解的tile预留（HW=1/多g可整批域的最终档，
// 与原固定8K行为一致）；TILE_CAP_BYTES上限档——第二遍tile按UB剩余预算自适应放大的封顶
// （角落实验实证32K档大burst收益），两遍求解详见FuseStageTiling
constexpr int64_t TILE_FLOOR_BYTES = 8 * 1024;
constexpr int64_t TILE_CAP_BYTES = 32 * 1024;
// G/Cpg方向blocksize对齐粒度（元素，与kernel侧GF_CPG_ALIGN_ELEMS一致）：同时满足fp32(8)
// 与b16(16)的32B对齐
constexpr int64_t FUSED_GF_ALIGN = 16;
// UB预留（与batch_group_recompute同款：pool分配余量）
constexpr uint32_t UB_RESERVE_SIZE = 1024;
// workspace段数：wsDb/wsDg两段[NC]（stage4输入）
constexpr int64_t WS_NC_BUF_COUNT = 2;
constexpr int64_t CONST_ONE = 1;
// UB份数口径（与kernel侧Init的buffer分配逐项对应）
constexpr int64_t UB_COPIES_1 = 1; // 单buffer
constexpr int64_t UB_COPIES_2 = 2; // 双buffer
constexpr int64_t UB_COPIES_4 = 4; // 双队列×双buffer
// GetTypeSize/FindNearestPower2等静态公共件用group_norm_grad_tiling_common.h（本模板私有
// 副本已删除——原私有FindNearestPower2与公共件逐值同语义）
} // namespace

// BatchGroupFullLoad模板 tiling（优先级110，tilingKey 641~645）：批全载甜点域FuseStage123。
// 独立模板实现（不与mix/BatchGroupRecompute系列共用tilingdata），静态公共件用
// group_norm_grad_tiling_common.h，stage4复用ra_reduce_common公共件。
// 甜点域（IsCapable域门限，2026-11-04路由重设计）：NG>512 && HxW<=256 && Cpg<=4096
// （折叠带(2VL,256]另限Cpg<=16），域外回落BatchGroupRecompute(120)/mix(200)兜底。
// 计算划分2段：FuseStage（融合stage1~3：per-g ds/db→dgamma/dbeta→sum1/sum2→c2/c3→dx，
// NGLoop分核） + stage4（NC reduce成C，复用ra_reduce_common）
class GroupNormGradBatchGroupFullLoadTiling : public GroupNormGradTilingBase {
public:
    explicit GroupNormGradBatchGroupFullLoadTiling(gert::TilingContext* context) : GroupNormGradTilingBase(context) {}

protected:
    // 1、获取INPUT/OUTPUT/ATTR信息：复用基类（HxW/require开关解析与InputCheck/ParamsCheck
    // 校验均收敛在基类GetShapeAttrsInfo，两模板通用）
    // 3、模板能力自判（批全载甜点域门限）
    bool IsCapable() override;
    // 4、计算数据切分TilingData（FuseStage两遍求解与NGLoop分核 + stage4的ra_reduce切分；
    // 不可行GRAPH_PARAM_INVALID透传给注册路由）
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
    // 按精确分配口径计算FuseStage单gFactor的UB占用量（字节，与kernel侧Init的buffer分配逐项
    // 一致）；cpgChunk为入参（两遍求解的当前tile档；传0即tile项清零=非tile项精确占用）
    int64_t FusedGFactorUbBytes(const int64_t gFactor, const int64_t cpgChunk) const;
    // FuseStage的HW方向tile行距（元素）：blocksize/T对齐，大行未对齐flat域按行距约定改写为HxW
    int64_t FusedHwAlign() const;
    // Cpg轴LastReduceSum折叠临时行距（元素）：CPerG>2*VL时Aligned(foldPoint,8)，否则0
    // （SmallR直达，[VecLen]占位由调用方按口径计）
    int64_t FusedCpgFoldStride() const;
    void SetTilingData();
    void PrintTilingData();

private:
    const char* opName = "GroupNormGrad";
    GroupNormGradBatchGroupFullLoadTilingData tilingData;
    // FuseStage切分（两遍求解的最终档）
    uint32_t fusedUsedCoreNum_ = 0;   // 使用的核数
    uint32_t fusedGFactor_ = 0;       // G方向标准块长度（批全载的g数/块）
    uint32_t fusedNGLoopPerCore_ = 0; // 主核处理NGLoop块数（尾核块数kernel侧派生）
    uint32_t fusedCpgChunk_ = 0;      // per-g tile的Cpg方向分块行数
    // 派生量下发（kernel侧零派生计算；按最终gFactor与shape算好，与FusedGFactorUbBytes口径一致）
    int64_t fusedGFactorAlignBlock_ = 0; // gF的Block对齐行距
    int64_t fusedGLoopCnt_ = 0;          // G可切分的块数（定位G尾块）
    int64_t fusedGTailBlockLen_ = 0;     // G尾块大小
    int64_t fusedCpgAlignBlock_ = 0;     // Cpg方向数据块行距（CeilAlign(Cpg,16)）
    int64_t fusedHwAlign_ = 0;           // HW方向tile行距（含flat域行距约定）
    uint32_t fusedReduceTmpElems_ = 0;   // LastReduceSum折叠临时元素数（CPerG>2VL折叠/否则[VecLen]）
    uint32_t fusedFoldTmpElems_ = 0;     // stage1折叠双流暂存元素数/每流（HxW>2VL折叠/否则0）
    float sInv_ = 1.0f;                  // 1/(CPerG*HxW)（c2/c3行系数）
    // stage4（ra_reduce_common公共件）计算结果载体：Stage4Tiling算入，SetTilingData经
    // NCreduceSetTilingData落盘——计算阶段不触碰tilingdata结构体
    RaReduceCommonComputeParam raReduce_;
    uint32_t stage4UsedCoreNum_ = 0; // stage4使用的核数（blockDim与FuseStage取max）
    // workspace（float元素数）
    int64_t workSpaceSize_ = 0;
    uint32_t modeKey_ = 640; // tilingKey基座（+dtype组合后缀1~5）
};

bool GroupNormGradBatchGroupFullLoadTiling::IsCapable()
{
    // 架构门限：本模板仅在DAV_3510/DAV_5102验证（其余regbase架构回落batch_group_recompute/mix
    // 既有模板，避免未验证路径）
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context_->GetPlatformInfo());
    auto npuArch = ascendcPlatform.GetCurNpuArch();
    if (npuArch != NpuArch::DAV_3510 && npuArch != NpuArch::DAV_5102) {
        return false;
    }
    // ---- 模板定位域门限（2026-11-04 路由重设计：empty=100 → 本模板110 →
    // BatchGroupRecompute=120 → mix=200兜底，按模板特性划分case从属） ----
    // 本模板（单核gTile+单次gFactor批载全载+one pass）甜点域三条门限，域外回落后续：
    // (1) NG>512：批载摊薄下界——NG<=512时NGLoop块数少批摊薄不足（NG<=56小形状族
    //     实测1.1~1.9×、NG=64~512的hw1大cpg与小单g族实测1.08~1.28×），均为旧mix
    //     g_full/c_full one-pass强域；
    // (2) HxW<=256：<=2*VL(=128)融合VF单/两段直通域（未对齐flat域修复覆盖），
    //     (2VL,256]折叠双流域（bc33核心赢面域：bc25 HW=136 11.6×/bc18 8.2×/bc15 7.2×）；
    // (3) Cpg<=4096：更大Cpg为大Cpg域（归BatchGroupRecompute/mix）。
    // gPerTile>=1的可载性约束由DoOpTiling结构校验承接（HW=1 flat批整g容量gPerTile>=1、
    // gFactor UB精确口径收缩到1仍放不下则拒绝），不满足时框架按优先级自动回落
    // BatchGroupRecompute(120)/mix(200)兜底
    if (commonParams.N * commonParams.G <= FULL_LOAD_MIN_NXG || commonParams.HxW > FULL_LOAD_MAX_HW) {
        return false;
    }
    // 折叠带(2VL,256]cpg分档：未对齐HxW的padded 2D拷贝MTE慢路径在cpg大时惩罚超赢面
    if (commonParams.HxW > 2 * static_cast<int64_t>(commonParams.vectorLen) &&
        commonParams.CPerG > FULL_LOAD_FOLD_MAX_CPERG) {
        return false;
    }
    if (commonParams.CPerG > FULL_LOAD_MAX_CPERG) {
        return false;
    }
    return true;
}

// FuseStage的HW方向tile行距（元素）——行距统一block对齐（与kernel侧逐字对齐；矢量VL跨步的
// 尾段由mask正确处理），大行未对齐flat域按行距约定改写为HxW：
// 行blockLen（HxW*tTypeBytes）未32B对齐且>256B（=4*VecLen，fp32的VRegSize）时2D pad拷贝逐行
// 半块触发MTE慢路径（A5实测：fp32 h63/h64(<=256B)无惩罚、h65(260B)起+40us阶跃、h124(496B)
// 整体1.8×）——行距直接取HxW（tile即flat布局），kernel侧按 hwAlign==HxW 且行blockLen未对齐
// 识别flat域走flat一维装载/搬出+LoadUnAlign/StoreUnAlign VF；对齐形状天然hwAlign==HxW且块
// 对齐，原padded路径行为不变（2D搬运在行距==HxW时与1D等价）。行距约定使全部下游账务
// （FusedGFactorUbBytes/两遍求解/flat容量校验）与kernel实际flat布局buffer一致。
// flat域限定HxW<=2*VL：折叠路径(>2VL)无flat VF，hwAlign改HxW破坏LoadAlign
int64_t GroupNormGradBatchGroupFullLoadTiling::FusedHwAlign() const
{
    int64_t tTypeBytes = GetTypeSize(context_, commonParams.tTypeStr);
    int64_t hwAlign = Ops::Base::CeilAlign(commonParams.HxW, commonParams.blockSize / tTypeBytes);
    if (commonParams.HxW > 1 && (commonParams.HxW * tTypeBytes) % commonParams.blockSize != 0 &&
        commonParams.HxW * tTypeBytes > 4 * static_cast<int64_t>(commonParams.vectorLen) &&
        commonParams.HxW <= 2 * static_cast<int64_t>(commonParams.vectorLen)) {
        hwAlign = commonParams.HxW;
    }
    return hwAlign;
}

// Cpg轴LastReduceSum折叠临时行距（元素）：CPerG>2*VL走折叠路径时为Aligned(foldPoint,8)
// （foldPoint=严格小于ceil(CPerG/VL)的最大2的幂，与kernel侧LastReduceSum同口径，对齐粒度
// blockSize/fp32=8吸收StoreUnAlign块冲刷）；否则SmallR直达无折叠临时返回0（[VecLen]占位
// 由调用方按口径计）
int64_t GroupNormGradBatchGroupFullLoadTiling::FusedCpgFoldStride() const
{
    if (commonParams.CPerG <= 2 * static_cast<int64_t>(commonParams.vectorLen)) {
        return 0;
    }
    int64_t foldPoint = FindNearestPower2(
        Ops::Base::CeilDiv(commonParams.CPerG, static_cast<int64_t>(commonParams.vectorLen)));
    int64_t blockAlignElems = commonParams.blockSize / FLOAT_DTYPE_BYTES;
    return (foldPoint + blockAlignElems - 1) / blockAlignElems * blockAlignElems;
}

// 按精确分配口径计算FuseStage单gFactor的UB占用量（字节，与kernel侧Init的buffer分配逐项
// 一致；行距统一block对齐——矢量VL跨步的尾段由mask正确处理，无需VL对齐分配）：per-g dy/x
// tile双buffer + dx tile双buffer(dx) + mean/rstd双buffer[U]与fp32行(dgamma||dx) + gamma双
// buffer[U]与fp32块(dx) + dgamma/db块双buffer + ds/db块 + sum1/sum2与c2/c3行(dx) +
// LastReduceSum折叠临时（CPerG>2*VL折叠/否则[VecLen]占位）
int64_t GroupNormGradBatchGroupFullLoadTiling::FusedGFactorUbBytes(const int64_t gFactor, const int64_t cpgChunk) const
{
    int64_t uTypeBytes = GetTypeSize(context_, commonParams.uTypeStr);
    int64_t hwAlign = FusedHwAlign();
    int64_t fusedGFactorAlignBlock = Ops::Base::CeilAlign(gFactor, FUSED_GF_ALIGN);
    int64_t fusedCpgAlignBlock = Ops::Base::CeilAlign(commonParams.CPerG, FUSED_GF_ALIGN);
    // per-g tile队列：dy/x双buffer×2队列 + dx双buffer(dx)（分块后[fusedCpgChunk,HwAlign]，
    // 共(4+dx?2)份buffer——此处曾按3份少算导致cpg=128实际分配超UB）
    int64_t bytes = (UB_COPIES_4 + (commonParams.dxIsRequire ? UB_COPIES_2 : 0)) * cpgChunk * hwAlign *
                    GetTypeSize(context_, commonParams.tTypeStr);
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
    // stage1折叠双流暂存（HxW>2*VL走折叠双流VF时[cpgChunk, Aligned(foldPoint,8)]双流，
    // 与DoOpTiling/kernel侧折叠VF同口径；固定项不随gFactor）
    if (commonParams.HxW > 2 * static_cast<int64_t>(commonParams.vectorLen)) {
        int64_t foldPt = FindNearestPower2(
            Ops::Base::CeilDiv(commonParams.HxW, static_cast<int64_t>(commonParams.vectorLen)));
        int64_t blockAlignElems = commonParams.blockSize / FLOAT_DTYPE_BYTES;
        int64_t foldStride = (foldPt + blockAlignElems - 1) / blockAlignElems * blockAlignElems;
        bytes += UB_COPIES_2 * cpgChunk * foldStride * FLOAT_DTYPE_BYTES;
    }
    // LastReduceSum折叠临时：CPerG>2*VL走折叠路径时为[gFAlignBlock, Aligned(foldPoint,8)]；
    // 否则SmallR直达不占折叠临时，恒[VecLen]占位
    int64_t foldStrideAlign = FusedCpgFoldStride();
    if (foldStrideAlign > 0) {
        bytes += fusedGFactorAlignBlock * foldStrideAlign * FLOAT_DTYPE_BYTES;
    } else {
        bytes += static_cast<int64_t>(commonParams.vectorLen) * FLOAT_DTYPE_BYTES;
    }
    return bytes;
}

// FuseStage（融合stage1~3）tiling：两遍求解 + 派生量下发 + NGLoop分核。
// 第一遍gFactor优先（tile按TILE_FLOOR_BYTES保底档预留，三重上限UB精确口径最大值∩G∩
// 并行度上限G/ceil(coreNum/N)，与原固定8K行为一致）；第二遍tile按UB剩余预算自适应放大到
// TILE_CAP_BYTES封顶，域条件两分支（详见第二遍段内注释）
ge::graphStatus GroupNormGradBatchGroupFullLoadTiling::FuseStageTiling()
{
    // ---------- 能力校验：融合VF行AR reduce的foldPoint<=2*VL ----------
    // HxW<=2*VL走单/两段直通；HxW>2*VL走折叠双流VF（魔改LastReduceSum双流），foldPoint=严格
    // 小于ceil(HxW/VL)的最大2的幂（与kernel侧FindNearestPower2同口径），收尾按SmallR口径要求
    // foldPoint<=2*VL（UB墙下hwAlign×T×6份+块驻留<=ub已自然限制HxW<=~10K fp32，此校验防御
    // 兜底），超限回落；HW=1 flat批整g容量（gPerTile>=1，flat批不跨tile拆g）在两遍求解后
    // 按最终档tile校验（见下）
    int64_t hwFoldPoint = 0;
    if (commonParams.HxW > 2 * static_cast<int64_t>(commonParams.vectorLen)) {
        hwFoldPoint = FindNearestPower2(
            Ops::Base::CeilDiv(commonParams.HxW, static_cast<int64_t>(commonParams.vectorLen)));
        OP_TILING_CHECK(
            hwFoldPoint > 2 * static_cast<int64_t>(commonParams.vectorLen),
            OP_LOGI(context_->GetNodeName(), "batch_group_full_load fold 2VL limit. HxW: %ld", commonParams.HxW),
            return ge::GRAPH_PARAM_INVALID);
    }

    // ---------- 基础输入量与行距 ----------
    int64_t coreNum = static_cast<int64_t>(commonParams.coreNum);
    int64_t ubSize = static_cast<int64_t>(commonParams.ubSizePlatForm);
    int64_t tTypeBytes = GetTypeSize(context_, commonParams.tTypeStr);
    int64_t uTypeBytes = GetTypeSize(context_, commonParams.uTypeStr);
    // Cpg方向块行距（block对齐，与FusedGFactorUbBytes/kernel侧一致；矢量VL尾段由mask处理）
    int64_t fusedCpgAlignBlock = Ops::Base::CeilAlign(commonParams.CPerG, FUSED_GF_ALIGN);
    // HW方向tile行距（含大行未对齐flat域的行距约定，见FusedHwAlign）
    int64_t hwAlign = FusedHwAlign();
    // stage1折叠双流暂存行距（HxW>2*VL时Aligned(hwFoldPoint,8)，与kernel侧折叠VF收尾的
    // temp行距outerLoopDstStride同口径；固定项不随gFactor。与Cpg轴的FusedCpgFoldStride分轴）
    int64_t hwFoldStride = 0;
    if (hwFoldPoint > 0) {
        int64_t blockAlignElems = commonParams.blockSize / FLOAT_DTYPE_BYTES;
        hwFoldStride = (hwFoldPoint + blockAlignElems - 1) / blockAlignElems * blockAlignElems;
    }

    // ---------- 每gFactor线性系数与固定项（粗解口径，台阶差由精确校验兜底） ----------
    // 保底档分块行数（fp32字节基准）：HW>1为[g批,HwAlign]G轴g批（Cpg=1）或[gPerTile*Cpg,
    // HwAlign]多g整批（Cpg>1），HW=1为(gF,Cpg)flat元素批——GM跨g整块连续，一次CopyIn抵多g
    int64_t floorChunk = TILE_FLOOR_BYTES / (hwAlign * FLOAT_DTYPE_BYTES);
    if (floorChunk < CONST_ONE) {
        floorChunk = CONST_ONE;
    }
    // tile队列份数：dy/x双buffer×2队列 + dx双buffer(dx)
    int64_t tileCopies = UB_COPIES_4 + (commonParams.dxIsRequire ? UB_COPIES_2 : 0);
    // 每gFactor系数：mean/rstd双buffer(U)与fp32行 + gamma双buffer(U)与fp32块 + dgamma/db块
    // 双buffer + ds/db块 + sum1/sum2与c2/c3行
    int64_t perGfBytes = 0;
    if (commonParams.dgammaIsRequire || commonParams.dxIsRequire) {
        perGfBytes += UB_COPIES_4 * uTypeBytes + UB_COPIES_2 * FLOAT_DTYPE_BYTES;
    }
    if (commonParams.dxIsRequire) {
        perGfBytes += UB_COPIES_2 * fusedCpgAlignBlock * uTypeBytes + fusedCpgAlignBlock * FLOAT_DTYPE_BYTES +
                      UB_COPIES_4 * FLOAT_DTYPE_BYTES;
    }
    if (commonParams.dgammaIsRequire) {
        perGfBytes += UB_COPIES_2 * fusedCpgAlignBlock * FLOAT_DTYPE_BYTES;
    }
    if (commonParams.dbetaIsRequire) {
        perGfBytes += UB_COPIES_2 * fusedCpgAlignBlock * FLOAT_DTYPE_BYTES;
    }
    perGfBytes += UB_COPIES_2 * fusedCpgAlignBlock * FLOAT_DTYPE_BYTES;
    // LastReduceSum折叠临时（CPerG>2*VL时行数随gFAlignBlock摊到每g一行；否则SmallR直达，
    // [VecLen]占位为固定项计入fixedBytes）
    int64_t foldStrideAlign = FusedCpgFoldStride();
    if (foldStrideAlign > 0) {
        perGfBytes += foldStrideAlign * FLOAT_DTYPE_BYTES;
    }
    // 固定项：保底档tile队列 + [VecLen]占位 + stage1折叠双流暂存
    int64_t fixedBytes = tileCopies * floorChunk * hwAlign * tTypeBytes +
                         static_cast<int64_t>(commonParams.vectorLen) * FLOAT_DTYPE_BYTES +
                         UB_COPIES_2 * floorChunk * hwFoldStride * FLOAT_DTYPE_BYTES;

    // ---------- 第一遍：gFactor优先求解（tile按保底档预留） ----------
    int64_t gFactor = (ubSize - UB_RESERVE_SIZE - fixedBytes) / perGfBytes;
    if (gFactor >= FUSED_GF_ALIGN) {
        gFactor = gFactor / FUSED_GF_ALIGN * FUSED_GF_ALIGN;
    }
    gFactor = std::min(gFactor, commonParams.G);
    // 并行度上限：N×ceil(G/gF) >= coreNum（每n至少ceil(coreNum/N)个g块；钳制后块数仍保证
    // N×ceil(coreNum/N) >= coreNum）
    int64_t gBlocksPerN = Ops::Base::CeilDiv(coreNum, commonParams.N);
    if (gBlocksPerN > CONST_ONE) {
        gFactor = std::min(gFactor, std::max(CONST_ONE, commonParams.G / gBlocksPerN));
    }
    // 精确口径校验（递减；gF/Cpg的Block对齐台阶项在此兜底）
    while (gFactor >= CONST_ONE && FusedGFactorUbBytes(gFactor, floorChunk) + UB_RESERVE_SIZE > ubSize) {
        gFactor--;
    }
    OP_TILING_CHECK(
        gFactor < CONST_ONE,
        OP_LOGI(context_->GetNodeName(), "batch_group_full_load fused gFactor not feasible. CPerG: %ld, G: %ld",
                commonParams.CPerG, commonParams.G),
        return ge::GRAPH_PARAM_INVALID);

    // ---------- 第二遍：tile按UB剩余预算自适应放大（TILE_CAP_BYTES封顶，域条件两分支） ----------
    int64_t capChunk = TILE_CAP_BYTES / (hwAlign * FLOAT_DTYPE_BYTES);
    if (capChunk < CONST_ONE) {
        capChunk = CONST_ONE;
    }
    int64_t cpgChunk;
    if (commonParams.HxW == CONST_ONE || floorChunk >= commonParams.CPerG) {
        // gFactor优先域（HW=1 flat全域 + 多g可整批域：保底tile已装得下整g）：gFactor保持第一遍
        // 解，tile吃剩余预算放大（gPerTile增大，gFactor零压缩——HW=1大Cpg的gFactor是稀缺
        // 资源，块级摊薄优先）
        int64_t maxChunk = (ubSize - UB_RESERVE_SIZE - FusedGFactorUbBytes(gFactor, 0)) /
                           (tileCopies * hwAlign * tTypeBytes);
        if (maxChunk < floorChunk) {
            maxChunk = floorChunk; // 防御（第一遍可行保证>=floor）
        }
        cpgChunk = std::min(capChunk, maxChunk);
        // 对齐台阶兜底：tile先让步（gFactor不动）
        while (cpgChunk > floorChunk && FusedGFactorUbBytes(gFactor, cpgChunk) + UB_RESERVE_SIZE > ubSize) {
            cpgChunk--;
        }
    } else {
        // tile优先域（HW>1且保底tile装不下整g=per-g回退角落域）：tile尽量整g到上限档，
        // gFactor按余量重解（可能压缩——角落实验实证tile放大收益大于gFactor压缩代价）；
        // 余量放不下gFactor=1时tile让步回第一遍解（floor为下界，第一遍可行保证终止）
        cpgChunk = std::min(commonParams.CPerG, capChunk);
        int64_t fixedTileBytes = tileCopies * cpgChunk * hwAlign * tTypeBytes +
                                 static_cast<int64_t>(commonParams.vectorLen) * FLOAT_DTYPE_BYTES +
                                 UB_COPIES_2 * cpgChunk * hwFoldStride * FLOAT_DTYPE_BYTES;
        int64_t gFactorTile = (ubSize - UB_RESERVE_SIZE - fixedTileBytes) / perGfBytes;
        if (gFactorTile >= FUSED_GF_ALIGN) {
            gFactorTile = gFactorTile / FUSED_GF_ALIGN * FUSED_GF_ALIGN;
        }
        gFactorTile = std::min(gFactorTile, commonParams.G);
        if (gBlocksPerN > CONST_ONE) {
            gFactorTile = std::min(gFactorTile, std::max(CONST_ONE, commonParams.G / gBlocksPerN));
        }
        while (gFactorTile >= CONST_ONE && FusedGFactorUbBytes(gFactorTile, cpgChunk) + UB_RESERVE_SIZE > ubSize) {
            gFactorTile--;
        }
        if (gFactorTile >= CONST_ONE) {
            gFactor = gFactorTile; // 采纳tile优先解（gFactor压缩+大tile）
        } else {
            while (cpgChunk > floorChunk && FusedGFactorUbBytes(gFactor, cpgChunk) + UB_RESERVE_SIZE > ubSize) {
                cpgChunk--; // tile让步到第一遍gFactor可行
            }
        }
    }
    // HW=1 flat批整g容量（gPerTile>=1，flat批不跨tile拆g）：按最终档tile校验，超限回落
    OP_TILING_CHECK(
        commonParams.HxW == CONST_ONE && cpgChunk * hwAlign < commonParams.CPerG,
        OP_LOGI(context_->GetNodeName(), "batch_group_full_load flat tile capacity. CPerG: %ld", commonParams.CPerG),
        return ge::GRAPH_PARAM_INVALID);

    // ---------- 派生量下发（kernel侧零派生计算） ----------
    // 各量按最终gFactor计算；Cpg/HW行距复用本函数同口径局部量
    fusedCpgChunk_ = static_cast<uint32_t>(cpgChunk);
    fusedGFactor_ = static_cast<uint32_t>(gFactor);
    // stage1折叠双流暂存元素数/每流（与FusedGFactorUbBytes同口径：HxW>2*VL时
    // [fusedCpgChunk, Aligned(foldPoint,8)]；否则0不分配）
    fusedFoldTmpElems_ = (hwFoldStride > 0) ? static_cast<uint32_t>(cpgChunk * hwFoldStride) : 0;
    fusedGLoopCnt_ = Ops::Base::CeilDiv(commonParams.G, gFactor);
    fusedGTailBlockLen_ = commonParams.G % gFactor;
    fusedGFactorAlignBlock_ = Ops::Base::CeilAlign(gFactor, FUSED_GF_ALIGN);
    fusedCpgAlignBlock_ = fusedCpgAlignBlock;
    fusedHwAlign_ = hwAlign;
    // LastReduceSum折叠临时元素数（与FusedGFactorUbBytes同口径：CPerG>2*VL时
    // gFAlignBlock×Aligned(foldPoint,8)行展开；否则恒[VecLen]占位）
    fusedReduceTmpElems_ = (foldStrideAlign > 0) ? static_cast<uint32_t>(fusedGFactorAlignBlock_ * foldStrideAlign) :
                                                   commonParams.vectorLen;
    sInv_ = 1.0f / static_cast<float>(commonParams.CPerG * commonParams.HxW);

    // ---------- NGLoop分核 ----------
    // N×G/GFactor个数据块均分各核：主核fusedNGLoopPerCore块（尾核块数kernel侧派生）；
    // g方向非合轴分块，G尾块由kernel侧按fusedGLoopCnt定位
    int64_t ngLoopBlocks = commonParams.N * fusedGLoopCnt_;
    int64_t ngLoopPerCore = Ops::Base::CeilDiv(ngLoopBlocks, coreNum);
    fusedNGLoopPerCore_ = static_cast<uint32_t>(ngLoopPerCore);
    fusedUsedCoreNum_ = static_cast<uint32_t>(Ops::Base::CeilDiv(ngLoopBlocks, ngLoopPerCore));
    return ge::GRAPH_SUCCESS;
}

// stage4：NC reduce成C（dgamma/dbeta两流），复用ra_reduce_common公共件——全量UB/全量核/
// VL/blockSize与两流require经prepare直传（无SIMT DataCache预留；与kernel侧NlaseReduce::Init
// 口径对齐），流数感知的预算切分收敛在NCreduceTiling内部
ge::graphStatus GroupNormGradBatchGroupFullLoadTiling::Stage4Tiling()
{
    RaReduceCommonPrepareParam raParam;
    raParam.c = commonParams.C;                                      // 输出C总长（workspace行宽）
    raParam.reduceNCnt = commonParams.N;                             // reduce的N数量（workspace行数）
    raParam.elemSize = GetTypeSize(context_, commonParams.uTypeStr); // 输出dtype字节数
    raParam.ubSize = static_cast<uint32_t>(commonParams.ubSizePlatForm);
    raParam.coreNum = commonParams.coreNum;
    raParam.blockSize = commonParams.blockSize;
    raParam.vectorLen = commonParams.vectorLen;
    raParam.isReqDgamma = commonParams.dgammaIsRequire;
    raParam.isReqDbeta = commonParams.dbetaIsRequire;
    OP_TILING_CHECK(NCreduceTiling(raParam, raReduce_) != ge::GRAPH_SUCCESS,
                    OP_LOGI(context_->GetNodeName(), "batch_group_full_load stage4 not capable"),
                    return ge::GRAPH_PARAM_INVALID);
    stage4UsedCoreNum_ = static_cast<uint32_t>(raReduce_.coreNum);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GroupNormGradBatchGroupFullLoadTiling::DoOpTiling()
{
    // 各段切分不可行时GRAPH_PARAM_INVALID透传给注册路由（本模板优先级110先于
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
    // workspace布局（float元素）：wsDb[NC] | wsDg[NC]（FuseStage块内直写，stage4按[N][C]行读）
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
    // blockDim覆盖FuseStage与stage4两者的用核数
    uint32_t blockDim = std::max(fusedUsedCoreNum_, stage4UsedCoreNum_);
    context_->SetBlockDim(blockDim);
    // kernel含SyncAll（FuseStage→stage4的工作区交换），必须schedule mode 1
    context_->SetScheduleMode(1);
    tilingData.SaveToBuffer(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity());
    context_->GetRawTilingData()->SetDataSize(tilingData.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

void GroupNormGradBatchGroupFullLoadTiling::SetTilingData()
{
    tilingData.batchGroupFullLoadBase.set_N(commonParams.N);                                         // N
    tilingData.batchGroupFullLoadBase.set_C(commonParams.C);                                         // C
    tilingData.batchGroupFullLoadBase.set_G(commonParams.G);                                         // G
    tilingData.batchGroupFullLoadBase.set_HW(commonParams.HxW);                                      // H*W
    tilingData.batchGroupFullLoadBase.set_ubSize(static_cast<int32_t>(commonParams.ubSizePlatForm)); // 平台UB大小
    tilingData.batchGroupFullLoadBase.set_dxIsRequire(commonParams.dxIsRequire ? 1 : 0);             // dx是否需要
    tilingData.batchGroupFullLoadBase.set_dgammaIsRequire(commonParams.dgammaIsRequire ? 1 : 0);     // dgamma是否需要
    tilingData.batchGroupFullLoadBase.set_dbetaIsRequire(commonParams.dbetaIsRequire ? 1 : 0);       // dbeta是否需要
    tilingData.batchGroupFullLoadBase.set_fusedUsedCoreNum(fusedUsedCoreNum_);                       // 使用的核数
    tilingData.batchGroupFullLoadBase.set_fusedGFactor(fusedGFactor_);                               // G方向标准块
    tilingData.batchGroupFullLoadBase.set_fusedNGLoopPerCore(fusedNGLoopPerCore_);                   // 主核NGLoop块数
    tilingData.batchGroupFullLoadBase.set_fusedCpgChunk(fusedCpgChunk_); // tile的Cpg分块行数
    tilingData.batchGroupFullLoadBase.set_fusedGFactorAlignBlock(
        static_cast<uint32_t>(fusedGFactorAlignBlock_));                                        // gF的Block对齐行距
    tilingData.batchGroupFullLoadBase.set_fusedGLoopCnt(static_cast<uint32_t>(fusedGLoopCnt_)); // G块数
    tilingData.batchGroupFullLoadBase.set_fusedGTailBlockLen(static_cast<uint32_t>(fusedGTailBlockLen_)); // G尾块大小
    tilingData.batchGroupFullLoadBase.set_fusedCpgAlignBlock(static_cast<uint32_t>(fusedCpgAlignBlock_)); // Cpg方向行距
    tilingData.batchGroupFullLoadBase.set_fusedHwAlign(static_cast<uint32_t>(fusedHwAlign_));             // HW方向行距
    tilingData.batchGroupFullLoadBase.set_fusedReduceTmpElems(fusedReduceTmpElems_); // LastReduceSum折叠临时
    tilingData.batchGroupFullLoadBase.set_fusedFoldTmpElems(fusedFoldTmpElems_);     // stage1折叠双流暂存
    tilingData.batchGroupFullLoadBase.set_sInv(sInv_);                               // 1/(CPerG*HxW)

    // stage4：计算结果经专职函数一次性落盘（tilingData.raReduceCommon初值为全0，不落盘则kernel侧
    // stage4读到N=0/C=0直接空转，dgamma/dbeta不落盘；非本mode字段置0由NCreduceTiling保证）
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
    OP_LOGD(opName, "fusedUsedCoreNum:        %u.", fusedUsedCoreNum_);
    OP_LOGD(opName, "fusedGFactor:            %u.", fusedGFactor_);
    OP_LOGD(opName, "fusedNGLoopPerCore:      %u.", fusedNGLoopPerCore_);
    OP_LOGD(opName, "fusedCpgChunk:           %u.", fusedCpgChunk_);
    OP_LOGD(opName, "fusedGFactorAlignBlock:  %ld.", fusedGFactorAlignBlock_);
    OP_LOGD(opName, "fusedGLoopCnt:           %ld.", fusedGLoopCnt_);
    OP_LOGD(opName, "fusedGTailBlockLen:      %ld.", fusedGTailBlockLen_);
    OP_LOGD(opName, "fusedCpgAlignBlock:      %ld.", fusedCpgAlignBlock_);
    OP_LOGD(opName, "fusedHwAlign:            %ld.", fusedHwAlign_);
    OP_LOGD(opName, "fusedReduceTmpElems:     %u.", fusedReduceTmpElems_);
    OP_LOGD(opName, "fusedFoldTmpElems:       %u.", fusedFoldTmpElems_);
    OP_LOGD(opName, "sInv:                    %f.", sInv_);
    OP_LOGD(opName, "stage4UsedCoreNum:       %u.", stage4UsedCoreNum_);
}

// 注册 BatchGroupFullLoad 模板 tiling（优先级110：empty=100空tensor兜底之后、
// BatchGroupRecompute=120之前，批全载甜点域由本类接管，域外回落BatchGroupRecompute(120)/
// mix(200)兜底）
REGISTER_TILING_TEMPLATE("GroupNormGrad", GroupNormGradBatchGroupFullLoadTiling, 110);
} // namespace optiling
