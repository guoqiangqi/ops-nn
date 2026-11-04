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
 * \file group_norm_grad_batch_group_full_load_tiling_arch35.cpp
 * \brief BatchGroupFullLoad模板（原gFullLoadPerf，2026-11-04按模板定位更名并重设路由）tiling
 * （优先级110，tilingKey 631~635）：
 * 路由链（2026-11-04重设计）：empty(100) → BatchGroupFullLoad(110) → BatchGroupRecompute(120)
 * → mix(200)兜底。本模板只承接批全载甜点域（IsCapable三条门限，简化版）：NG>512（批载
 * 摊薄下界）+ Cpg<=4096 + HxW<=2*VL（融合VF单/两段直通域，未对齐HxW直通域实测无劣化，
 * 折叠路径不在本域）。gPerTile>=1可载性由DoOpTiling结构校验承接。域外回落
 * BatchGroupRecompute(120)/mix(200)。
 * 域内准入仍由DoOpTiling能力校验决定——①融合VF行归约HxW<=2*VL单/两段（HxW>2*VL的
 * 折叠双流VF已随路由重设计移出本模板域，代码保留）——foldPoint<=2*VL校验+折叠暂存
 * [fusedCpgChunk,Aligned(foldPoint,8)]双流按最终档tile推导下发fusedFoldTmpElems并记账；
 * ②HW=1 flat批整g容量（gPerTile>=1，flat批不跨tile拆g；两遍求解后按最终档tile校验）；
 * ③gFactor UB精确口径校验（g批全加载[gF,CpgAlign]各块放不下则gFactor一路收缩到1，仍放不下
 * 返回GRAPH_PARAM_INVALID）；④stage4的NCreduceTiling校验。不满足返回失败，框架按优先级自动
 * 回落BatchGroupRecompute/mix兜底。CPerG>2*VL时stage2走LastReduceSum折叠路径（折叠临时[gFAlignBlock,
 * Aligned(foldPoint,8)]按gFactor/CPerG推导下发fusedReduceTmpElems，与FusedGFactorUbBytes
 * 同口径记账）。
 * kernel主体为FuseStage123架构（BatchGroupRecompute的stage1~stage3融合为单loop：每核NGLoop块loop，块=
 * [fusedGFactor]组，块内一遍完成ds/db→dgamma/dbeta→sum1/sum2→c2/c3→dx；per-g tile按
 * fusedCpgChunk行Cpg方向分块搬运），stage4复用ra_reduce_common公共件做dgamma/dbeta的N轴
 * reduce。
 * tiling职责（BatchGroupRecompute stage2样式）：两遍求解——第一遍gFactor优先（tile按TILE_FLOOR_BYTES保底
 * 档预留，三重上限UB精确口径最大值∩G∩并行度上限G/ceil(coreNum/N)，与原固定8K行为一致）；
 * 第二遍tile按UB剩余预算自适应放大到TILE_CAP_BYTES封顶（域条件：HW=1全域与多g可整批域
 * gFactor不动tile吃余额——HW=1大Cpg的gFactor是稀缺资源；HW>1且保底tile装不下整g的per-g
 * 回退角落域tile优先尽量整g、gFactor按余量重解）→NGLoop分核（N×G/GFactor个数据块均分各核，
 * 主核fusedNGLoopPerCore块、尾核块数kernel侧派生）→派生量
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
// ---- 模板定位域门限常量（2026-11-04 路由重设计简化版，A5=56核/VL=64实测标定） ----
// 单g尺寸上限：Cpg>4096为大Cpg域（归BatchGroupRecompute/mix）；HxW>256为折叠路径实测
// 劣化带（fuzz fzx族1.06~1.38×）。(2VL,256]折叠带为bc33核心域（bc25 HW=136 11.6×/
// bc18 HW=192 8.2×/bc15 HW=167 7.2× vs旧mix实测）——对齐HxW折叠全赢，未对齐HxW折叠
// padded 2D拷贝有MTE慢路径但赢面足够大；flat域修复限定HxW<=2*VL（折叠路径无flat VF，
// hwAlign改HxW会破坏LoadAlign行首对齐）
constexpr int64_t FULL_LOAD_MAX_CPERG = 4096;
constexpr int64_t FULL_LOAD_MAX_HW = 256;
// 折叠带(2VL,256]的cpg上限：未对齐HxW折叠走padded 2D拷贝有MTE慢路径，cpg大(数据量大)时
// 惩罚超赢面（fzp_n32_g32_c64_h129 cpg=64实测1.71×回归）；bc33全量cpg=1不受影响，
// 赢面case cpg≤12（fzu_n46_g33_c7_h167 0.66×/fzu_n135_g41_c12_h156f 0.57×）
constexpr int64_t FULL_LOAD_FOLD_MAX_CPERG = 16;
// NG批载摊薄下界（单一门限）：NG<=512的hw1/小单g族实测1.08~1.9×劣化（块数少批摊薄
// 不足，为旧g_full/c_full one-pass强域）；gPerTile>=1的可载性由DoOpTiling结构校验承接
constexpr int64_t FULL_LOAD_MIN_NXG = 512;
// per-g tile的Cpg方向分块行数两档口径（单tile buffer，fp32字节基准）：
// TILE_FLOOR_BYTES保底档——第一遍gFactor优先求解的tile预留（HW=1/多g可整批域的最终档，
// 与原固定8K行为一致）；TILE_CAP_BYTES上限档——第二遍tile按UB剩余预算自适应放大的封顶
// （角落实验实证32K档大burst收益），两遍求解详见DoOpTiling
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

// 严格小于value的最大2的幂（与kernel侧LastReduceSum的foldPoint同口径：value<=1返回0，
// <=2返回1，<=4返回2，此后为2^floor(log2(value-1))——即LastReduceSum折叠路径的foldPoint）
int64_t FindNearestPower2(const int64_t value)
{
    constexpr int64_t CONST_TWO = 2;
    if (value <= CONST_ONE) {
        return 0;
    }
    if (value <= CONST_TWO) {
        return CONST_ONE;
    }
    int64_t pow = CONST_TWO;
    while (pow * CONST_TWO < value) {
        pow *= CONST_TWO;
    }
    return pow;
}
} // namespace

// BatchGroupFullLoad模板 tiling（优先级110，tilingKey 631~635）：批全载甜点域FuseStage123。
// 独立模板实现（不与mix/full_load/BatchGroupRecompute系列共用tilingdata），stage4复用ra_reduce_common。
// 甜点域（IsCapable域门限，2026-11-04路由重设计简化版）：NG>512 && Cpg<=4096 && HxW<=2*VL，
// 域外回落BatchGroupRecompute(120)/mix(200)兜底。
// 计算划分2段：FuseStage（融合stage1~3：per-g ds/db→dgamma/dbeta→sum1/sum2→c2/c3→dx，
// NGLoop分核） + stage4（NC reduce成C，复用ra_reduce_common）
class GroupNormGradBatchGroupFullLoadTiling : public GroupNormGradTilingBase {
public:
    explicit GroupNormGradBatchGroupFullLoadTiling(gert::TilingContext* context) : GroupNormGradTilingBase(context) {}

protected:
    // 1、获取INPUT/OUTPUT/ATTR信息（含HxW/require开关解析与dtype合法性校验）
    ge::graphStatus GetShapeAttrsInfo() override;
    // 3、模板能力自判（批全载甜点域门限；平台sanity）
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
    // dtype字节数（fp32=4/fp16=2/bf16=2；非法dtype输出详细错误日志并返回0；与batch_group_recompute同源）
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
    int64_t FusedGFactorUbBytes(const int64_t gFactor, const int64_t cpgChunk) const;

private:
    const char* opName = "GroupNormGrad";
    GroupNormGradBatchGroupFullLoadTilingData tilingData;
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
    uint32_t fusedReduceTmpElems_ = 0; // LastReduceSum折叠临时元素数（CPerG>2VL折叠/否则[VecLen]）
    uint32_t fusedFoldTmpElems_ = 0;   // stage1折叠双流暂存元素数/每流（HxW>2VL折叠/否则0）
    float sInv_ = 1.0f;
    // stage4（ra_reduce_common）
    ra_reduce_common raReduce_;
    uint32_t stage4UsedCoreNum_ = 0;
    // workspace（float元素数）
    int64_t workSpaceSize_ = 0;
    uint32_t modeKey_ = 640;
};

ge::graphStatus GroupNormGradBatchGroupFullLoadTiling::GetShapeAttrsInfo()
{
    // ---- 域外早退（多模板共存host开销最小化，2026-11-04 A5实测标定） ----
    // 本模板优先级110先于BatchGroupRecompute(120)/mix(200)被尝试，域外case若走完整
    // GetShapeAttrsInfo+GetPlatformInfo+IsCapable才退出，mix兜底case每次执行白付两遍
    // 全量解析（A5实测mix小case整体+1~2.5us、最深1.46×）——三条域门限只依赖dy shape
    // 三个维、num_groups与compileInfo的vectorLen，域外直接GRAPH_PARAM_INVALID回落
    // （约7次gert调用），判定与IsCapable逐字同口径（quick gate通过集==IsCapable通过集）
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
        const int64_t quickVl = static_cast<int64_t>(quickInfo->vectorLen) / FLOAT_DTYPE_BYTES;
        if (quickN * (*quickG) <= FULL_LOAD_MIN_NXG || quickHw > FULL_LOAD_MAX_HW ||
            (quickHw > 2 * quickVl && quickCpg > FULL_LOAD_FOLD_MAX_CPERG) ||
            quickCpg > FULL_LOAD_MAX_CPERG) {
            return ge::GRAPH_PARAM_INVALID; // 域外早退：跳过本模板，框架按优先级回落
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
        OP_LOGE(context_->GetNodeName(), "batch_group_full_load dtype not supported."), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

bool GroupNormGradBatchGroupFullLoadTiling::IsCapable()
{
    // 平台信息 sanity（compile info异常时不可用）
    if (commonParams.ubSizePlatForm == 0 || commonParams.coreNum == 0 || commonParams.blockSize == 0 ||
        commonParams.vectorLen == 0) {
        return false;
    }

    // 架构门限：本模板仅在DAV_3510/DAV_5102验证（其余regbase架构回落batch_group_recompute/mix既有模板，
    // 避免未验证路径）
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context_->GetPlatformInfo());
    auto npuArch = ascendcPlatform.GetCurNpuArch();
    if (npuArch != NpuArch::DAV_3510 && npuArch != NpuArch::DAV_5102) {
        return false;
    }
    // ---- 模板定位域门限（2026-11-04 路由重设计简化版：empty=100 → 本模板110 →
    // BatchGroupRecompute=120 → mix=200兜底，按模板特性划分case从属） ----
    // 本模板（单核gTile+单次gFactor批载全载+one pass）甜点域三条门限，域外回落后续：
    // (1) NG>512：批载摊薄下界——NG<=512时NGLoop块数少批摊薄不足（NG<=56小形状族
    //     实测1.1~1.9×、NG=64~512的hw1大cpg与小单g族实测1.08~1.28×），均为旧mix
    //     g_full/c_full one-pass强域；
    // (2) Cpg<=4096：更大Cpg为大Cpg域（归BatchGroupRecompute/mix）；
    // (3) HxW<=256：<=2*VL(=128)融合VF单/两段直通域（未对齐flat域修复覆盖），
    //     (2VL,256]折叠双流域（bc33核心赢面域：bc25 HW=136 11.6×/bc18 8.2×/bc15 7.2×）。
    // gPerTile>=1的可载性约束由DoOpTiling结构校验承接（HW=1 flat批整g容量
    // gPerTile>=1、gFactor UB精确口径收缩到1仍放不下则拒绝），不满足时框架按
    // 优先级自动回落BatchGroupRecompute(120)/mix(200)兜底。
    if (NxG_ <= FULL_LOAD_MIN_NXG || commonParams.HxW > FULL_LOAD_MAX_HW) {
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

// 按精确分配口径计算FuseStage单gFactor的UB占用量（字节，与kernel侧Init的buffer分配逐项
// 一致；行距统一block对齐——矢量VL跨步的尾段由mask正确处理，无需VL对齐分配）：per-g dy/x
// tile双buffer + dx tile双buffer(dx) + mean/rstd双buffer[U]与fp32行(dgamma||dx) + gamma双
// buffer[U]与fp32块(dx) + dgamma/db块双buffer + ds/db块 + sum1/sum2与
// c2/c3行(dx) + LastReduceSum折叠临时（CPerG>2*VL折叠/否则[VecLen]占位）。
// cpgChunk为入参（两遍求解的当前tile档；传0即tile项清零=非tile项精确占用）
int64_t GroupNormGradBatchGroupFullLoadTiling::FusedGFactorUbBytes(const int64_t gFactor, const int64_t cpgChunk) const
{
    int64_t tTypeBytes = GetTypeSize(context_, commonParams.tTypeStr);
    int64_t uTypeBytes = GetTypeSize(context_, commonParams.uTypeStr);
    // 行距统一block对齐（与kernel侧逐字对齐；矢量VL跨步的尾段由mask正确处理）
    int64_t fusedGFactorAlignBlock = Ops::Base::CeilAlign(gFactor, FUSED_GF_ALIGN);
    int64_t fusedCpgAlignBlock = Ops::Base::CeilAlign(commonParams.CPerG, FUSED_GF_ALIGN);
    // 大行未对齐flat域（2026-11-03 A5实测MTE 2D pad拷贝慢路径修复，行距约定方案）：行blockLen
    // （HxW*tTypeBytes）未32B对齐且>256B（=VecLen_*sizeof(float)）时2D pad拷贝逐行半块触发MTE
    // 慢路径（fp32 h63/h64(<=256B)无惩罚、h65(260B)起+40us阶跃、h124(496B)1.8×实测）——行距
    // 直接取HxW（tile即flat布局），kernel侧按 hwAlign==HxW 且行blockLen未对齐 识别flat域走
    // flat一维装载/搬出+LoadUnAlign/StoreUnAlign VF；对齐形状天然hwAlign==HxW且块对齐，原
    // padded路径行为不变（2D搬运在行距==HxW时与1D等价）。此处改写hwAlign使全部下游账务
    // （FusedGFactorUbBytes/两遍求解/flat容量校验）与kernel实际flat布局buffer一致
    int64_t hwAlign = Ops::Base::CeilAlign(commonParams.HxW, commonParams.blockSize / tTypeBytes);
    if (commonParams.HxW > 1 && (commonParams.HxW * tTypeBytes) % commonParams.blockSize != 0 &&
        commonParams.HxW * tTypeBytes > 4 * static_cast<int64_t>(commonParams.vectorLen) &&
        commonParams.HxW <= 2 * static_cast<int64_t>(commonParams.vectorLen)) {
        hwAlign = commonParams.HxW; // flat域限定<=2*VL：折叠路径(>2VL)无flat VF，hwAlign改HxW破坏LoadAlign
    }
    // per-g tile队列：dy/x双buffer×2队列 + dx双buffer(dx)（分块后[fusedCpgChunk,HwAlign]，
    // 共(4+dx?2)份buffer——此处曾按3份少算导致cpg=128实际分配超UB）
    int64_t bytes = (UB_COPIES_4 + (commonParams.dxIsRequire ? UB_COPIES_2 : 0)) * cpgChunk * hwAlign * tTypeBytes;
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
    // LastReduceSum折叠临时：CPerG>2*VL走折叠路径时为[gFAlignBlock, Aligned(foldPoint,8)]
    // （foldPoint=严格小于ceil(CPerG/VL)的最大2的幂，与kernel侧LastReduceSum同口径）；
    // 否则SmallR直达不占折叠临时，恒[VecLen]占位
    if (commonParams.CPerG > 2 * static_cast<int64_t>(commonParams.vectorLen)) {
        int64_t foldPoint = FindNearestPower2(
            Ops::Base::CeilDiv(commonParams.CPerG, static_cast<int64_t>(commonParams.vectorLen)));
        int64_t foldStrideAlign = (foldPoint + commonParams.blockSize / FLOAT_DTYPE_BYTES - 1) /
                                  (commonParams.blockSize / FLOAT_DTYPE_BYTES) *
                                  (commonParams.blockSize / FLOAT_DTYPE_BYTES);
        bytes += fusedGFactorAlignBlock * foldStrideAlign * FLOAT_DTYPE_BYTES;
    } else {
        bytes += static_cast<int64_t>(commonParams.vectorLen) * FLOAT_DTYPE_BYTES;
    }
    return bytes;
}

ge::graphStatus GroupNormGradBatchGroupFullLoadTiling::DoOpTiling()
{
    // ---------- 能力校验（第二层拦截，名义门限放开后由此承接全部准入） ----------
    // 融合VF行AR reduce：HxW<=2*VL走单/两段；HxW>2*VL走折叠双流VF（魔改LastReduceSum双流），
    // foldPoint=严格小于ceil(HxW/VL)的最大2的幂（与kernel侧FindNearestPower2同口径），
    // 收尾按SmallR口径要求foldPoint<=2*VL（UB墙下hwAlign×T×6份+块驻留<=ub已自然限制
    // HxW<=~10K fp32，此校验防御兜底），超限回落
    int64_t hwFoldPoint = 0;
    if (commonParams.HxW > 2 * static_cast<int64_t>(commonParams.vectorLen)) {
        hwFoldPoint = FindNearestPower2(
            Ops::Base::CeilDiv(commonParams.HxW, static_cast<int64_t>(commonParams.vectorLen)));
        OP_TILING_CHECK(
            hwFoldPoint > 2 * static_cast<int64_t>(commonParams.vectorLen),
            OP_LOGI(context_->GetNodeName(), "batch_group_full_load fold 2VL limit. HxW: %ld", commonParams.HxW),
            return ge::GRAPH_PARAM_INVALID);
    }
    // HW=1 flat批整g容量（gPerTile>=1，flat批不跨tile拆g）在两遍求解后按最终档tile校验（见下）

    // ---------- 基础输入量 ----------
    int64_t coreNum = static_cast<int64_t>(commonParams.coreNum);
    int64_t ubSize = static_cast<int64_t>(commonParams.ubSizePlatForm);
    int64_t tTypeBytes = GetTypeSize(context_, commonParams.tTypeStr);
    int64_t uTypeBytes = GetTypeSize(context_, commonParams.uTypeStr);
    // Cpg方向块行距（block对齐，与FusedGFactorUbBytes/kernel侧一致；矢量VL尾段由mask处理）
    int64_t fusedCpgAlignBlock = Ops::Base::CeilAlign(commonParams.CPerG, FUSED_GF_ALIGN);
    // 大行未对齐flat域（2026-11-03 A5实测MTE 2D pad拷贝慢路径修复，行距约定方案）：行blockLen
    // （HxW*tTypeBytes）未32B对齐且>256B（=VecLen_*sizeof(float)）时2D pad拷贝逐行半块触发MTE
    // 慢路径（fp32 h63/h64(<=256B)无惩罚、h65(260B)起+40us阶跃、h124(496B)1.8×实测）——行距
    // 直接取HxW（tile即flat布局），kernel侧按 hwAlign==HxW 且行blockLen未对齐 识别flat域走
    // flat一维装载/搬出+LoadUnAlign/StoreUnAlign VF；对齐形状天然hwAlign==HxW且块对齐，原
    // padded路径行为不变（2D搬运在行距==HxW时与1D等价）。此处改写hwAlign使全部下游账务
    // （FusedGFactorUbBytes/两遍求解/flat容量校验）与kernel实际flat布局buffer一致
    int64_t hwAlign = Ops::Base::CeilAlign(commonParams.HxW, commonParams.blockSize / tTypeBytes);
    if (commonParams.HxW > 1 && (commonParams.HxW * tTypeBytes) % commonParams.blockSize != 0 &&
        commonParams.HxW * tTypeBytes > 4 * static_cast<int64_t>(commonParams.vectorLen) &&
        commonParams.HxW <= 2 * static_cast<int64_t>(commonParams.vectorLen)) {
        hwAlign = commonParams.HxW; // flat域限定<=2*VL：折叠路径(>2VL)无flat VF，hwAlign改HxW破坏LoadAlign
    }

    // ---------- stage1折叠双流暂存行距（HxW>2*VL时Aligned(hwFoldPoint,8)，与kernel侧折叠VF
    // 收尾的temp行距outerLoopDstStride同口径；固定项不随gFactor。与stage2的CPerG轴
    // foldStrideAlign分轴命名） ----------
    int64_t hwFoldStride = 0;
    if (hwFoldPoint > 0) {
        int64_t blockAlignElems = commonParams.blockSize / FLOAT_DTYPE_BYTES;
        hwFoldStride = (hwFoldPoint + blockAlignElems - 1) / blockAlignElems * blockAlignElems;
    }

    // ---------- fusedCpgChunk/fusedGFactor第一遍：gFactor优先求解（tile按保底档预留，
    // 与原固定8K行为一致） ----------
    // 保底档分块行数（fp32字节基准）：HW>1为[g批,HwAlign]G轴g批（Cpg=1）或[gPerTile*Cpg,
    // HwAlign]多g整批（Cpg>1），HW=1为(gF,Cpg)flat元素批——GM跨g整块连续，一次CopyIn抵多g
    int64_t floorChunk = TILE_FLOOR_BYTES / (hwAlign * FLOAT_DTYPE_BYTES);
    if (floorChunk < CONST_ONE) {
        floorChunk = CONST_ONE;
    }
    int64_t tileCopies = UB_COPIES_4 + (commonParams.dxIsRequire ? UB_COPIES_2 : 0);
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
    // LastReduceSum折叠临时（CPerG>2*VL时行数随gFAlignBlock摊到每g一行；否则SmallR直达
    // 恒[VecLen]固定占位不随gFactor变化）
    int64_t foldStrideAlign = 0;
    if (commonParams.CPerG > 2 * static_cast<int64_t>(commonParams.vectorLen)) {
        int64_t foldPoint = FindNearestPower2(
            Ops::Base::CeilDiv(commonParams.CPerG, static_cast<int64_t>(commonParams.vectorLen)));
        int64_t blockAlignElems = commonParams.blockSize / FLOAT_DTYPE_BYTES;
        foldStrideAlign = (foldPoint + blockAlignElems - 1) / blockAlignElems * blockAlignElems;
        perGfBytes += foldStrideAlign * FLOAT_DTYPE_BYTES;
    }
    int64_t fixedBytes = tileCopies * floorChunk * hwAlign * tTypeBytes +
                         static_cast<int64_t>(commonParams.vectorLen) * FLOAT_DTYPE_BYTES +
                         UB_COPIES_2 * floorChunk * hwFoldStride * FLOAT_DTYPE_BYTES;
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
    while (gFactor >= CONST_ONE && FusedGFactorUbBytes(gFactor, floorChunk) + UB_RESERVE_SIZE > ubSize) {
        gFactor--;
    }
    OP_TILING_CHECK(
        gFactor < CONST_ONE,
        OP_LOGI(context_->GetNodeName(), "batch_group_full_load fused gFactor not feasible. CPerG: %ld, G: %ld",
                commonParams.CPerG, commonParams.G),
        return ge::GRAPH_PARAM_INVALID);

    // ---------- 第二遍：tile按UB剩余预算自适应放大（域条件两分支） ----------
    int64_t capChunk = TILE_CAP_BYTES / (hwAlign * FLOAT_DTYPE_BYTES);
    if (capChunk < CONST_ONE) {
        capChunk = CONST_ONE;
    }
    int64_t cpgChunk;
    if (commonParams.HxW == CONST_ONE || floorChunk >= commonParams.CPerG) {
        // gFactor优先域（HW=1 flat全域 + 多g可整批域：保底tile已装得下整g）：gFactor保持
        // 第一遍解，tile吃剩余预算放大（gPerTile增大，gFactor零压缩——HW=1大Cpg的gFactor
        // 是稀缺资源，块级摊薄优先）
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
    fusedCpgChunk_ = static_cast<uint32_t>(cpgChunk);
    // stage1折叠双流暂存元素数/每流（与FusedGFactorUbBytes同口径：HxW>2*VL时
    // [fusedCpgChunk, Aligned(foldPoint,8)]；否则0不分配）
    fusedFoldTmpElems_ = (hwFoldStride > 0) ? static_cast<uint32_t>(cpgChunk * hwFoldStride) : 0;
    fusedGFactor_ = static_cast<uint32_t>(gFactor);

    // ---------- 派生量下发（kernel侧零派生计算）：G方向派生 + 各轴对齐行距 + sInv ----------
    // 各量按最终gFactor计算；Cpg/HW行距复用DoOpTiling开头的同口径局部量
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

    // ---------- stage4（NC reduce成C，复用ra_reduce_common公共件） ----------
    // 输出C总长（workspace行宽）、reduce的N数量（workspace行数）、输出dtype字节数；
    // UB预算按平台全量UB对半分再双buffer，块对齐（batch_group_recompute stage4同款，无SIMT DataCache预留）
    RaReduceCommonParam raParam;
    raParam.c = commonParams.C;
    raParam.reduceNCnt = commonParams.N;
    raParam.elemSize = GetTypeSize(context_, commonParams.uTypeStr);
    raParam.ubAllowedSize = static_cast<uint32_t>((ubSize / 2 / 2 / commonParams.blockSize) * commonParams.blockSize);
    raParam.coreNum = commonParams.coreNum;
    raParam.blockSize = commonParams.blockSize;
    OP_TILING_CHECK(NCreduceTiling(raParam, raReduce_) != ge::GRAPH_SUCCESS,
                    OP_LOGI(context_->GetNodeName(), "batch_group_full_load stage4 not capable"),
                    return ge::GRAPH_PARAM_INVALID);
    stage4UsedCoreNum_ = raReduce_.get_coreNum();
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
    workSpaceSize_ = WS_NC_BUF_COUNT * NxC_;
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
    tilingData.batchGroupFullLoadBase.set_N(commonParams.N);
    tilingData.batchGroupFullLoadBase.set_C(commonParams.C);
    tilingData.batchGroupFullLoadBase.set_G(commonParams.G);
    tilingData.batchGroupFullLoadBase.set_HW(commonParams.HxW);
    tilingData.batchGroupFullLoadBase.set_ubSize(static_cast<int32_t>(commonParams.ubSizePlatForm));
    tilingData.batchGroupFullLoadBase.set_dxIsRequire(commonParams.dxIsRequire ? 1 : 0);
    tilingData.batchGroupFullLoadBase.set_dgammaIsRequire(commonParams.dgammaIsRequire ? 1 : 0);
    tilingData.batchGroupFullLoadBase.set_dbetaIsRequire(commonParams.dbetaIsRequire ? 1 : 0);
    tilingData.batchGroupFullLoadBase.set_fusedUsedCoreNum(fusedUsedCoreNum_);
    tilingData.batchGroupFullLoadBase.set_fusedGFactor(fusedGFactor_);
    tilingData.batchGroupFullLoadBase.set_fusedNGLoopPerCore(fusedNGLoopPerCore_);
    tilingData.batchGroupFullLoadBase.set_fusedCpgChunk(fusedCpgChunk_);
    tilingData.batchGroupFullLoadBase.set_fusedGFactorAlignBlock(static_cast<uint32_t>(fusedGFactorAlignBlock_));
    tilingData.batchGroupFullLoadBase.set_fusedGLoopCnt(static_cast<uint32_t>(fusedGLoopCnt_));
    tilingData.batchGroupFullLoadBase.set_fusedGTailBlockLen(static_cast<uint32_t>(fusedGTailBlockLen_));
    tilingData.batchGroupFullLoadBase.set_fusedCpgAlignBlock(static_cast<uint32_t>(fusedCpgAlignBlock_));
    tilingData.batchGroupFullLoadBase.set_fusedHwAlign(static_cast<uint32_t>(fusedHwAlign_));
    tilingData.batchGroupFullLoadBase.set_fusedReduceTmpElems(fusedReduceTmpElems_);
    tilingData.batchGroupFullLoadBase.set_fusedFoldTmpElems(fusedFoldTmpElems_);
    tilingData.batchGroupFullLoadBase.set_sInv(sInv_);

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

void GroupNormGradBatchGroupFullLoadTiling::PrintTilingData()
{
    OP_LOGD(opName, "batch_group_full_load N:                 %ld.", commonParams.N);
    OP_LOGD(opName, "batch_group_full_load C:                 %ld.", commonParams.C);
    OP_LOGD(opName, "batch_group_full_load G:                 %ld.", commonParams.G);
    OP_LOGD(opName, "batch_group_full_load HW:                %ld.", commonParams.HxW);
    OP_LOGD(opName, "batch_group_full_load CPerG:             %ld.", commonParams.CPerG);
    OP_LOGD(opName, "batch_group_full_load ubSize:            %ld.", static_cast<int64_t>(commonParams.ubSizePlatForm));
    OP_LOGD(opName, "batch_group_full_load dxIsRequire:       %d.", commonParams.dxIsRequire ? 1 : 0);
    OP_LOGD(opName, "batch_group_full_load dgammaIsRequire:   %d.", commonParams.dgammaIsRequire ? 1 : 0);
    OP_LOGD(opName, "batch_group_full_load dbetaIsRequire:    %d.", commonParams.dbetaIsRequire ? 1 : 0);
    OP_LOGD(opName, "batch_group_full_load fusedUsedCoreNum:  %u.", fusedUsedCoreNum_);
    OP_LOGD(opName, "batch_group_full_load fusedGFactor:      %u.", fusedGFactor_);
    OP_LOGD(opName, "batch_group_full_load fusedNGLoopPerCore:%u.", fusedNGLoopPerCore_);
    OP_LOGD(opName, "batch_group_full_load fusedCpgChunk:     %u.", fusedCpgChunk_);
    OP_LOGD(opName, "batch_group_full_load fusedGFactorAlignBlock: %ld.", fusedGFactorAlignBlock_);
    OP_LOGD(opName, "batch_group_full_load fusedGLoopCnt:          %ld.", fusedGLoopCnt_);
    OP_LOGD(opName, "batch_group_full_load fusedGTailBlockLen:     %ld.", fusedGTailBlockLen_);
    OP_LOGD(opName, "batch_group_full_load fusedCpgAlignBlock:     %ld.", fusedCpgAlignBlock_);
    OP_LOGD(opName, "batch_group_full_load fusedHwAlign:           %ld.", fusedHwAlign_);
    OP_LOGD(opName, "batch_group_full_load fusedReduceTmpElems:    %u.", fusedReduceTmpElems_);
    OP_LOGD(opName, "batch_group_full_load fusedFoldTmpElems:      %u.", fusedFoldTmpElems_);
    OP_LOGD(opName, "batch_group_full_load sInv:                  %f.", sInv_);
    OP_LOGD(opName, "batch_group_full_load stage4UsedCoreNum: %u.", stage4UsedCoreNum_);
}

// 注册 BatchGroupFullLoad 模板 tiling（优先级110：empty=100空tensor兜底之后、BatchGroupRecompute=120之前，
// 批全载甜点域由本类接管，域外回落BatchGroupRecompute(120)/mix(200)兜底）
REGISTER_TILING_TEMPLATE("GroupNormGrad", GroupNormGradBatchGroupFullLoadTiling, 110);
} // namespace optiling
