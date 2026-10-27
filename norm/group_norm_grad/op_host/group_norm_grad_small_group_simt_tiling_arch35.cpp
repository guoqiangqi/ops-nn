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
 * \file group_norm_grad_small_group_simt_tiling_arch35.cpp
 * \brief smallGroupSimt模板（小CPG×小HW域SIMT逐组）tiling（优先级110，tilingKey 631~635）：
 * 承接CPerG<=2VL且HxW<=2VL且CPerG*HxW<=128且NG<=2M的极小组场景（empty=100空tensor兜底之后、
 * bigNG=120之前；不满足门限回落bigNG/mix，不影响既有路由）。kernel主段为SIMT VF线程逐组
 * （一线程一组：组内串行小循环算db/xdy部分和、C2/K3组标量与dx，GM直接标量访问，无queue往返/
 * 事件同步/原子，天然确定），stage C复用ra_reduce_common公共件做dgamma/dbeta的N轴reduce。
 * tiling职责极简：VF按组数均分各核（主核vfGroupsPerCore连续段/尾核vfLastCoreGroups，模式二
 * 核内分块），stage C的ra_reduce按公共件入参预算切分；SIMD侧UB预算保守预留128KB SIMT
 * DataCache（混编场景DC与TPipe共享256KB UB，按最大DC口径预留任何实际尺寸下均无重叠）。
 * workspace布局（float元素）：wsDb[NC] | wsDg[NC]（stage C的[N][C]输入约定）。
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
// 门限：CPG/HW均不超过2倍VL（A5的VL=64fp32元素，即128）
constexpr int64_t SMALL_GROUP_SIMT_AXIS_VL_FACTOR = 2;
// 组内元素数L=CPerG*HxW上限（线程串行工作量保护）。实测分界：L<=48时逐组SIMT全面占优
// （bc33批HW=1全胜，L=48的bc22/bc24为before的0.51~0.66倍）；L>=62后线程内串行跨度变长，
// stride-L跨lane访存延迟主导（bc17/19/26/27/29劣化1.4~3.4倍）——该段回落bigNG向量路径
constexpr int64_t SMALL_GROUP_SIMT_L_MAX = 48;
// NG上限（组数保护：SIMT为32-lane标量吞吐，超大数据（NG千万级）在大L同门限下应走bigNG；
// 该门限内总工作量 NG*L*~8 ops 有界）
constexpr int64_t SMALL_GROUP_SIMT_NG_MAX = 2 * 1024 * 1024;
// SIMD/SIMT混编：SIMT DataCache（32~128KB，UB高地址）保守按最大128KB预留，SIMD侧
// （stage C的ra_reduce TBufPool）预算=平台UB-128KB，任何实际DC尺寸下均无地址重叠
constexpr int64_t SIMT_DATA_CACHE_RESERVE = 128 * 1024;
// workspace段数：wsDb/wsDg两段[NC]
constexpr int64_t WS_NC_BUF_COUNT = 2;
constexpr int64_t CONST_ONE = 1;
} // namespace

// smallGroupSimt模板 tiling（优先级110，tilingKey 631~635）：小CPG×小HW域SIMT逐组。
// 独立模板实现（不与mix/full_load/bigNG系列共用tilingdata），stage C复用ra_reduce_common。
// 覆盖范围：CPerG<=2VL && HxW<=2VL && CPerG*HxW<=128 && NG<=2M（非空输入；门限外回落bigNG）。
// 计算划分2段：VF(SIMT线程逐组：部分和/组标量/dx/dgamma·dbeta部分量一次完成) + stage C
// （NC reduce成C，复用ra_reduce_common）
class GroupNormGradSmallGroupSimtTiling : public GroupNormGradTilingBase {
public:
    explicit GroupNormGradSmallGroupSimtTiling(gert::TilingContext* context) : GroupNormGradTilingBase(context) {}

protected:
    // 1、获取INPUT/OUTPUT/ATTR信息（含HxW/require开关解析与dtype合法性校验）
    ge::graphStatus GetShapeAttrsInfo() override;
    // 3、模板能力自判（小CPG×小HW门限；平台sanity）
    bool IsCapable() override;
    // 4、计算数据切分TilingData（VF分段 + stage C的ra_reduce切分）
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

private:
    const char* opName = "GroupNormGrad";
    GroupNormGradSmallGroupSimtTilingData tilingData;
    // shape派生量
    int64_t NxG_ = 0;
    int64_t NxC_ = 0;
    // VF分段（SIMT线程逐组；主核vfGroupsPerCore组连续段/尾核vfLastCoreGroups）
    uint32_t vfUsedCoreNum_ = 0;
    uint32_t vfGroupsPerCore_ = 0;
    uint32_t vfLastCoreGroups_ = 0;
    // stage C（ra_reduce_common）
    ra_reduce_common raReduce_;
    uint32_t stageCUsedCoreNum_ = 0;
    // SIMD侧可用UB（已扣SIMT DataCache预留）
    int64_t ubSizeSimd_ = 0;
    // workspace（float元素数）
    int64_t workSpaceSize_ = 0;
    uint32_t modeKey_ = 630;
};

ge::graphStatus GroupNormGradSmallGroupSimtTiling::GetShapeAttrsInfo()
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
        OP_LOGE(context_->GetNodeName(), "small_group_simt dtype not supported."), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

bool GroupNormGradSmallGroupSimtTiling::IsCapable()
{
    // 平台信息 sanity（compile info异常时不可用）
    if (commonParams.ubSizePlatForm == 0 || commonParams.coreNum == 0 || commonParams.blockSize == 0 ||
        commonParams.vectorLen == 0) {
        return false;
    }

    // 架构门限：SIMT VF依赖DAV_3510（经SPLIT_CORE_VEC激活async_invoke）或DAV_5102；
    // 其余regbase架构（DAV_9201/9202等）回落bigNG/mix既有模板，避免VF空转
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context_->GetPlatformInfo());
    auto npuArch = ascendcPlatform.GetCurNpuArch();
    if (npuArch != NpuArch::DAV_3510 && npuArch != NpuArch::DAV_5102) {
        return false;
    }

    // 小CPG×小HW门限：两轴均不超过2VL（用户域定义："hw和cpg均小于2倍vl，甚至同时接近1或等于1"）；
    // L=CPerG*HxW<=128约束组内串行工作量（线程一线程一组的SIMT吞吐保护）；
    // NG<=2M约束组数（超大数据走bigNG向量路径，防SIMT标量吞吐劣化）。
    // 门限外回落bigNG(120)/mix(200)，不影响既有路由
    const int64_t axisMax = SMALL_GROUP_SIMT_AXIS_VL_FACTOR * static_cast<int64_t>(commonParams.vectorLen);
    if (commonParams.CPerG > axisMax || commonParams.HxW > axisMax) {
        return false;
    }
    if (commonParams.CPerG * commonParams.HxW > SMALL_GROUP_SIMT_L_MAX) {
        return false;
    }
    if (NxG_ > SMALL_GROUP_SIMT_NG_MAX) {
        return false;
    }
    return true;
}

ge::graphStatus GroupNormGradSmallGroupSimtTiling::DoOpTiling()
{
    // ---------- SIMD侧UB预算（扣SIMT DataCache保守预留） ----------
    ubSizeSimd_ = static_cast<int64_t>(commonParams.ubSizePlatForm) - SIMT_DATA_CACHE_RESERVE;
    OP_TILING_CHECK(ubSizeSimd_ <= 0, OP_LOGI(context_->GetNodeName(), "small_group_simt ubSizeSimd not feasible"),
                    return ge::GRAPH_PARAM_INVALID);

    // ---------- VF分段（模式二核内分块：每核认领连续group段） ----------
    // 核数=min(可用核数, 组数)；perCore=ceil(NG/usedCore)后**反向重算**usedCore=ceil(NG/perCore)
    // （两步缺一不可：直接用min(coreNum,NG)作核数时perCore向上取整会放大总容量，中段NG
    // （如NG∈[57,110]）下尾核段长为负）；主核vfGroupsPerCore组、尾核vfLastCoreGroups组
    // （kernel侧按blockIdx判尾核取段长，段内线程blockDim步进）
    int64_t coreNum = static_cast<int64_t>(commonParams.coreNum);
    int64_t ng = NxG_;
    int64_t usedCore = (ng < coreNum) ? ng : coreNum;
    int64_t groupsPerCore = (ng + usedCore - CONST_ONE) / usedCore;
    usedCore = (ng + groupsPerCore - CONST_ONE) / groupsPerCore;
    int64_t lastCoreGroups = ng - groupsPerCore * (usedCore - CONST_ONE);
    OP_TILING_CHECK(groupsPerCore <= 0 || lastCoreGroups <= 0,
                    OP_LOGI(context_->GetNodeName(), "small_group_simt vf segment not feasible"),
                    return ge::GRAPH_PARAM_INVALID);
    vfUsedCoreNum_ = static_cast<uint32_t>(usedCore);
    vfGroupsPerCore_ = static_cast<uint32_t>(groupsPerCore);
    vfLastCoreGroups_ = static_cast<uint32_t>(lastCoreGroups);

    // ---------- stage C（NC reduce成C，复用ra_reduce_common公共件） ----------
    // 输出C总长（workspace行宽）、reduce的N数量（workspace行数）、输出dtype字节数；
    // UB预算取SIMD侧预算（同源ubSizeSimd_，kernel侧pool容量一致，防DC重叠）
    RaReduceCommonParam raParam;
    raParam.c = commonParams.C;
    raParam.reduceNCnt = commonParams.N;
    raParam.elemSize = GetTypeSize(context_, commonParams.uTypeStr);
    raParam.ubAllowedSize = static_cast<uint32_t>((ubSizeSimd_ / 2 / 2 / commonParams.blockSize) *
                                                  commonParams.blockSize);
    raParam.coreNum = commonParams.coreNum;
    raParam.blockSize = commonParams.blockSize;
    OP_TILING_CHECK(NCreduceTiling(raParam, raReduce_) != ge::GRAPH_SUCCESS,
                    OP_LOGI(context_->GetNodeName(), "small_group_simt stageC not capable"),
                    return ge::GRAPH_PARAM_INVALID);
    stageCUsedCoreNum_ = raReduce_.get_coreNum();
    return ge::GRAPH_SUCCESS;
}

uint64_t GroupNormGradSmallGroupSimtTiling::GetTilingKey() const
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
    OP_LOGD(opName, "small_group_simt tilingKey = %lld.", tilingKey);
    return tilingKey;
}

ge::graphStatus GroupNormGradSmallGroupSimtTiling::GetWorkspaceSize()
{
    // workspace布局（float元素）：wsDb[NC] | wsDg[NC]（VF写入，stage C按[N][C]行读）
    workSpaceSize_ = WS_NC_BUF_COUNT * NxC_;
    auto workspaces = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, workspaces);
    size_t usrWorkspaceSize = static_cast<size_t>(workSpaceSize_) * FLOAT_DTYPE_BYTES;
    workspaces[0] = commonParams.sysWorkspaceSize + usrWorkspaceSize;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GroupNormGradSmallGroupSimtTiling::PostTiling()
{
    SetTilingData();
    PrintTilingData();
    // blockDim覆盖VF与stage C两者的用核数
    uint32_t blockDim = std::max(vfUsedCoreNum_, stageCUsedCoreNum_);
    context_->SetBlockDim(blockDim);
    // SIMD/SIMT混编：SIMT DataCache占用UB高地址128KB，SIMD侧（TPipe/pool）可用上限经
    // SetLocalMemorySize声明（foreach系列SIMT算子同款约定）
    context_->SetLocalMemorySize(static_cast<uint32_t>(ubSizeSimd_));
    // kernel含SyncAll（VF→stage C的工作区交换），必须schedule mode 1
    context_->SetScheduleMode(1);
    tilingData.SaveToBuffer(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity());
    context_->GetRawTilingData()->SetDataSize(tilingData.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

void GroupNormGradSmallGroupSimtTiling::SetTilingData()
{
    tilingData.simtBase.set_N(commonParams.N);
    tilingData.simtBase.set_C(commonParams.C);
    tilingData.simtBase.set_G(commonParams.G);
    tilingData.simtBase.set_HW(commonParams.HxW);
    tilingData.simtBase.set_CPerG(static_cast<int32_t>(commonParams.CPerG));
    tilingData.simtBase.set_ubSizeSimd(static_cast<int32_t>(ubSizeSimd_));
    tilingData.simtBase.set_dxIsRequire(commonParams.dxIsRequire ? 1 : 0);
    tilingData.simtBase.set_dgammaIsRequire(commonParams.dgammaIsRequire ? 1 : 0);
    tilingData.simtBase.set_dbetaIsRequire(commonParams.dbetaIsRequire ? 1 : 0);
    tilingData.simtBase.set_vfUsedCoreNum(vfUsedCoreNum_);
    tilingData.simtBase.set_vfGroupsPerCore(vfGroupsPerCore_);
    tilingData.simtBase.set_vfLastCoreGroups(vfLastCoreGroups_);

    // stage C公共件切分量逐字段拷贝（tilingData.raReduceCommon初值为全0，不拷贝则kernel侧
    // stage C读到N=0/C=0直接空转，dgamma/dbeta不落盘）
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

void GroupNormGradSmallGroupSimtTiling::PrintTilingData()
{
    OP_LOGD(opName, "small_group_simt N:                %ld.", commonParams.N);
    OP_LOGD(opName, "small_group_simt C:                %ld.", commonParams.C);
    OP_LOGD(opName, "small_group_simt G:                %ld.", commonParams.G);
    OP_LOGD(opName, "small_group_simt HW:               %ld.", commonParams.HxW);
    OP_LOGD(opName, "small_group_simt CPerG:            %ld.", commonParams.CPerG);
    OP_LOGD(opName, "small_group_simt ubSizeSimd:       %ld.", ubSizeSimd_);
    OP_LOGD(opName, "small_group_simt dxIsRequire:      %d.", commonParams.dxIsRequire ? 1 : 0);
    OP_LOGD(opName, "small_group_simt dgammaIsRequire:  %d.", commonParams.dgammaIsRequire ? 1 : 0);
    OP_LOGD(opName, "small_group_simt dbetaIsRequire:   %d.", commonParams.dbetaIsRequire ? 1 : 0);
    OP_LOGD(opName, "small_group_simt vfUsedCoreNum:    %u.", vfUsedCoreNum_);
    OP_LOGD(opName, "small_group_simt vfGroupsPerCore:  %u.", vfGroupsPerCore_);
    OP_LOGD(opName, "small_group_simt vfLastCoreGroups: %u.", vfLastCoreGroups_);
    OP_LOGD(opName, "small_group_simt stageCUsedCoreNum:%u.", stageCUsedCoreNum_);
}

// 注册 smallGroupSimt 模板 tiling（优先级110：empty=100空tensor兜底之后、bigNG=120之前，
// 小CPG×小HW极小组场景由本类接管，门限外回落bigNG/mix）
REGISTER_TILING_TEMPLATE("GroupNormGrad", GroupNormGradSmallGroupSimtTiling, 110);
} // namespace optiling
