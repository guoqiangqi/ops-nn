/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file conv3d_backprop_input_v2_inner_product_tiling.h
 * \brief
 */
#ifndef CONV3D_BACKPROP_INPUT_V2_INNER_PRODUCT_TILING_H
#define CONV3D_BACKPROP_INPUT_V2_INNER_PRODUCT_TILING_H

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <register/tilingdata_base.h>
#include <tiling/tiling_api.h>
#include "op_host/tiling_base.h"
#include "conv3d_backprop_input_v2_common.h"
#include "../common/conv_backprop_input_tuning_tiling.h"
#include "../common/conv_backprop_input_context_utils.h"
#include "../conv3d_backprop_input_v2_tiling_data_arch35.h"

namespace Ops {
namespace NN {
namespace Conv {
using namespace optiling;
using namespace Ops::NN::Optiling;

constexpr uint8_t TILING_GROUP_MODE_ORIGIN = 0;
constexpr uint8_t TILING_GROUP_MODE_ENLARGE = 1;
constexpr int64_t WORKSIZE = 16777216;
const int32_t PAD_DIM_LOW = 0;
const int32_t PAD_DIM_UP = 255;
constexpr uint32_t DB_ON = 2;
constexpr uint32_t DB_OFF = 1;
constexpr int32_t BLOCK_CUBE = 16;
constexpr uint32_t FP32_DATA_SIZE = 4;
constexpr int32_t FMAP_H_NUM = 2;
constexpr int32_t BUFFER_NUM_DB = 2;
// P1-3c：coreBegin[] 容量（需 C+1 项，C = 核数；本机 36 核，留足余量且 68*4B 为 8 的倍数）
constexpr uint32_t LPT_CORE_BEGIN_CAP = 68;

// DataCopyPad 硬件约束
// 详情见：https://asc.gitcode.com/api/SIMD-API/basic_api/cube_compute_ISASI/cube_compute_load/DataCopyPad_GMToL1.html
constexpr uint64_t MAX_DATA_COPY_BLOCK_COUNT = 4095;  // blockCount: 2^12 - 1
constexpr uint64_t MAX_DATA_COPY_BLOCK_LEN = 2097151; // blockLen(bytes): 2^21 - 1
constexpr uint64_t MAX_DATA_COPY_SRC_STRIDE = (1ULL << 40) - 1;

const size_t Y_INDEX = 0;
const size_t INPUT_SIZE_INDEX = 0;
const size_t FILTER_INDEX = 1;
const size_t OUTPUT_BP_INDEX = 2;
const size_t TRANSPOSE_X_INDEX = 1;
const size_t TRANSPOSE_FILTER_INDEX = 2;
const size_t BIAS_INDEX = 3;
const size_t SCALE0_INDEX = 4;
const size_t SCALE1_INDEX = 5; // MDC双输出场景下的第二个output对应的Scale1 input索引
const size_t ENABLE_HF32_INDEX = 5;
const size_t OUTPUT_PADDING_INDEX = 5;
const size_t OFFSET_X_INDEX = 6;
const size_t TRANSPOSE_ENABLE_HF32_INDEX = 7;
const size_t K_FUSION_MODE_CONV3D_TRANSPOSE_IDX = 7;
const size_t K_Y_QUANT_MODE_CONV3D_TRANSPOSE_IDX = 8;

const size_t FIXED_SHIFT_VAL_INDEX = 10;                   // MDC定点数量化fixedShiftVal Attr索引
const size_t DUAL_OUTPUT_EXTEND_CONV_TRANSPOSE_INDEX = 11; // MDC双输出场景标识符 Attr索引

struct DtypeFlags {
    bool hif8flag = false;
    bool fp8e4m3flag = false;
    bool bf16flag = false;
    bool f16flag = false;
    bool f32flag = false;
    bool int8flag = false;
    bool a16w8flag = false;
    bool f16int8flag = false;
};

constexpr int32_t NUM_THREE = 3;
constexpr uint32_t NUM_FIVE = 5;
constexpr uint32_t MAX_K_VALUE_SPLIT_K = 32768;
// 暂定切HkWk准入为8192
constexpr uint32_t MAX_K_VALUE_TILING_KERNEL = 8192;
constexpr uint32_t MAX_K_VALUE_FP32_DN = 2048;

class Conv3DDXV2InnerProductTiling : public TilingBaseClass {
public:
    explicit Conv3DDXV2InnerProductTiling(gert::TilingContext* context) : TilingBaseClass(context) { Reset(); }
    ~Conv3DDXV2InnerProductTiling() override = default;
    void Reset(gert::TilingContext* context) override
    {
        TilingBaseClass::Reset(context);
        Reset();
    }

protected:
    bool IsCapable() override;
    // 1、获取平台信息比如CoreNum、UB/L1/L0C资源大小
    ge::graphStatus GetPlatformInfo() override;
    // 2、获取INPUT/OUTPUT/ATTR信息
    ge::graphStatus GetShapeAttrsInfo() override;
    // 3、计算数据切分TilingData
    ge::graphStatus DoOpTiling() override;
    // 4、计算高阶API的TilingData
    ge::graphStatus DoLibApiTiling() override;
    // 5、计算TilingKey
    uint64_t GetTilingKey() const override;
    // 6、计算Workspace 大小
    ge::graphStatus GetWorkspaceSize() override;
    // 7、保存Tiling数据
    ge::graphStatus PostTiling() override;

    void Reset();
    ge::graphStatus GetShapeAttrsInfoBase();
    ge::graphStatus SetCoreMemSizeInfo();
    // 4.2：由 platformInfo 推导代价模型硬件吞吐（缺失时回落标定常数）
    void InitCostModelConsts();
    struct BlockCostConsts {
        double macPerCycle = 4096.0;
        double fixpBw = 128.0;
        double mte1Bw = 256.0;
        double mte2Bw = 100.0;
        double scalarOverhead = 567.4;
    };
    bool GetShapeFormatInfo();
    bool IsLoadB1FractalZ() const;
    bool AnalyzeDtype() const;
    ge::graphStatus GetPublicShapeAttrsInfo();
    void SetFuseTilingRunInfo();
    bool CheckDtypeFormatAttrs(size_t aMatrixesIndex, size_t bMatrixesIndex, bool hif8flag, bool fp8e4m3flag) const;
    void EqualL1MatchStepMNKCore(L1TilingParams& l1Params, const L0TilingParams& l0Params, uint64_t curHiWiSize,
                                 bool isNeedShrinkStepKa = false);
    bool IsHkWkAligned(const L1TilingParams& l1Params, const L0TilingParams& l0Params);
    bool PredictB2TransposePath() const;
    bool UpdateIsBiasFullLoad(L1TilingParams& l1Params, const L0TilingParams& l0Params);
    void CalcBL1Size(const L1TilingParams& l1Params, const L0TilingParams& l0Params, uint64_t& bL1Size);
    void SetSingleCoreInfoCore(CoreTilingParams& coreParams, L0TilingParams& l0Params, uint64_t hwI, uint32_t kernelDHW,
                               uint64_t kSCnt, uint32_t sDin = 1);

    virtual void InitBaseMNK(L0TilingParams& l0Params);
    virtual bool InitL1Params(L1TilingParams& l1Params, const L0TilingParams& l0Params);
    virtual void SetSingleCoreInfo(CoreTilingParams& coreParams, L0TilingParams& l0Params);
    virtual void CalStepK(L1TilingParams& l1Params, const L0TilingParams& l0Params);

    virtual bool IsL1ParamsValid(const L1TilingParams& l1Params, const L0TilingParams& l0Params);
    virtual void AdjustBaseMNK(L0TilingParams& l0Params, const TilingRunInfo tilingRunInfo);
    virtual void SetTilingData(const CoreTilingParams& coreParams, const L1TilingParams& l1Params,
                               const L0TilingParams& l0Params);
    int32_t CalFmapH(const int32_t& mL1Size, bool isL1SplitHk = false) const;
    void SetGroupConvMode(optiling::Conv3DBackpropInputArch35TilingData& dxt);

    void SetRunInfoTiling(optiling::Conv3DBackpropInputArch35TilingData& dxt);
    void SetRunBaseShapeInfoTiling(optiling::Conv3DBackpropInputArch35TilingData& dxt);
    void SetBackpropPadInfo(optiling::Conv3DBackpropInputArch35TilingData& dxt);

    // 确保L1参数在合法范围内，并进行必要的调整以避免越界或资源超限
    virtual void LegalProtection(L1TilingParams& l1Params, L0TilingParams& l0Params);
    virtual void EqualL1MatchStepMNK(L1TilingParams& l1Params, const L0TilingParams& l0Params);
    virtual void LadderMatchStepMNK(L1TilingParams& l1Params, const L0TilingParams& l0Params);
    virtual void SetTilingCondition(const CoreTilingParams& coreParams, const L1TilingParams& l1Params,
                                    const L0TilingParams& l0Params);
    virtual bool ShrinkBaseMN(L1TilingParams& l1Params, L0TilingParams& l0Params);
    virtual void UpdateL0CBufferMode(L0TilingParams& l0Params);
    void SetCommonTilingData(const CoreTilingParams& coreParams, const L1TilingParams& l1Params,
                             const L0TilingParams& l0Params);
    // L0C ping-pong 基本块候选，candId: 0 为基线，1 为 (baseM/2, baseN)，2 为 (baseM, baseN/2)
    struct BaseBlockCand {
        uint32_t baseM = 0;
        uint32_t baseN = 0;
        uint8_t candId = 0;
        double cost = 0.0;
    };
    // 基本块代价分解（P0-1 采纳门限使用）：total 与 EstBlockCost 完全一致，exposure 为 FIXP 暴露
    // 部分，mte2Bytes 为一个核在 N 方向并行任务上搬运的 A1+B 字节总量。
    struct BlockCostParts {
        double total = 0.0;
        double exposure = 0.0;
        double mte2Bytes = 0.0;
    };
    double EstBlockCost(uint32_t baseM, uint32_t baseN, uint32_t baseK) const;
    BlockCostParts EstBlockCostParts(uint32_t baseM, uint32_t baseN, uint32_t baseK) const;
    bool TrySelectBaseBlockForPingPong(const L0TilingParams& refL0Params, L0TilingParams& l0Params);
    bool RecomputeCl0AfterCoreInfo(L0TilingParams& l0Params);
    ge::graphStatus RunL0CorePipeline(L0TilingParams& l0Params, L1TilingParams& l1Params,
                                      CoreTilingParams& coreParams, bool reportError);
    void AlignCout1(uint32_t& cout1A, uint32_t& cout1B, bool adaptFP32);
    void LadderMatchStepKWithFullLoad(L1TilingParams& l1Params, const L0TilingParams& l0Params);
    void CloseL0PingPong(L0TilingParams& l0Params);
    bool CheckL0Size(uint32_t baseM, uint32_t baseN, uint32_t baseK, uint32_t l0Pbuffer = DB_ON);
    uint64_t GetCVRation();
    bool CheckVectorCoreNum();
    size_t GetSysWorkspaceSize();

    bool GetTilingFromRepo();
    struct LocalWAttemptState {
        TilingRunInfo tilingRunInfo;
        int32_t initOutputFlag;
        uint8_t loadB1Condition;
        uint8_t loadB2Condition;
        uint8_t kernelSplitMode;
        uint8_t groupConvMode;
        bool a1DbFlag;
        bool b1DbFlag;
        int32_t isBiasFullLoad;
        uint32_t singleIterateDk;
        bool enableLocalWSplit;
        uint64_t localWSplitTileW;
    };
    LocalWAttemptState SnapshotLocalWAttempt() const;
    void RestoreLocalWAttempt(const LocalWAttemptState& state);
    bool IsOneDimSplitInputAdmitted() const;
    bool IsJointLocalWSplitCapable() const;
    bool IsLocalWWAxisBoundsValid() const;
    bool IsLocalWDepthwiseAdmitted() const;
    bool IsLocalWGroupOneAdmitted() const;
    bool ChooseLocalWTile(const L0TilingParams& l0Params);
    bool RunLocalWRecompute(L0TilingParams& l0Params, L1TilingParams& l1Params, CoreTilingParams& coreParams);
    bool TryJointLocalWSplit(uint64_t baselineCriticalWork);
    uint64_t GetLocalWSplitL1Width(uint64_t baseM) const;
    uint64_t GetStrategyCriticalWork(uint64_t baseM, uint64_t singleCoreCin, uint64_t singleCoreM) const;
    bool IsBalancedMSplitCapable();
    bool IsRowAlignedMSplitCapable();
    bool IsBalancedMBusinessAdmitted() const;
    void InitLocalWBaseMNK(L0TilingParams& l0Params);
    bool ApplyBalancedMSplit(CoreTilingParams& coreParams, const L1TilingParams& l1Params,
                             const L0TilingParams& l0Params);
    // P1-3 关闭时的默认路径（master 既有行对齐 M 切分）
    bool ApplyBalancedMSplitLegacy(CoreTilingParams& coreParams, const L0TilingParams& l0Params);

    // P1-2 / P1-3 共享的代价模型（时间量纲，单位 cycle）：单任务(基本块)成本 + 长尾放大项。
    // 与 P0-1 的 EstBlockCost 共用同一份常数表（P01_*）。
    double EstCandidateCost(uint64_t tileM, uint32_t baseN, uint32_t sDin, uint32_t baseK,
                            uint32_t bl1Pbuffer) const;
    // P1-3c：LPT + 二分生成 coreBegin[] 连续分段；成功返回 true 并写 coreBegin_。
    bool BuildLptCoreBegin(uint64_t totalCnt, uint64_t usedCoreNum, uint64_t mCnt, uint64_t nCnt, uint64_t dinCnt,
                           uint64_t singleCoreM, uint64_t singleCoreCin, uint64_t singleCoreDin, uint32_t baseK);
    // P1-2 硬前置：B 切片（baseN × kValue）是否能完整驻留单个 L1 buffer。
    bool CanB1ResideInL1(const L0TilingParams& l0Params) const;
    // P1-2：主动把 B1 降为单缓冲（失败回退），并据此选择 singleCoreDin。
    bool TryForceBl1SingleBuffer(L1TilingParams& l1Params, const L0TilingParams& l0Params);
    uint32_t SelectSingleCoreDin(const L1TilingParams& l1Params, const L0TilingParams& l0Params,
                                 const CoreTilingParams& coreParams) const;
    void ApplySingleCoreDin(CoreTilingParams& coreParams, const L1TilingParams& l1Params,
                            L0TilingParams& l0Params);
    void ResetSingleCoreDin();
    uint64_t GetL2Size() const;
    // O-9：L2 PERSISTENT 运行期开关（默认关）。l2PersistentOverride_ < 0 时跟随环境变量，
    // >=0 时直接生效（0=强制关，>0=强制开），供 UT/调测做单元级注入。
    bool IsL2PersistentSwitchOn() const;
    uint8_t ResolveL2PersistentEnable() const;
    std::shared_ptr<tuningtiling::TuningTilingDef> GetKnowledgeTiling();
    bool GetTilingInputArgs(std::shared_ptr<void>& inputArgs, std::size_t& inputArgsSize);
    void TranslateRunInfoData();
    void TranslateTilingData(std::shared_ptr<tuningtiling::Conv3DBackpropInputTunerTiling> tunerTiling);
    void TranslateTilingRunInfo(std::shared_ptr<tuningtiling::Conv3DBackpropInputTunerTiling> tunerTiling);
    bool isGetTilingFromRepo = false;

    void PrintRunInfoData();
    void PrintTilingRunInfo();
    void PrintTilingData();
    void PrintTilingSummary();
    bool PrintInputsAttrs(optiling::Conv3DBackpropInputArch35TilingData& tiling);
    void PrintOpAttrs(const std::string& opName, optiling::Conv3DBackpropInputArch35TilingData& tiling);
    uint32_t GetVectorScaleCount() const
    {
        const uint32_t scale0Count = runInfo_.quantMode0 == static_cast<uint8_t>(QuantMode::VECTOR_QUANT) ? 1U : 0U;
        const uint32_t scale1Count = runInfo_.quantMode1 == static_cast<uint8_t>(QuantMode::VECTOR_QUANT) ? 1U : 0U;
        return scale0Count + scale1Count;
    }
    bool IsSocVersion950() const;
    bool IsSocVersion960() const;

    bool a1DbFlag_ = false;
    bool b1DbFlag_ = false;
    bool c0DbFlag_ = false;
    bool hasBiasFlag_ = false;
    bool hasDualOutput_ = false;
    uint8_t loadB2Condition_ = 0;
    uint8_t loadB1Condition_ = 0;
    uint8_t kernelSplitMode_ = 0;
    uint8_t groupConvMode_ = TILING_GROUP_MODE_ORIGIN;
    bool enableLocalWSplit_ = false;
    uint64_t localWSplitTileW_ = 0;
    uint8_t p01CandId_ = 0;
    // P1-2：B1 单缓冲强制是否生效、以及选定后的 singleCoreDin
    bool p12Bl1Forced_ = false;
    // 本次 TryForceBl1SingleBuffer 是否真的把 DB_ON 改成了 DB_OFF（用于 sDin=1 时恢复基线）
    bool p12Bl1Toggled_ = false;
    uint32_t p12SingleCoreDin_ = 1;
    // P1-2c：LOOP_NMD 任务序开关（0=auto，1=强制 NMD，2=legacy 四分支），写入 reserved[1]
    uint8_t loopDirectOverride_ = 0;
    // P1-3c：balanceMode（reserved[2]）与 LPT 连续分段表
    bool balanceMode_ = false;
    double lptMaxAvgRatio_ = 1.0;
    uint32_t coreBegin_[LPT_CORE_BEGIN_CAP] = {0};
    // O-9：L2 PERSISTENT 运行期开关注入位（-1 = 未指定，跟随环境变量；0 = 强制关；1 = 强制开）
    int8_t l2PersistentOverride_ = -1;
    // 环境变量查询缓存（每个 tiling 实例一次；mutable 以适配 const 查询）
    mutable int8_t l2EnvOn_ = -1;
    // 4.2：代价模型常数（platformInfo 推导 + back-fit 回落）
    BlockCostConsts p01Consts_;
    int32_t coreNum_ = 1;
    int32_t isBiasFullLoad_ = 0;
    uint32_t singleIterateDk_ = 1;
    uint64_t usrSpaceSize = 0;

    int32_t blockSize_ = 16;
    uint32_t dtypeByteL0a_ = 2;
    uint32_t dtypeByteL0b_ = 2;
    uint32_t dtypeByteL0c_ = 4;
    const char* opName_ = "";
    optiling::OpTypeV2 opType_ = optiling::OpTypeV2::kConv3DBackpropInputV2;
    optiling::Conv3DBackpropInputArch35TilingData tilingData_ = {};
    Conv3dBpInputV2RunInfo runInfo_ = {};
    PlatformInfo platformInfo_;
    TilingRunInfo tilingRunInfo_;

private:
    // ---------- SearchOptimalBaseMN 子函数 ----------
    struct CandidateScheme {
        uint32_t schemeM;
        uint32_t schemeN;
        uint64_t schemeTotalIter;
    };

    // 搜索上下文：缓存 SearchOptimalBaseMN 中用到的局部参数，避免在每个子函数中重复计算
    struct SearchMNContext {
        uint64_t hwI;
        uint64_t nVal;
        uint64_t batchDepth;
        uint64_t groupCnt;
        uint64_t dedxW;
        uint64_t splitWi;
        bool preferLargeM;
        // B2 走转置逆序路径(B 装载按 fractal 计价), 搜索入口按 case 常量预判
        bool b2TransposePath = false;
        // KERNEL_SPLIT_HW 时 hwI 为切分虚拟视图, iterScale 将任务数换算为真实 M 轴任务数
        uint64_t iterScale = 1;
    };

    bool CheckC04Enable();
    bool CheckBasicSplitKCondition();

    void SetSplitKRunInfo(uint32_t hkWk, uint32_t coutThreshold, uint32_t coutSegmentCount);

    bool CheckVecTrans16bitPlus(const CoreTilingParams& coreParams, const L0TilingParams& l0Params);
    bool CheckVecTransEnable(const CoreTilingParams& coreParams, const L1TilingParams& l1Params,
                             const L0TilingParams& l0Params);
    bool ShrinkBaseK(L1TilingParams& l1Params, L0TilingParams& l0Params, const uint32_t maxBaseK);
    void ShrinkBasicBlock(L1TilingParams& l1Params, L0TilingParams& l0Params);
    ge::graphStatus GetLargeHkWkTilingMode();
    ge::graphStatus CalcKSegment();
    uint32_t CalculateMaxBaseM(uint32_t baseN);
    void AdjustBaseMWhenSmallN(uint32_t& baseM, uint32_t baseN, const L0TilingParams& l0Params,
                               const TilingRunInfo& tilingRunInfo);
    void AdjustBaseNWhenSmallM(uint32_t& baseN, uint32_t baseM, const L0TilingParams& l0Params,
                               const TilingRunInfo& tilingRunInfo);
    void AdjustBaseMNCommon(L0TilingParams& l0Params, const TilingRunInfo& tilingRunInfo, uint32_t& baseM,
                            uint32_t& baseN, uint32_t& baseK);
    void AdjustBaseKForSplitK(L0TilingParams& l0Params, const TilingRunInfo tilingRunInfo);
    uint32_t CalculateOptimalBaseK(uint32_t baseM, uint32_t baseN, const L0TilingParams& l0Params,
                                   const TilingRunInfo& tilingRunInfo);
    void SearchOptimalBaseMN(uint32_t& baseM, uint32_t& baseN, const L0TilingParams& l0Params);

    // 计算给定 (baseM, baseN) 下的总迭代次数，KernelSplit HW 模式下 singleCoreM 按 splitWi 对齐
    uint64_t CalcSearchTotalIter(const SearchMNContext& ctx, uint32_t tryM, uint32_t tryN) const;
    // 检查候选 (tryM, tryN) 是否满足 L0A/L0B/L0C 空间约束及 blockLimit 上限
    bool CheckSearchL0Constraint(const SearchMNContext& ctx, uint32_t tryM, uint32_t tryN, uint64_t blockLimit,
                                 const L0TilingParams& l0Params) const;
    // 判断候选方案 cand 是否优于当前最优方案 best
    // l0Params 用于按 L0A/L0B 容量推算最大 baseK，进而计算含 K 轴的 workload
    bool IsBetterSearchScheme(const CandidateScheme& cand, const CandidateScheme& best, const SearchMNContext& ctx,
                              const L0TilingParams& l0Params) const;
    // 计算 baseK：L0A/L0B 能装载的最大值（kValue 上限保护）
    uint32_t CalcMaxBaseK(uint32_t baseM, uint32_t baseN, const L0TilingParams& l0Params) const;
    // 在 blockLimit 约束下搜索最优 (baseM, baseN) 组合
    CandidateScheme DoSearchWithBlockLimit(const SearchMNContext& ctx, uint32_t baseM, uint32_t baseN,
                                           uint64_t blockLimit, const L0TilingParams& l0Params,
                                           uint64_t maxTasksPerCore = 0) const;
    uint32_t GetLoadB1Condition();
    uint32_t GetLoadB2Condition(const L1TilingParams& l1Params, const L0TilingParams& l0Params);
    uint32_t GetLoadB2ConditionByFormatAndKernel(const L0TilingParams& l0Params);
    bool ValidateLoadB1Copy(const L1TilingParams& l1Params, const L0TilingParams& l0Params,
                            uint64_t& bMatrixByteSize) const;
    bool AnalyzeFuseDtype(const DtypeFlags flags, const ge::DataType outputBackpropDtype,
                          const ge::DataType filterDtype, const ge::DataType yDtype) const;
    DtypeFlags ComputeDtypeFlags(const ge::DataType outputBackpropDtype, const ge::DataType filterDtype,
                                 const ge::DataType yDtype) const;
    bool NeedVectorCore();
};

} // namespace Conv
} // namespace NN
} // namespace Ops

#endif // CONV3D_BACKPROP_INPUT_V2_INNER_PRODUCT_TILING_H
