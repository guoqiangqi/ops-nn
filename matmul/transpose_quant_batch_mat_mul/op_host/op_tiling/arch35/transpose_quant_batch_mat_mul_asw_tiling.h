/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file transpose_quant_batch_mat_mul_tiling.h
 * \brief
 */

#pragma once
#include "matmul/mat_mul_v3/op_host/op_tiling/arch35/matmul_v3_base_tiling_advanced.h"
#include "../../../op_kernel/arch35/transpose_quant_batch_mat_mul_tiling_key_public.h"
#include "../../../op_kernel/arch35/transpose_quant_batch_mat_mul_tiling_key.h"

namespace optiling {
struct QuantBatchMatmulInfo;
struct QuantBatchMatmulV3CompileInfo;

namespace transpose_quant_batch_mat_mul_advanced {
class TransposeQuantBatchMatMulAswTiling : public MatMulV3BaseTiling {
public:
    TransposeQuantBatchMatMulAswTiling(gert::TilingContext* context, MatMulTilingCfg& cfg)
        : MatMulV3BaseTiling(context, cfg) {};
    ~TransposeQuantBatchMatMulAswTiling() override = default;

protected:
    struct MxL1EstimateParams {
        uint64_t kL1;
        uint64_t scaleKL1;
        uint64_t baseM;
        uint64_t baseN;
        bool isAFullLoad;
    };

    struct MxL1Plan {
        uint64_t kL1;
        uint64_t scaleKL1;
        uint32_t l1BufferNum;
    };

    struct MxTailWindowInfo {
        uint64_t mBlockCnt = 0UL;
        uint64_t nBlockCnt = 0UL;
        uint64_t totalBlockCnt = 0UL;
        uint64_t mTail = 0UL;
        uint64_t nTail = 0UL;
        uint64_t totalWinCnt = 0UL;
        uint64_t tailWinBlockCnt = 0UL;
        uint64_t windowLen = 0UL;
    };

    bool IsCapable() override;

    ge::graphStatus DoOpTiling() override;

    uint64_t GetTilingKey() const override;

    ge::graphStatus GetTilingData(TilingResult& tiling) const override;

    ge::graphStatus GetTilingDataProcess(BatchMatMulV3TilingData& tilingData) const override;

    std::vector<size_t> GetWorkspaceSize() const override;
    void CapBaseMForDequantUb();
    void CalL1Tiling();
    void ApplyQbmmLoadBalanceBaseBlock(const QuantBatchMatmulInfo& qbmmParams,
                                       const QuantBatchMatmulV3CompileInfo& qbmmCompileInfo);
    void ApplyQbmmMxTailWindow(const QuantBatchMatmulV3CompileInfo& qbmmCompileInfo);
    void ApplyQbmmMxL1Tiling(const QuantBatchMatmulInfo& qbmmParams,
                             const QuantBatchMatmulV3CompileInfo& qbmmCompileInfo);
    void BuildQbmmParams(QuantBatchMatmulInfo& qbmmParams) const;
    bool BuildQbmmCompileInfo(QuantBatchMatmulV3CompileInfo& qbmmCompileInfo) const;
    void ComputeMxTailWindowInfo(uint64_t aicNum);
    void OptimizeMxEdgeBasicBlock(uint64_t& mBaseTailSplitCnt, uint64_t& nBaseTailSplitCnt, uint64_t& mTailMain,
                                  uint64_t& nTailMain) const;
    void CalcMxTailTiles(uint64_t aicNum, uint64_t mBaseTailSplitCnt, uint64_t mTailMain);
    bool NormalizeSingleRoundTailSplit();
    uint64_t CalQbmmUsedCoreNum(uint64_t aicNum) const;
    void ApplyQbmmMxL1TilingA5(const QuantBatchMatmulInfo& qbmmParams, uint64_t baseK, uint64_t stepKa,
                               uint64_t stepKb);
    uint64_t DeriveScaleKL1(const QuantBatchMatmulInfo& qbmmParams, uint32_t& scaleFactorA, uint64_t stepKa,
                            uint32_t& scaleFactorB, uint64_t stepKb, uint64_t baseK) const;
    void AdjustScaleFactorForL0CPingpong(uint32_t& scaleFactor, uint32_t step, uint32_t baseK) const;
    MxL1EstimateParams BuildL1EstimateParams(const QuantBatchMatmulInfo& qbmmParams, uint64_t kL1,
                                             uint64_t baseScaleKL1, uint64_t baseM, uint64_t baseN) const;
    void SelectMxL1Plan(const QuantBatchMatmulInfo& qbmmParams, const MxL1EstimateParams& currentParams,
                        uint64_t baseK, uint64_t baseScaleKL1, MxL1Plan& plan) const;
    void MakeMxL1Plan(const QuantBatchMatmulInfo& qbmmParams, const MxL1EstimateParams& params,
                      uint32_t l1BufferNum, MxL1Plan& plan) const;
    uint64_t GetHalfKFallbackScaleKL1(const QuantBatchMatmulInfo& qbmmParams, uint64_t scaleKL1, uint64_t kL1) const;
    uint64_t GetFullCoverScaleKL1IfPossible(const QuantBatchMatmulInfo& qbmmParams, const MxL1EstimateParams& params,
                                            uint32_t l1BufferNum) const;
    bool CanReduceStepKToTwo(const QuantBatchMatmulInfo& qbmmParams, uint64_t stepKTwoKL1) const;
    bool CanFitL1BufferNum(const QuantBatchMatmulInfo& qbmmParams, const MxL1EstimateParams& params,
                           uint32_t l1BufferNum) const;
    uint64_t CalcUsedL1Size(const QuantBatchMatmulInfo& qbmmParams, const MxL1EstimateParams& params,
                            uint32_t l1BufferNum) const;
    uint64_t CalcMxFullKLoadSize(const QuantBatchMatmulInfo& qbmmParams, uint64_t outerSize, ge::DataType dataDtype,
                                 ge::DataType scaleDtype) const;
    bool IsMte2Bound(const QuantBatchMatmulInfo& qbmmParams, double gmBandwidthTbps, double l2BandwidthTbps) const;
    double EstimateMte2TimeUs(const QuantBatchMatmulInfo& qbmmParams, double gmBandwidthTbps,
                              double l2BandwidthTbps) const;
    double EstimateMacTimeUs(const QuantBatchMatmulInfo& qbmmParams) const;
    bool AreOperandInnerAxesAligned(const QuantBatchMatmulInfo& qbmmParams) const;
    bool AreKInnerAxesAligned(const QuantBatchMatmulInfo& qbmmParams) const;
    bool IsKInnerKL1AlignedTo256Bytes(const QuantBatchMatmulInfo& qbmmParams, uint64_t kL1) const;
    bool CheckQbmmBiasAndScale(uint64_t baseN, uint64_t dbL0c) const;
    void CalStepKs();
    uint64_t GetDepthA1B1(uint64_t leftSize, uint64_t perDepthSize, uint64_t depthInit);
    void CalScaleFactors(uint64_t baseASize, uint64_t baseBSize, uint64_t baseScaleASize, uint64_t baseScaleBSize);
    void GetTransposeBatchMatMulInfo();

private:
    TQBMMPermX1 permX1_ = TQBMMPermX1::PERM_X1_1_0_2;
    TQBMMPermX2 permX2_ = TQBMMPermX2::PERM_X2_0_1_2;
    TQBMMBatchSplit batchSplitMode_ = TQBMMBatchSplit::BATCH_SPLIT_FALSE;
    TQBMMApiLevel apiLevel_ = TQBMMApiLevel::TENSOR_LEVEL;
    TQBMMPrecisionMode precisionMode_ = TQBMMPrecisionMode::PRECISION_MODE_FP8;
    uint32_t batchSplitFactor_ = 1;
    uint32_t scaleFactorA_ = 1;
    uint32_t scaleFactorB_ = 1;
    uint32_t scaleKL1_ = 0;
    uint32_t mTailTile_ = 1;
    uint32_t nTailTile_ = 1;
    MxTailWindowInfo mxTailWinInfo_;
    uint64_t qbmmAicNum_ = 0UL;
    uint64_t qbmmL1Size_ = 0UL;
    bool isMXFP4_ = false;
    bool isHIFP4_ = false;
    bool isMxL1Tiled_ = false;
    bool isMxTailWindowed_ = false;
    bool useQbmmTailWinLogic_ = true;
};
} // namespace transpose_quant_batch_mat_mul_advanced
} // namespace optiling
