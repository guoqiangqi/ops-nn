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
 * \file adaptive_sliding_window_tiling.h
 * \brief
 */
#pragma once
#include "util/math_util.h"
#include "../quant_batch_matmul_v3_tiling_base.h"
#include "quant_batch_matmul_v3_tiling_util.h"
#include "../../../op_kernel/arch35/quant_batch_matmul_v3_tiling_data.h"
#include "../../../op_kernel/arch35/quant_batch_matmul_v3_apt_tiling_key.h"

namespace optiling {

struct AdaptiveSlidingWindow {
    uint64_t baseM = 0; // 主窗口基本块大小
    uint64_t baseN = 0; // 主窗口基本块大小
    uint64_t baseK = 0;
    uint64_t mBlockCnt = 0;       // m方向基本块数�?    uint64_t nBlockCnt = 0;       // n方向基本块数�?    uint64_t totalBlockCnt = 0;   // 基本块总数
    uint64_t mTail = 0;           // m方向尾块的有效行�?    uint64_t nTail = 0;           // n方向尾块的有效列�?    uint64_t singleWinM = 0;      // 主窗口的m边长
    uint64_t singleWinN = 0;      // 主窗口的n边长
    uint64_t totalWinCnt = 0;     // 窗口总数，及核执行最大轮�?    uint64_t mainRow = 0;         // 主窗口行数（以窗口为单位，一个窗口为一行）
    uint64_t tailWinBlockCnt = 0; // 尾窗口包含的基本块数�?    uint64_t mTailTile = 1;       // 尾部窗口基本块m方向重切粒度
    uint64_t nTailTile = 1;       // 尾部窗口基本块n方向重切粒度
    uint64_t mBaseTailSplitCnt = 1;
    uint64_t nBaseTailSplitCnt = 1;
    uint64_t mTailMain = 0;
    uint64_t nTailMain = 0;
    bool useTailWinLogic = true; // 是否使用尾窗口处理逻辑
};

class AdaptiveSlidingWindowTiling : public QuantBatchMatmulV3TilingBase {
public:
    explicit AdaptiveSlidingWindowTiling(gert::TilingContext* context);
    AdaptiveSlidingWindowTiling(gert::TilingContext* context, DequantBmm::QuantBatchMatmulV3TilingDataParams* out);
    ~AdaptiveSlidingWindowTiling() override = default;

    // 1、获取平台信息比如CoreNum、UB/L1/L0C资源大小
    ge::graphStatus GetPlatformInfo() override;
    // 3、计算数据切分TilingData
    ge::graphStatus DoOpTiling() override;
    // 4、计算高阶API的TilingData，mc2使用的直接接�?    ge::graphStatus DoLibApiTiling() override;
    // 5、计算TilingKey
    uint64_t GetTilingKey() const override;
    // 6、计算Workspace 大小
    ge::graphStatus GetWorkspaceSize() override;
    // 7、保存Tiling数据
    ge::graphStatus PostTiling() override;

private:
    void Reset();

protected:
    ge::graphStatus CalcUbTiling() override;
    virtual uint64_t GetBatchCoreCnt() const;
    virtual const void* GetTilingData() const;
    bool CheckDtype() const override;
    bool CheckShape(
        const std::vector<gert::Shape*>& mandtoryShape, const gert::StorageShape* biasShape,
        const gert::StorageShape* pertokenShape, const std::vector<int64_t>& dimValueOfMKN) const override;
    bool AnalyzeInputs() override;
    void CalcBlockWindowInfo();
    virtual void CalL1Tiling() = 0;
    bool CheckBiasAndScale(uint64_t baseN, uint64_t dbL0c) const;
    virtual bool AnalyseSlidingWinInfo();
    void SetBf16Compat();
    virtual void SetTilingData();
    uint32_t CalUsedCoreNum();
    virtual bool CalcBasicBlock() = 0;
    virtual void CalcTailBasicBlock();
    virtual void CalcTailBasicBlockAfullLoad();
    virtual void AnalyseFullLoadInfo() = 0;
    virtual void CalcTailRoundBasicBlockSplit() = 0;
    uint32_t CalUsedCoreNum(uint32_t mTile, uint32_t nTile);
    bool IsMxKOdd() const;
    bool IsMxBackwardTrans() const;
    uint64_t GetBiasMode() const;
    virtual uint64_t GetKernelType() const;

    bool IsInValidWeighNzTailSplit(uint64_t splitCnt, bool isPreSplit) const;

    void LoadBalanceDataReset();
    bool OptimizeEdgeBasicBlock();
    uint64_t CalculateCurrentPerf(
        uint64_t mergeLen, uint64_t nTail, uint64_t mCnt, uint64_t nCnt, uint64_t& newTailMain);
    bool GetOuterMAxisTailCnt(uint64_t& baseTailSplitCnt, uint64_t& tailMain);
    bool GetOuterNAxisTailCnt(uint64_t& baseTailSplitCnt, uint64_t& tailMain);
    virtual bool CheckCoreNum() const;

    DequantBmm::QuantBatchMatmulV3TilingDataParams tilingDataSelf_;
    DequantBmm::QuantBatchMatmulV3TilingDataParams& tilingData_;
    AdaptiveSlidingWindow adaptiveWin_;
    BasicRunInfoTiling basicTiling_;
    bool isAFullLoad_ = false;
    bool isBFullLoad_ = false;
    bool isABFullLoad_ = false;
    bool isBf16Mix_ = false;
    uint64_t singleCoreASizeWithFullLoad_ = 0;
    uint64_t singleCoreBSizeWithFullLoad_ = 0;
    bool isSupportS4S4_ = false;
};
} // namespace optiling
