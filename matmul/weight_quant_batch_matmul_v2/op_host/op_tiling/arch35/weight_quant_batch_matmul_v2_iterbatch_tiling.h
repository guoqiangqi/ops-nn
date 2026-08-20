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
 * \file weight_quant_batch_matmul_v2_iterbatch_tiling.h
 * \brief
 */

#pragma once
#include "../weight_quant_batch_matmul_v2_tiling.h"
#include "matmul/weight_quant_batch_matmul_v2/op_kernel/arch35/weight_quant_batch_matmul_v2_arch35_tiling_data.h"
namespace optiling {
namespace weight_quant_batch_matmul_v2 {

// 以下两个结构体及本类中带注释的方法由原 WeightQuantBatchMatmulV2TilingASW 基类整体搬移，逻辑保持 bit 级不变
struct AdaptiveSlidingWindow {
    uint64_t baseM = 0; // 主窗口基本块大小
    uint64_t baseN = 0; // 主窗口基本块大小
    uint64_t baseK = 0;
    uint64_t mBlockCnt = 0;       // m方向基本块数量
    uint64_t nBlockCnt = 0;       // n方向基本块数量
    uint64_t totalBlockCnt = 0;   // 基本块总数
    uint64_t mTail = 0;           // m方向尾块的有效行数
    uint64_t nTail = 0;           // n方向尾块的有效列数
    uint64_t totalWinCnt = 0;     // 窗口总数，及核执行最大轮数
    uint64_t tailWinBlockCnt = 0; // 尾窗口包含的基本快数量
    uint64_t mTailTile = 1;       // 尾部窗口基本块m方向重切粒度
    uint64_t nTailTile = 1;       // 尾部窗口基本块n方向重切粒度
    bool useTailWinLogic = true;  // 是否使用尾窗口处理逻辑
};

struct BasicTiling {
    uint32_t usedCoreNum = 1;
    uint32_t singleCoreM = 1;
    uint32_t singleCoreN = 1;
    uint32_t singleCoreK = 1;
    uint32_t baseM = 1;
    uint32_t baseN = 1;
    uint32_t baseK = 1;
    uint32_t stepKa = 1;
    uint32_t stepKb = 1;
    uint32_t depthA1 = 1;
    uint32_t depthB1 = 1;
    uint32_t stepM = 1;
    uint32_t stepN = 1;
    uint32_t iterateOrder = 0;
    uint32_t dbL0c = 1;
    uint32_t iterBatch = 0;
};

class WeightQuantBatchMatmulV2IterbatchTiling : public WeightQuantBatchMatmulV2Tiling {
public:
    explicit WeightQuantBatchMatmulV2IterbatchTiling(gert::TilingContext* context)
        : WeightQuantBatchMatmulV2Tiling(context)
    {
        if (context->GetCompileInfo() == nullptr) {
            InitCompileInfo();
        }
    }
    ~WeightQuantBatchMatmulV2IterbatchTiling() override = default;

protected:
    ge::graphStatus DoOpTiling() override;
    bool IsCapable() override;
    uint64_t GetTilingKey() const override;
    ge::graphStatus DoLibApiTiling() override;
    ge::graphStatus GetWorkspaceSize() override;
    ge::graphStatus PostTiling() override;
    void GetBroadCastInfo(uint64_t& broadcastNum, uint64_t& innerBatchNum, bool& isBroadcastA, bool& isBroadcastB);

    void CalL1Tiling();
    bool CheckBatch();
    uint32_t CalcIterBatch();
    uint32_t GetGcd(uint32_t numA, uint32_t numB) const;

    // 以下方法由原 ASW 基类搬移，逻辑保持不变
    ge::graphStatus InstantiateTilingData();
    void SetBatchParams();
    void CalL1TilingDepth(uint64_t leftL1Size);
    void CalStepKs();
    bool CheckAntiQuantScale(uint64_t baseN, uint64_t dbL0c = 1) const;
    wqbmmv2_tiling::L2CacheMode SetDisableL2cache(uint32_t mL1, uint32_t kaL1, uint32_t kbL1, uint32_t nL1) const;
    uint64_t GetShapeWithDataType(uint64_t shapeSize, ge::DataType dtype) const;
    uint64_t GetSizeWithDataType(uint64_t shapeSize, ge::DataType dtype) const;

    std::unique_ptr<wqbmmv2_tiling::WeightQuantBatchMatmulV2ASWTilingDataParams> tilingData_;
    size_t tilingDataSize_ = sizeof(wqbmmv2_tiling::WeightQuantBatchMatmulV2ASWTilingDataParams);
    BasicTiling basicTiling_;
    AdaptiveSlidingWindow adaptiveWin_;

private:
    uint64_t leftL1Size_ = 0;
};
} // namespace weight_quant_batch_matmul_v2
} // namespace optiling
