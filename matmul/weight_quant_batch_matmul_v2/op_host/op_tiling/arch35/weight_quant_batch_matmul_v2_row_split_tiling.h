/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file weight_quant_batch_matmul_v2_row_split_tiling.h
 * \brief 小 shape 按行分核（RowSplit）tiling 模板：仅沿 M 轴分核，N 轴整载，索引计算最简单
 */

#pragma once

#include <string>

#include "weight_quant_batch_matmul_v2_adaptive_sliding_window_tiling.h"
#include "matmul/weight_quant_batch_matmul_v2/op_kernel/arch35/weight_quant_batch_matmul_v2_arch35_tiling_data.h"

namespace optiling {
namespace weight_quant_batch_matmul_v2 {
struct RowSplitInfo {
    uint64_t baseM = 0;     // M 轴基本块大小
    uint64_t baseN = 0;     // N 轴整载后的基本块大小（对齐后的 nSize）
    uint64_t baseK = 0;
    uint64_t mBlockCnt = 0; // M 轴基本块数量
    uint64_t mTail = 0;     // M 轴尾块有效行数
    uint64_t round = 0;     // 单核执行的轮数
};

class WeightQuantBatchMatmulV2TilingRowSplit : public WeightQuantBatchMatmulV2Tiling {
public:
    explicit WeightQuantBatchMatmulV2TilingRowSplit(gert::TilingContext* context)
        : WeightQuantBatchMatmulV2Tiling(context)
    {
        if (context->GetCompileInfo() == nullptr) {
            InitCompileInfo();
        }
    }
    ~WeightQuantBatchMatmulV2TilingRowSplit() override = default;

protected:
    bool IsCapable() override;
    ge::graphStatus DoOpTiling() override;
    ge::graphStatus DoLibApiTiling() override;
    uint64_t GetTilingKey() const override;
    ge::graphStatus GetWorkspaceSize() override;
    ge::graphStatus PostTiling() override;

    std::unique_ptr<wqbmmv2_tiling::WeightQuantBatchMatmulV2RowSplitTilingDataParams> tilingData_;
    size_t tilingDataSize_ = sizeof(wqbmmv2_tiling::WeightQuantBatchMatmulV2RowSplitTilingDataParams);

    ge::graphStatus InstantiateTilingData();
    void CalcBasicBlock();
    bool CheckBufferCapable() const;
    uint64_t GetShapeWithDataType(uint64_t shapeSize, ge::DataType dtype) const;
    uint64_t GetSizeWithDataType(uint64_t shapeSize, ge::DataType dtype) const;
    void CalRowSplitInfo();
    void CalL1Tiling();
    void CalL1TilingDepth(uint64_t leftL1Size);
    void CalStepKs();
    bool CheckAntiQuantScale(uint64_t baseN, uint64_t dbL0c = 1) const;
    void SetTilingData();
    void SetBatchParams();
    std::string TilingDataToJson(
        const wqbmmv2_tiling::WeightQuantBatchMatmulV2RowSplitTilingDataParams& tilingData) const;
    wqbmmv2_tiling::L2CacheMode SetDisableL2cache(uint32_t mL1, uint32_t kaL1, uint32_t kbL1, uint32_t nL1) const;
    BasicTiling basicTiling_;

private:
    OptimizationAlgorithmSubCategory algorithmSubCategory_ = OptimizationAlgorithmSubCategory::ROW_SPLIT;
    Mte2Configuration mte2Config_ = Mte2Configuration::MTE2_INNER_SIZE_512_BUF_NUM_2;

    RowSplitInfo rowSplit_;
};
} // namespace weight_quant_batch_matmul_v2
} // namespace optiling
