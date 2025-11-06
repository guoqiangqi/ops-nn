/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file weight_quant_batch_matmul_v2_reg_base_tiling.h
 * \brief
 * ATTENTION: MAKE SURE 'BEGIN_TILING_DATA_DEF' STAY IN THE SAME LINE (28) USING BLANK LINES.
 * 
 * 
 * 
 * 
 * 
 */
#ifndef WEIGHT_QUANT_BATCH_MATMUL_V2_REG_BASE_TILING_H
#define WEIGHT_QUANT_BATCH_MATMUL_V2_REG_BASE_TILING_H

#include "weight_quant_batch_matmul_v2_basic_block_tiling.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(WeightQuantBatchMatmulV2RegBaseTilingData)
TILING_DATA_FIELD_DEF(uint8_t, cubeBlockDimN);
TILING_DATA_FIELD_DEF(uint8_t, cubeBlockDimM);
TILING_DATA_FIELD_DEF(uint8_t, vecCoreParallel);
TILING_DATA_FIELD_DEF(uint8_t, reserve1);

TILING_DATA_FIELD_DEF(uint16_t, AL1Pingpong);
TILING_DATA_FIELD_DEF(uint16_t, BL1Pingpong);

TILING_DATA_FIELD_DEF(uint64_t, kSize);
TILING_DATA_FIELD_DEF(uint64_t, nSize);
TILING_DATA_FIELD_DEF(uint64_t, groupSize);
TILING_DATA_FIELD_DEF(uint64_t, mSize);
TILING_DATA_FIELD_DEF(uint64_t, nBubSize);
TILING_DATA_FIELD_DEF(uint64_t, kBubSize);
TILING_DATA_FIELD_DEF_STRUCT(TCubeTiling, matmulTiling);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(WeightQuantBatchMatmulV2_50352130, WeightQuantBatchMatmulV2RegBaseTilingData)
REGISTER_TILING_DATA_CLASS(WeightQuantBatchMatmulV2_58740738, WeightQuantBatchMatmulV2RegBaseTilingData)
REGISTER_TILING_DATA_CLASS(WeightQuantBatchMatmulV2_62935042, WeightQuantBatchMatmulV2RegBaseTilingData)
REGISTER_TILING_DATA_CLASS(WeightQuantBatchMatmulV2_54546434, WeightQuantBatchMatmulV2RegBaseTilingData)
REGISTER_TILING_DATA_CLASS(WeightQuantBatchMatmulV2_34410090498, WeightQuantBatchMatmulV2RegBaseTilingData)
REGISTER_TILING_DATA_CLASS(WeightQuantBatchMatmulV2_34418479106, WeightQuantBatchMatmulV2RegBaseTilingData)
REGISTER_TILING_DATA_CLASS(WeightQuantBatchMatmulV2_33574914, WeightQuantBatchMatmulV2RegBaseTilingData)
REGISTER_TILING_DATA_CLASS(WeightQuantBatchMatmulV2_41963522, WeightQuantBatchMatmulV2RegBaseTilingData)
REGISTER_TILING_DATA_CLASS(WeightQuantBatchMatmulV2_46157826, WeightQuantBatchMatmulV2RegBaseTilingData)
REGISTER_TILING_DATA_CLASS(WeightQuantBatchMatmulV2_37769218, WeightQuantBatchMatmulV2RegBaseTilingData)
REGISTER_TILING_DATA_CLASS(WeightQuantBatchMatmulV2_16797698, WeightQuantBatchMatmulV2RegBaseTilingData)
REGISTER_TILING_DATA_CLASS(WeightQuantBatchMatmulV2_25186306, WeightQuantBatchMatmulV2RegBaseTilingData)
REGISTER_TILING_DATA_CLASS(WeightQuantBatchMatmulV2_29380610, WeightQuantBatchMatmulV2RegBaseTilingData)
REGISTER_TILING_DATA_CLASS(WeightQuantBatchMatmulV2_20992002, WeightQuantBatchMatmulV2RegBaseTilingData)
REGISTER_TILING_DATA_CLASS(WeightQuantBatchMatmulV2_4345319426, WeightQuantBatchMatmulV2RegBaseTilingData)
REGISTER_TILING_DATA_CLASS(WeightQuantBatchMatmulV2_4353708034, WeightQuantBatchMatmulV2RegBaseTilingData)
REGISTER_TILING_DATA_CLASS(WeightQuantBatchMatmulV2_4357902338, WeightQuantBatchMatmulV2RegBaseTilingData)
REGISTER_TILING_DATA_CLASS(WeightQuantBatchMatmulV2_4349513730, WeightQuantBatchMatmulV2RegBaseTilingData)
REGISTER_TILING_DATA_CLASS(WeightQuantBatchMatmulV2_38705057794, WeightQuantBatchMatmulV2RegBaseTilingData)
REGISTER_TILING_DATA_CLASS(WeightQuantBatchMatmulV2_38713446402, WeightQuantBatchMatmulV2RegBaseTilingData)
REGISTER_TILING_DATA_CLASS(WeightQuantBatchMatmulV2_4328542210, WeightQuantBatchMatmulV2RegBaseTilingData)
REGISTER_TILING_DATA_CLASS(WeightQuantBatchMatmulV2_4336930818, WeightQuantBatchMatmulV2RegBaseTilingData)
REGISTER_TILING_DATA_CLASS(WeightQuantBatchMatmulV2_4341125122, WeightQuantBatchMatmulV2RegBaseTilingData)
REGISTER_TILING_DATA_CLASS(WeightQuantBatchMatmulV2_4332736514, WeightQuantBatchMatmulV2RegBaseTilingData)
REGISTER_TILING_DATA_CLASS(WeightQuantBatchMatmulV2_4311764994, WeightQuantBatchMatmulV2RegBaseTilingData)
REGISTER_TILING_DATA_CLASS(WeightQuantBatchMatmulV2_4320153602, WeightQuantBatchMatmulV2RegBaseTilingData)
REGISTER_TILING_DATA_CLASS(WeightQuantBatchMatmulV2_4324347906, WeightQuantBatchMatmulV2RegBaseTilingData)
REGISTER_TILING_DATA_CLASS(WeightQuantBatchMatmulV2_4315959298, WeightQuantBatchMatmulV2RegBaseTilingData)
REGISTER_TILING_DATA_CLASS(WeightQuantBatchMatmulV2_17230221314, WeightQuantBatchMatmulV2RegBaseTilingData)
REGISTER_TILING_DATA_CLASS(WeightQuantBatchMatmulV2_17238609922, WeightQuantBatchMatmulV2RegBaseTilingData)
REGISTER_TILING_DATA_CLASS(WeightQuantBatchMatmulV2_17242804226, WeightQuantBatchMatmulV2RegBaseTilingData)
REGISTER_TILING_DATA_CLASS(WeightQuantBatchMatmulV2_17234415618, WeightQuantBatchMatmulV2RegBaseTilingData)
REGISTER_TILING_DATA_CLASS(WeightQuantBatchMatmulV2_51589959682, WeightQuantBatchMatmulV2RegBaseTilingData)
REGISTER_TILING_DATA_CLASS(WeightQuantBatchMatmulV2_51598348290, WeightQuantBatchMatmulV2RegBaseTilingData)
REGISTER_TILING_DATA_CLASS(WeightQuantBatchMatmulV2_17213444098, WeightQuantBatchMatmulV2RegBaseTilingData)
REGISTER_TILING_DATA_CLASS(WeightQuantBatchMatmulV2_17221832706, WeightQuantBatchMatmulV2RegBaseTilingData)
REGISTER_TILING_DATA_CLASS(WeightQuantBatchMatmulV2_17226027010, WeightQuantBatchMatmulV2RegBaseTilingData)
REGISTER_TILING_DATA_CLASS(WeightQuantBatchMatmulV2_17217638402, WeightQuantBatchMatmulV2RegBaseTilingData)
REGISTER_TILING_DATA_CLASS(WeightQuantBatchMatmulV2_17196666882, WeightQuantBatchMatmulV2RegBaseTilingData)
REGISTER_TILING_DATA_CLASS(WeightQuantBatchMatmulV2_17205055490, WeightQuantBatchMatmulV2RegBaseTilingData)
REGISTER_TILING_DATA_CLASS(WeightQuantBatchMatmulV2_17209249794, WeightQuantBatchMatmulV2RegBaseTilingData)
REGISTER_TILING_DATA_CLASS(WeightQuantBatchMatmulV2_17200861186, WeightQuantBatchMatmulV2RegBaseTilingData)
REGISTER_TILING_DATA_CLASS(WeightQuantBatchMatmulV2_21525188610, WeightQuantBatchMatmulV2RegBaseTilingData)
REGISTER_TILING_DATA_CLASS(WeightQuantBatchMatmulV2_21533577218, WeightQuantBatchMatmulV2RegBaseTilingData)
REGISTER_TILING_DATA_CLASS(WeightQuantBatchMatmulV2_21537771522, WeightQuantBatchMatmulV2RegBaseTilingData)
REGISTER_TILING_DATA_CLASS(WeightQuantBatchMatmulV2_21529382914, WeightQuantBatchMatmulV2RegBaseTilingData)
REGISTER_TILING_DATA_CLASS(WeightQuantBatchMatmulV2_55884926978, WeightQuantBatchMatmulV2RegBaseTilingData)
REGISTER_TILING_DATA_CLASS(WeightQuantBatchMatmulV2_55893315586, WeightQuantBatchMatmulV2RegBaseTilingData)
REGISTER_TILING_DATA_CLASS(WeightQuantBatchMatmulV2_21508411394, WeightQuantBatchMatmulV2RegBaseTilingData)
REGISTER_TILING_DATA_CLASS(WeightQuantBatchMatmulV2_21516800002, WeightQuantBatchMatmulV2RegBaseTilingData)
REGISTER_TILING_DATA_CLASS(WeightQuantBatchMatmulV2_21520994306, WeightQuantBatchMatmulV2RegBaseTilingData)
REGISTER_TILING_DATA_CLASS(WeightQuantBatchMatmulV2_21512605698, WeightQuantBatchMatmulV2RegBaseTilingData)
REGISTER_TILING_DATA_CLASS(WeightQuantBatchMatmulV2_21491634178, WeightQuantBatchMatmulV2RegBaseTilingData)
REGISTER_TILING_DATA_CLASS(WeightQuantBatchMatmulV2_21500022786, WeightQuantBatchMatmulV2RegBaseTilingData)
REGISTER_TILING_DATA_CLASS(WeightQuantBatchMatmulV2_21504217090, WeightQuantBatchMatmulV2RegBaseTilingData)
REGISTER_TILING_DATA_CLASS(WeightQuantBatchMatmulV2_21495828482, WeightQuantBatchMatmulV2RegBaseTilingData)
REGISTER_TILING_DATA_CLASS(WeightQuantBatchMatmulV2RegBaseTilingDataOp, WeightQuantBatchMatmulV2RegBaseTilingData)

class WeightQuantBatchMatmulV2RegBase : public WeightQuantBatchMatmulV2Tiling
{
public:
    explicit WeightQuantBatchMatmulV2RegBase(gert::TilingContext* context) : WeightQuantBatchMatmulV2Tiling(context)
    {
        if (context->GetCompileInfo() == nullptr) {
            InitCompileInfo();
        }
        tilingSolver_.Init();
    }

    ~WeightQuantBatchMatmulV2RegBase() override = default;

protected:
    bool IsCapable() override;
    ge::graphStatus DoOpTiling() override;
    ge::graphStatus DoLibApiTiling() override
    {
        return ge::GRAPH_SUCCESS;
    }
    uint64_t GetTilingKey() const override;
    ge::graphStatus GetWorkspaceSize() override;
    void PrintCVTilingData(bool debugLevel) const;
    ge::graphStatus PostTiling() override;
    const WeightQuantBatchMatmulV2RegBaseTilingData GetTilingData() const
    {
        return *tilingData_;
    }
    std::unique_ptr<WeightQuantBatchMatmulV2RegBaseTilingData> tilingData_ = nullptr;

private:
    void SetBubTiling();
    void SetAdditionalParam();
    void GetBubTilingA16W4NZ(int64_t& nBubSize, int64_t& kBubSize) const;
    void GetBubTilingA16W4ND(int64_t& nBubSize, int64_t& kBubSize) const;
    void GetBubTilingA16W8NDPerGroup(int64_t& nBubSize, int64_t& kBubSize) const;
    void SetMatmulTiling();

    WeightQuantBatchMatmulV2BasicBlockTiling tilingSolver_;

private:
    ge::graphStatus InstantiateTilingData();
};
} // namespace optiling
#endif // WEIGHT_QUANT_BATCH_MATMUL_V2_REG_BASE_TILING_H