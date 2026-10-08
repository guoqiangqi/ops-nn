/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. See
 * LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file streamk_l1_tiling_calculator.h
 * \brief
 */

#ifndef STREAMK_L1_TILING_CALCULATOR_H
#define STREAMK_L1_TILING_CALCULATOR_H
#include "../quant_batch_matmul_v3_tiling_base.h"
#include "quant_batch_matmul_v3_tiling_util.h"
#include "matmul/common/op_host/math_util_nn.h"

namespace optiling {

enum class L1LoadMode : uint32_t {
    DEFAULT = 0x0U,
    A_L1_FULLLOAD = 0x1U,
    B_L1_FULLLOAD = 0x1U << 1,
    AB_L1_FULLLOAD = 0x1U << 2
};

struct StreamkL1TilingData {
    uint32_t depthKa_;
    uint32_t depthKb_;
    uint32_t stepKa_;
    uint32_t stepKb_;

    uint32_t scaleFactorA_ = 1;
    uint32_t scaleFactorB_ = 1;
};
class StreamkL1TilingCalculator {
public:
    StreamkL1TilingCalculator();
    StreamkL1TilingCalculator(const QuantBatchMatmulInfo& inputInfo, const QuantBatchMatmulV3CompileInfo& compileInfo,
                              uint64_t baseM, uint64_t baseN, uint64_t baseK);
    bool Compute(L1LoadMode mode);
    StreamkL1TilingData GetOutput() const { return l1TilingData_; };

private:
    void ComputeL1TilingDefault();
    void ComputeL1TilingAL1Fullload();
    void InitLeftL1Size();
    uint64_t GetDepthA1B1(uint64_t leftSize, uint64_t perDepthSize, uint64_t depthInit);
    uint64_t GetScaleFactorBAfullLoad(uint64_t leftSize);
    uint64_t GetDepthB1AfullLoad(uint64_t leftSize);
    void CalStepKs();

    void CalScaleFactors(uint64_t baseASize, uint64_t baseBSize, uint64_t baseScaleASize, uint64_t baseScaleBSize);
    bool isA8W8GB() const;

    const QuantBatchMatmulInfo& inputParams_;
    const QuantBatchMatmulV3CompileInfo& compileInfo_;

    uint64_t baseM_;
    uint64_t baseN_;
    uint64_t baseK_;
    uint64_t leftL1Size_;
    StreamkL1TilingData l1TilingData_;
};
} // namespace optiling
#endif
