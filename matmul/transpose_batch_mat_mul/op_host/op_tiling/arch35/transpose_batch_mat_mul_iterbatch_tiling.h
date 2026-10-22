/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You should not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT OF MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file transpose_batch_mat_mul_iterbatch_tiling.h
 * \brief TransposeBatchMatMul iterbatch模板tiling, 参照batchmatmul_v3_iterbatch_basicapi_tiling:
 *        等batch场景L1装载多batch + L0按iterBatchL0分批mmad的Blaze iterbatch优化,
 *        支持x1 mbk非连续(permX1=[1,0,2]) / x2 nbk·kbn批次居中非连续(transBatchB) / bmn输出(permY=[0,1,2])
 */

#pragma once

#include "matmul/mat_mul_v3/op_host/op_tiling/arch35/matmul_v3_base_tiling_advanced.h"
#include "transpose_batch_mat_mul_tiling_key.h"

namespace optiling {
namespace transpose_batch_mat_mul_advanced {
using namespace matmul_v3_advanced;
class TransposeBatchMatMulIterBatchTiling : public MatMulV3BaseTiling {
public:
    TransposeBatchMatMulIterBatchTiling(gert::TilingContext* context, MatMulTilingCfg& cfg)
        : MatMulV3BaseTiling(context, cfg) {};

    ~TransposeBatchMatMulIterBatchTiling() override = default;

protected:
    bool IsCapable() override;

    ge::graphStatus DoOpTiling() override;

    uint64_t GetTilingKey() const override;

    uint64_t GetNumBlocks() const override;

    ge::graphStatus GetTilingData(TilingResult& tiling) const override;

    ge::graphStatus GetTilingDataProcess(BatchMatMulV3TilingData& tilingData) const override;

private:
    void GetTransposeBatchMatMulInfo();

    TBMMPermX1 permX1_ = TBMMPermX1::PERM_X1_0_1_2;
    TBMMPermX2 permX2_ = TBMMPermX2::PERM_X2_0_1_2;
    TBMMPermY permY_ = TBMMPermY::PERM_Y_1_0_2;
    uint32_t transBatchB_ = 0; // B批次居中非连续视图: 0=连续 1=nbk存储(n,b,k) 2=kbn存储(k,b,n, permX2=[1,0,2])
    uint64_t alignMValue_{0};
    uint64_t alignNValue_{0};
    uint64_t alignKValue_{0};
    uint64_t iterBatchL0A_{0};
    uint64_t iterBatchL0B_{0};
    uint64_t iterBatchL0C_{0};
    uint64_t iterBatchL1_{0};
    bool l0CanLoadBatch_{false};
};
} // namespace transpose_batch_mat_mul_advanced
} // namespace optiling
