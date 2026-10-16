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
 * \file weight_quant_batch_matmul_v2_mc62_tiling.h
 * \brief WeightQuantBatchMatmulV2 面向 1952 芯片（编译单元 mc62，host 侧 arch 为 NpuArch::DAV_RESV）的
 *        A16W4 pergroup NZ tiling 模板
 */

#pragma once

#include "../weight_quant_batch_matmul_v2_tiling.h"
#include "matmul/weight_quant_batch_matmul_v2/op_kernel/arch35/weight_quant_batch_matmul_v2_arch35_tiling_data.h"
#include "error_util.h"

namespace optiling {
namespace weight_quant_batch_matmul_v2 {

class WeightQuantBatchMatmulV2TilingMc62 : public WeightQuantBatchMatmulV2Tiling {
public:
    explicit WeightQuantBatchMatmulV2TilingMc62(gert::TilingContext* context) : WeightQuantBatchMatmulV2Tiling(context)
    {
        if (context->GetCompileInfo() == nullptr) {
            InitCompileInfo();
        }
    };
    ~WeightQuantBatchMatmulV2TilingMc62() override = default;

protected:
    bool IsCapable() override;

    ge::graphStatus DoOpTiling() override;

    // 4、计算高阶API的TilingData
    ge::graphStatus DoLibApiTiling() override { return ge::GRAPH_SUCCESS; }

    // 5、计算TilingKey
    uint64_t GetTilingKey() const override;

    // 6、计算Workspace 大小
    ge::graphStatus GetWorkspaceSize() override;

    ge::graphStatus PostTiling() override;

private:
    ge::graphStatus InstantiateTilingData();
    bool CheckOptionalInputs() const;
    bool SelectBaseBlock();
    void CalTailBasicBlock();
    void SetMatmulTiling() const;
    void SetBlockParams();
    void PrintTilingData() const;

    std::unique_ptr<wqbmmv2_tiling::WeightQuantBatchMatmulV2Mc62TilingDataParams> tilingData_;
    size_t tilingDataSize_ = sizeof(wqbmmv2_tiling::WeightQuantBatchMatmulV2Mc62TilingDataParams);

    uint64_t baseM_ = 0;
    uint64_t baseN_ = 0;
    uint64_t baseK_ = 0;
    uint64_t stepK_ = 0; // L0 上 K 方向窗口大小，L1 上的 baseK 按 stepK_ 切分载入 L0
    uint64_t mTailCnt_ = 1; // 最后一轮尾块 m 方向重切分份数，与 ASW CalTailBasicBlock 一致
    uint64_t nTailCnt_ = 1; // 最后一轮尾块 n 方向重切分份数，mc62 baseN<=64 恒为 1
    uint64_t usedCoreNum_ = 0;
};
} // namespace weight_quant_batch_matmul_v2
} // namespace optiling
