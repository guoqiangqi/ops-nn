/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file matmul_v3_fma_tiling.h
 * \brief fp32高精度模式vector FMA矩阵乘tiling模板
 */
#pragma once

#include "matmul_v3_base_tiling_advanced.h"

namespace optiling {
namespace matmul_v3_advanced {
class MatMulV3FmaTiling : public MatMulV3BaseTiling {
public:
    MatMulV3FmaTiling(gert::TilingContext* context, MatMulTilingCfg& cfg) : MatMulV3BaseTiling(context, cfg) {};

    ~MatMulV3FmaTiling() override = default;

protected:
    bool IsCapable() override;

    ge::graphStatus DoOpTiling() override;

    uint64_t GetTilingKey() const override;

    ge::graphStatus GetTilingData(TilingResult& tiling) const override;

private:
    static constexpr uint64_t BASE = 64;
    // baseM/baseN按16对齐(fp32下行长为64B倍数), 方便GM到UB的常规搬运
    static constexpr uint64_t ALIGN_MN = 16;
    // regbase 256B, fp32一次64个数; baseN的UB物理行宽按64对齐, 单行最多4个chunk(256),
    // 与kernel侧block_mmad_fma_mul.h的MAX_N_CHUNK保持一致
    static constexpr uint64_t MAX_N_CHUNK = 4;
};
} // namespace matmul_v3_advanced
} // namespace optiling
