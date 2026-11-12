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
 * \file fused_mat_mul_tiling_helper.h
 * \brief Shared vector epilogue tiling calculations.
 */
#pragma once

#include "matmul/mat_mul_v3/op_host/op_tiling/arch35/matmul_v3_tiling_helper.h"

namespace optiling {
namespace fused_matmul {

class FusedMatMulTilingHelper {
public:
    static MatMulV3L0C2Out GetVectorOutputMode(const MatmulV3CompileInfo& compileInfo);
    static bool AdjustBasicTile(const MatmulV3CompileInfo& compileInfo, const matmul_v3_advanced::MatMulV3Args& args,
                                matmul_v3_advanced::MatMulV3RunInfo& runInfo, uint64_t batch);
    static bool CheckGeluStreamKTile(const MatmulV3CompileInfo& compileInfo,
                                     const matmul_v3_advanced::MatMulV3Args& args,
                                     const matmul_v3_advanced::MatMulV3RunInfo& runInfo);
};

} // namespace fused_matmul
} // namespace optiling
