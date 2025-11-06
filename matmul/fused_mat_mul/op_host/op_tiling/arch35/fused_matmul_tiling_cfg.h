/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file fused_matmul_tiling_cfg.h
 * \brief
 */
#ifndef __FUSED_MATMUL_TILING_CFG_H__
#define __FUSED_MATMUL_TILING_CFG_H__

#include <exe_graph/runtime/tiling_context.h>

#include "matmul/mat_mul_v3/op_host/op_tiling/arch35/matmul_tiling_cfg.h"
#include "matmul/mat_mul_v3/op_host/op_tiling/arch35/matmul_v3_common_advanced.h"
#include "matmul/mat_mul_v3/op_host/op_tiling/arch35/matmul_v3_tiling_data.h"
#include "matmul/common/op_host//math_util.h"
#include "exe_graph/runtime/tiling_context.h"

namespace optiling {
class FusedMatMulTilingCfg : public MatMulTilingCfg {
public:
    FusedMatMulTilingCfg(gert::TilingContext* context, const void* compileInfoIn, const void* argsIn)
        : MatMulTilingCfg(true, compileInfoIn, argsIn), context_(context)
    {}

    ge::graphStatus Update(const TilingResult& result) override;
    ge::graphStatus UpdateTilingKey(const uint64_t tilingKey, uint64_t& newTilingKey);
    ge::graphStatus SetTilingData(const TilingResult& tiling);

private:
    gert::TilingContext* context_ = nullptr;
    ge::graphStatus GetTranMode(const uint64_t tilingKey, uint64_t& transMode);
    ge::graphStatus GetOpTypeValue(const uint64_t tilingKey, uint64_t& opTypeValue);
};

} // namespace optiling

#endif