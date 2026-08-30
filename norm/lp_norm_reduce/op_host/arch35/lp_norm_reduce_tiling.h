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
 * \file lp_norm_reduce_tiling.h
 * \brief
 */
#ifndef OPS_LP_NORM_REDUCE_TILING_H_
#define OPS_LP_NORM_REDUCE_TILING_H_

#include <vector>
#include "register/tilingdata_base.h"
#include "atvoss/reduce/reduce_tiling.h"
#include "atvoss/reduce/reduce_tiling_data.h"
#include "../../op_kernel/arch35/lp_norm_reduce_tiling_data.h"

using namespace Ops::Base;

namespace optiling {
struct LpNormReduceTilingKey {
    ReduceTilingKey reduceTiling;
    uint32_t templateNum = 0;
};

class LpNormReduceTiling {
public:
    explicit LpNormReduceTiling(gert::TilingContext* context) : tilingContext_(context) {};
    ge::graphStatus RunTiling(const ReduceOpCompileInfo* compileInfo);

private:
    ge::graphStatus GetAndCheckDtypes();
    ge::graphStatus GetAndCheckReduceAxis();
    ge::graphStatus CheckOutputShape();
    ge::graphStatus GetAndCheckAttrP();
    ge::graphStatus CheckEmptyReductionDomain();
    ge::graphStatus TilingReduce(const ReduceOpCompileInfo* compileInfo);
    ge::graphStatus SetTilingData();

    // 按 p 选定的 DAG 实例化 reduce 模板; DtypeCase 决定 <T, PromoteT, OutT>
    template <template <typename, typename, typename> class Dag>
    ge::graphStatus DoTiling4Dag(const ReduceOpCompileInfo* compileInfo, ReduceOpInputParam& opInput);

private:
    gert::TilingContext* tilingContext_ = nullptr;
    LpNormReduceTilingData* tilingData_ = nullptr;
    LpNormReduceTilingKey key_;
    ge::DataType xDtype_ = ge::DT_FLOAT;
    int64_t p_ = 0;
    std::vector<int64_t> reduceAxis_;
    uint32_t templateNum_ = 0;
};
} // namespace optiling
#endif // OPS_LP_NORM_REDUCE_TILING_H_
