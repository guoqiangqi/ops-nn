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
 * \file sync_batch_norm_gather_stats_with_counts_def.cpp
 * \brief
 */
#include "register/op_def_registry.h"

namespace ops {
static const std::vector<ge::Format> format = {
    ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND
};

static const std::vector<ge::DataType> valueDataType = {
    ge::DT_BF16,  ge::DT_FLOAT16, ge::DT_FLOAT
};

class SyncBatchNormGatherStatsWithCounts : public OpDef {
public:
    explicit SyncBatchNormGatherStatsWithCounts(const char* name) : OpDef(name) {
        this->Input("mean_all").ParamType(REQUIRED).DataType(valueDataType).Format(format).UnknownShapeFormat(format);
        this->Input("invert_std_all")
            .ParamType(REQUIRED)
            .DataType(valueDataType)
            .Format(format)
            .UnknownShapeFormat(format);
        this->Input("count_all")
            .ParamType(REQUIRED)
            .DataType(valueDataType)
            .Format(format)
            .UnknownShapeFormat(format);
        this->Input("mean_broadcast")
            .ParamType(REQUIRED)
            .DataType(valueDataType)
            .Format(format)
            .UnknownShapeFormat(format);
        this->Input("count_sum")
            .ParamType(REQUIRED)
            .DataType(valueDataType)
            .Format(format)
            .UnknownShapeFormat(format);
        this->Input("running_var")
            .ParamType(REQUIRED)
            .DataType(valueDataType)
            .Format(format)
            .UnknownShapeFormat(format);
        this->Output("invert_std").ParamType(REQUIRED).DataType(valueDataType).Format(format).UnknownShapeFormat(format);
        this->Output("running_var_update")
            .ParamType(REQUIRED)
            .DataType(valueDataType)
            .Format(format)
            .UnknownShapeFormat(format);
        this->Attr("momentum").AttrType(OPTIONAL).Float(0.01);
        this->Attr("epsilon").AttrType(OPTIONAL).Float(0.00001);

        OpAICoreConfig aicore_config;
        aicore_config.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(false)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(true)
            .ExtendCfgInfo("opFile.value", "sync_batch_norm_gather_stats_with_counts_apt");
        this->AICore().AddConfig("ascend950", aicore_config);
    }
};

OP_ADD(SyncBatchNormGatherStatsWithCounts);
} // namespace ops
