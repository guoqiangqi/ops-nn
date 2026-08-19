/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
/**
 * NOTE: Portions of this code were AI-generated and have been
 * technically reviewed for functional accuracy and security
 */
#include "register/op_def_registry.h"

namespace ops {
class MultilabelMarginLoss : public OpDef {
public:
    explicit MultilabelMarginLoss(const char* name) : OpDef(name)
    {
        // regbase(ascend950): 独立重定义输入输出——is_target 扩展为 6 组(前 3 GE 保 int32, 后 3 aclnn 跟随 self)。
        static const std::vector<ge::DataType> xy6 = {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16,
                                                      ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16};
        static const std::vector<ge::DataType> tgt6 = {ge::DT_INT32, ge::DT_INT32, ge::DT_INT32,
                                                       ge::DT_INT32, ge::DT_INT32, ge::DT_INT32};
        static const std::vector<ge::DataType> ist6 = {ge::DT_INT32, ge::DT_INT32,   ge::DT_INT32,
                                                       ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16};
        static const std::vector<ge::Format> fmt6 = {ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                                                     ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND};
        OpAICoreConfig regbaseConfig;
        regbaseConfig.Input("x").ParamType(REQUIRED).DataType(xy6).Format(fmt6).UnknownShapeFormat(fmt6);
        regbaseConfig.Input("target").ParamType(REQUIRED).DataType(tgt6).Format(fmt6).UnknownShapeFormat(fmt6);
        regbaseConfig.Output("y").ParamType(REQUIRED).DataType(xy6).Format(fmt6).UnknownShapeFormat(fmt6);
        regbaseConfig.Output("is_target").ParamType(REQUIRED).DataType(ist6).Format(fmt6).UnknownShapeFormat(fmt6);
        regbaseConfig.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(false)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(true)
            .ExtendCfgInfo("opFile.value", "multilabel_margin_loss");
        this->AICore().AddConfig("ascend950", regbaseConfig);
    }
};
OP_ADD(MultilabelMarginLoss);
} // namespace ops
