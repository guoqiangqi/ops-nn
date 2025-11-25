/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND,
 * either express or implied, including but not limited to non-infringement, merchantability,
 * or fitness for a particular purpose.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file log_softmax_v2_def.cpp
 * \brief LogSoftmaxV2 op definition (host)
 */

#include "register/op_def_registry.h"

namespace ops {
class LogSoftmaxV2 : public OpDef {
public:
    explicit LogSoftmaxV2(const char *name) : OpDef(name)
    {
        // input0: logits
        this->Input("logits")
            .ParamType(REQUIRED)
            .DataType({ ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_BF16 })                  // float16,float,bfloat16
            .Format({ ge::FORMAT_ND,  ge::FORMAT_ND,  ge::FORMAT_ND })                // ND,ND,ND
            .UnknownShapeFormat({ ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND })      // 动态 shape 也是 ND
            .AutoContiguous();

        // output0: logsoftmax
        this->Output("logsoftmax")
            .ParamType(REQUIRED)
            .DataType({ ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_BF16 })                  // 与输入一致
            .Format({ ge::FORMAT_ND,  ge::FORMAT_ND,  ge::FORMAT_ND })
            .UnknownShapeFormat({ ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND })
            .AutoContiguous();

        // attr: axes (listInt, optional, default -1, "all")
        // 这里按 CANN 新接口写法，具体 AttrBuilder API 如有出入，按你本地版本小改一下即可
        std::vector<int64_t> defaultAxes = { -1 };
        this->Attr("axes")
            .SetType(ge::OpAttrType::LIST_INT)
            .SetIsOptional(true)
            .SetDefaultValue(defaultAxes);
        // “value: all” 语义上表示可以取任意合法轴，range 不再额外限制

        // AICore 配置：对齐你给的算子信息 dynamicCompileStatic / dynamicRankSupport / dynamicShapeSupport / precision_reduce
        OpAICoreConfig aicoreConfig;
        aicoreConfig.DynamicCompileStaticFlag(true)     // dynamicCompileStatic: true
            .DynamicFormatFlag(false)                   // 只支持 ND
            .DynamicRankSupportFlag(true)               // dynamicRankSupport: true
            .DynamicShapeSupportFlag(true)              // dynamicShapeSupport: true
            .NeedCheckSupportFlag(false)                // 这里按 add_example 一样关闭
            .PrecisionReduceFlag(false)                 // precision_reduce: false
            // 这里指定 kernel 入口文件名（不含 .cpp），和 op_kernel/logsoftmax_v2.cpp 保持一致
            .ExtendCfgInfo("opFile.value", "logsoftmax_v2");

        // Ascend910B 的 AICore 配置；其他 SoC 需要时可以仿照这里再补
        this->AICore().AddConfig("ascend910b", aicoreConfig);
    }
};

// 注册算子信息
OP_ADD(LogSoftmaxV2);
} // namespace ops
