/**
* This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "platform/platform_info.h"
#include "ge/fusion/pass/decompose_pass.h"

#ifndef NN_ADAPTIVE_AVG_POOL2D_FUSION_PASS_H
#define NN_ADAPTIVE_AVG_POOL2D_FUSION_PASS_H
namespace ops {
using namespace ge;
using namespace fe;
using namespace fusion;

class __attribute__((visibility("default"))) AdaptiveAvgPool2dFusionPass : public DecomposePass {
public:
    AdaptiveAvgPool2dFusionPass(const std::vector<AscendString> &op_types) : DecomposePass(op_types) {} 
protected:
    bool MeetRequirements(const GNode &match_node) override;
    
    GraphUniqPtr Replacement(const GNode &match_node) override;
};
}//namespace ops
#endif // NN_ADAPTIVE_AVG_POOL2D_FUSION_PASS_H