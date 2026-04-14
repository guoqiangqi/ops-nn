/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef INDEX_INDEXBYTENSOR_STATIC_FUSION_PASS_H_
#define INDEX_INDEXBYTENSOR_STATIC_FUSION_PASS_H_

#include "ge/fusion/pass/decompose_pass.h"

namespace ops {
using namespace ge;
using namespace fusion;

class __attribute__((visibility("default"))) IndexByTensorStaticFusionPass : public DecomposePass {
public:
    IndexByTensorStaticFusionPass() : DecomposePass({AscendString("IndexByTensor")}) {}
    IndexByTensorStaticFusionPass(const std::vector<AscendString>& opTypes) : DecomposePass(opTypes) {}

protected:
    bool MeetRequirements(const GNode& matchedNode) override;

    GraphUniqPtr Replacement(const GNode& matchedNode) override;
};

} // namespace ops

#endif // INDEX_INDEXBYTENSOR_STATIC_FUSION_PASS_H_
