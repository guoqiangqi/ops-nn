/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef OPS_RMS_NORM_FUSION_PASS_H_
#define OPS_RMS_NORM_FUSION_PASS_H_
#include "ge/fusion/pass/fusion_base_pass.h"

namespace ops {
// 直接继承稳定的图级入口；不依赖 Pattern V1/V2，也没有跨候选暂存状态。
class RmsNormFusionPass : public ge::fusion::FusionBasePass {
public:
    // context 只因框架虚函数签名而保留，不读取选项、不调用其任何方法。
    ge::Status Run(ge::GraphPtr& graph, ge::CustomPassContext&) override;
    // 独立图逻辑入口使旧版 SDK 的 UT 无需构造由框架管理的 context。
    ge::Status RunGraph(ge::GraphPtr& graph);
};
} // namespace ops
#endif
