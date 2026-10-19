/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file conv2d_demo_base_tiling.h
 * \brief Conv2DDemo base tiling: parses NCHW input shapes and conv attrs, then fills the
 *        demo tiling data (single m/n tile, k tiles of 16, batch split across 32 cores).
 */

#ifndef OPS_BUILT_IN_OP_TILING_RUNTIME_CONV2D_DEMO_BASE_TILING_H
#define OPS_BUILT_IN_OP_TILING_RUNTIME_CONV2D_DEMO_BASE_TILING_H

#include "op_host/tiling_base.h"
#include "conv2d_demo/op_kernel/arch35/conv2d_demo_tiling_data.h"
#include "conv2d_demo_api_tiling.h"

namespace optiling {
namespace conv_ops_tiling {
class Conv2dDemoBaseTiling : public Ops::NN::Optiling::TilingBaseClass {
public:
    explicit Conv2dDemoBaseTiling(gert::TilingContext* context) : Ops::NN::Optiling::TilingBaseClass(context) {};
    ~Conv2dDemoBaseTiling() override {};

protected:
    bool IsCapable() override {return true;};
    ge::graphStatus GetPlatformInfo() override {return ge::GRAPH_SUCCESS;};
    ge::graphStatus GetShapeAttrsInfo() override {return ge::GRAPH_SUCCESS;};
    ge::graphStatus DoOpTiling() override;
    ge::graphStatus DoLibApiTiling() override;
    [[nodiscard]] uint64_t GetTilingKey() const override {return 0;}; // set tilingkey default 0
    ge::graphStatus GetWorkspaceSize() override {return ge::GRAPH_SUCCESS;};
    ge::graphStatus PostTiling() override;

private:
    conv_tiling::Conv2dDemoTiling conv2dApiTiling_;
};
} // namespace conv_ops_tiling
} // namespace optiling
#endif // OPS_BUILT_IN_OP_TILING_RUNTIME_CONV2D_DEMO_BASE_TILING_H
