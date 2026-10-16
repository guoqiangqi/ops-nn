/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Construct blocked tensor descriptors explicitly; deq_scale is a tensor, not a scalar attribute.
#include <iostream>
#include "graph/graph.h"
#include "ops_proto_legacy.h"
#include "../op_graph/ascend_dequant_proto.h"

int main(int argc, char **argv)
{
    const char *path = argc > 1 ? argv[1] : "ascend_dequant_graph.pb";
    const ge::Shape xShape({1, 1, 2, 2, 16});
    const ge::Shape scaleShape({1, 1, 1, 1, 16});
    auto x = ge::op::Data("x").set_attr_index(0);
    auto scale = ge::op::Data("deq_scale").set_attr_index(1);
    const ge::TensorDesc xDesc(xShape, ge::FORMAT_NC1HWC0, ge::DT_INT32);
    const ge::TensorDesc scaleDesc(scaleShape, ge::FORMAT_NC1HWC0, ge::DT_FLOAT16);
    if (x.update_input_desc_x(xDesc) != ge::GRAPH_SUCCESS ||
        x.update_output_desc_y(xDesc) != ge::GRAPH_SUCCESS ||
        scale.update_input_desc_x(scaleDesc) != ge::GRAPH_SUCCESS ||
        scale.update_output_desc_y(scaleDesc) != ge::GRAPH_SUCCESS) {
        return 1;
    }
    auto dequant = ge::op::AscendDequant("dequant")
                       .set_input_x(x)
                       .set_input_deq_scale(scale)
                       .set_attr_sqrt_mode(false)
                       .set_attr_relu_flag(false)
                       .set_attr_dtype(ge::DT_FLOAT16);
    if (dequant.update_output_desc_y(ge::TensorDesc(xShape, ge::FORMAT_NC1HWC0, ge::DT_FLOAT16)) !=
        ge::GRAPH_SUCCESS) {
        return 1;
    }
    ge::Graph graph("ascend_dequant_example");
    graph.SetInputs({x, scale}).SetOutputs({dequant});
    if (!graph.IsValid() || graph.SaveToFile(path) != ge::GRAPH_SUCCESS) {
        return 1;
    }
    std::cout << "Saved AscendDequant graph to " << path << '\n';
    return 0;
}
