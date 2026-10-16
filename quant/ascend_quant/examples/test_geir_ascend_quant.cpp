/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Construct an AscendQuant GE graph and serialize it for inspection or later compilation.
#include <iostream>
#include "graph/graph.h"
#include "ops_proto_legacy.h"
#include "../op_graph/ascend_quant_proto.h"

int main(int argc, char **argv)
{
    const char *path = argc > 1 ? argv[1] : "ascend_quant_graph.pb";
    const ge::Shape shape({1, 16, 2, 2});
    auto x = ge::op::Data("x").set_attr_index(0);
    const ge::TensorDesc input(shape, ge::FORMAT_NCHW, ge::DT_FLOAT16);
    if (x.update_input_desc_x(input) != ge::GRAPH_SUCCESS ||
        x.update_output_desc_y(input) != ge::GRAPH_SUCCESS) {
        return 1;
    }
    auto quant = ge::op::AscendQuant("quant")
                     .set_input_x(x)
                     .set_attr_scale(2.0F)
                     .set_attr_offset(0.0F)
                     .set_attr_sqrt_mode(false)
                     .set_attr_round_mode("Round")
                     .set_attr_dst_type(ge::DT_INT8);
    if (quant.update_output_desc_y(ge::TensorDesc(shape, ge::FORMAT_NCHW, ge::DT_INT8)) !=
        ge::GRAPH_SUCCESS) {
        return 1;
    }
    ge::Graph graph("ascend_quant_example");
    graph.SetInputs({x}).SetOutputs({quant});
    if (!graph.IsValid() || graph.SaveToFile(path) != ge::GRAPH_SUCCESS) {
        return 1;
    }
    std::cout << "Saved AscendQuant graph to " << path << '\n';
    return 0;
}
