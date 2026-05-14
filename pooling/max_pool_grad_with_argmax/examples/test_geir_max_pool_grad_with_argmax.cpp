/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include "graph.h"
#include "types.h"
#include "tensor.h"
#include "ge_api.h"
#include "nn_other.h"
#include "../op_graph/max_pool_grad_with_argmax_proto.h"

using namespace ge;

int main()
{
    // 创建计算图
    Graph graph("max_pool_grad_with_argmax_test");

    // 创建输入数据节点
    auto x = op::Data("x");
    auto grad = op::Data("grad");
    auto argmax = op::Data("argmax");

    // 设置输入描述
    TensorDesc x_desc(TensorShape({1, 64, 64, 3}), FORMAT_NHWC, DT_FLOAT16);
    TensorDesc grad_desc(TensorShape({1, 32, 32, 3}), FORMAT_NHWC, DT_FLOAT16);
    TensorDesc argmax_desc(TensorShape({1, 32, 32, 3}), FORMAT_NHWC, DT_INT32);

    x.update_input_desc_x(x_desc);
    grad.update_input_desc_x(grad_desc);
    argmax.update_input_desc_x(argmax_desc);

    graph.AddOp(x);
    graph.AddOp(grad);
    graph.AddOp(argmax);

    // 创建 MaxPoolGradWithArgmax 算子
    auto op = op::MaxPoolGradWithArgmax("max_pool_grad_with_argmax");

    // 设置输入
    op.set_input_x(x);
    op.set_input_grad(grad);
    op.set_input_argmax(argmax);

    // 设置属性
    std::vector<int64_t> ksize = {1, 2, 2, 1};
    std::vector<int64_t> strides = {1, 2, 2, 1};
    op.set_attr_ksize(ksize);
    op.set_attr_strides(strides);
    op.set_attr_padding("SAME");
    op.set_attr_data_format("NHWC");

    // 设置输出描述
    TensorDesc y_desc(TensorShape({1, 64, 64, 3}), FORMAT_NHWC, DT_FLOAT16);
    op.update_output_desc_y(y_desc);

    graph.AddOp(op);

    std::cout << "MaxPoolGradWithArgmax graph created successfully." << std::endl;

    return 0;
}