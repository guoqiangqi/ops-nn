/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef INDEX_CHECK_GEIR_V2_COMMON_H
#define INDEX_CHECK_GEIR_V2_COMMON_H

#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>
#include "array_ops.h"
#include "ge_api_v2.h"
#include "graph.h"
#include "tensor.h"
#include "types.h"
#include "../../op_graph/index_check_proto.h"

namespace IndexCheckGeirV2 {
constexpr int32_t SUCCESS = 0;
constexpr int32_t FAILED = -1;

inline std::string ShapeString(const std::vector<int64_t>& shape)
{
    std::ostringstream os;
    os << "[";
    for (size_t i = 0; i < shape.size(); ++i) {
        os << (i == 0 ? "" : ",") << shape[i];
    }
    os << "]";
    return os.str();
}

inline size_t ElementCount(const std::vector<int64_t>& shape)
{
    size_t count = 1;
    for (int64_t dim : shape) {
        count *= static_cast<size_t>(dim);
    }
    return count;
}

inline gert::Shape MakeRuntimeShape(const std::vector<int64_t>& dims)
{
    gert::Shape shape;
    for (int64_t dim : dims) {
        shape.AppendDim(dim);
    }
    return shape;
}

template <typename T>
inline gert::Tensor MakeTensor(const std::vector<int64_t>& shape, ge::DataType dtype, std::vector<T>& values)
{
    const gert::Shape runtimeShape = MakeRuntimeShape(shape);
    gert::StorageShape storageShape;
    storageShape.MutableOriginShape() = runtimeShape;
    storageShape.MutableStorageShape() = runtimeShape;
    const gert::StorageFormat storageFormat(ge::FORMAT_ND, ge::FORMAT_ND, {});
    return gert::Tensor(storageShape, storageFormat, gert::kOnHost, dtype, values.data());
}

inline ge::Graph MakeGraph(const std::string& graphName, const std::vector<int64_t>& declaredShape,
                           ge::DataType indicesDtype, size_t indicesCount)
{
    ge::Graph graph(graphName.c_str());
    auto bounds = ge::op::Data((graphName + "_bounds").c_str()).set_attr_index(0);
    const ge::TensorDesc boundsDesc(ge::Shape({static_cast<int64_t>(indicesCount)}), ge::FORMAT_ND, ge::DT_INT64);
    bounds.update_input_desc_x(boundsDesc);
    bounds.update_output_desc_y(boundsDesc);
    auto op = ge::op::IndexCheck((graphName + "_index_check").c_str());
    op.set_input_bounds(bounds);
    op.update_input_desc_bounds(boundsDesc);
    op.create_dynamic_input_indices_list(static_cast<uint32_t>(indicesCount));
    std::vector<ge::Operator> inputs = {bounds};
    for (size_t i = 0; i < indicesCount; ++i) {
        auto data = ge::op::Data((graphName + "_indices_" + std::to_string(i)).c_str())
                        .set_attr_index(static_cast<int64_t>(i + 1));
        const ge::TensorDesc desc(ge::Shape(declaredShape), ge::FORMAT_ND, indicesDtype);
        data.update_input_desc_x(desc);
        data.update_output_desc_y(desc);
        op.set_dynamic_input_indices_list(static_cast<uint32_t>(i), data);
        op.update_dynamic_input_desc_indices_list(static_cast<uint32_t>(i), desc);
        graph.AddOp(data);
        inputs.emplace_back(data);
    }
    graph.AddOp(bounds);
    graph.SetInputs(inputs).SetTargets(std::vector<ge::Operator>{op});
    return graph;
}

template <typename T>
inline bool RunOne(ge::GeSession& session, uint32_t graphId, const std::vector<int64_t>& shape, ge::DataType dtype,
                   size_t indicesCount)
{
    std::vector<int64_t> bounds(indicesCount, 1024);
    std::vector<std::vector<T>> indices(indicesCount);
    std::vector<gert::Tensor> inputs;
    inputs.reserve(indicesCount + 1);
    inputs.emplace_back(MakeTensor({static_cast<int64_t>(indicesCount)}, ge::DT_INT64, bounds));
    for (size_t i = 0; i < indicesCount; ++i) {
        indices[i].resize(ElementCount(shape));
        for (size_t j = 0; j < indices[i].size(); ++j) {
            indices[i][j] = static_cast<T>((j + i) % 1024);
        }
        inputs.emplace_back(MakeTensor(shape, dtype, indices[i]));
    }
    std::vector<gert::Tensor> outputs;
    if (session.RunGraph(graphId, inputs, outputs) != ge::SUCCESS || !outputs.empty()) {
        return false;
    }
    std::cout << "Shape, dtype and values PASSED for " << ShapeString(shape) << std::endl;
    return true;
}

template <typename T>
inline bool RunScenario(const std::string& scenario, uint32_t graphId, const std::vector<int64_t>& declaredShape,
                        const std::vector<std::vector<int64_t>>& shapes, ge::DataType dtype)
{
    constexpr size_t indicesCount = 2;
    std::cout << "Scenario " << scenario << ", declared shape " << ShapeString(declaredShape) << std::endl;
    const std::map<ge::AscendString, ge::AscendString> sessionOptions;
    ge::GeSession session(sessionOptions);
    ge::Graph graph = MakeGraph("index_check_" + scenario, declaredShape, dtype, indicesCount);
    const std::map<ge::AscendString, ge::AscendString> options = {
        {"ge.exec.dynamicGraphExecuteMode", "dynamic_execute"}};
    if (session.AddGraph(graphId, graph, options) != ge::SUCCESS) {
        return false;
    }
    size_t passed = 0;
    for (const auto& shape : shapes) {
        std::cout << "Run concrete shape " << ShapeString(shape) << std::endl;
        passed += RunOne<T>(session, graphId, shape, dtype, indicesCount) ? 1U : 0U;
    }
    std::cout << "Scenario " << scenario << " summary: " << passed << "/" << shapes.size() << " passed" << std::endl;
    return passed == shapes.size();
}
} // namespace IndexCheckGeirV2
#endif // INDEX_CHECK_GEIR_V2_COMMON_H
