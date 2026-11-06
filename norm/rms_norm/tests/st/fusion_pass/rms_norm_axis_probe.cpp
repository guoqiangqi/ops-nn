/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include "ge/ge_api.h"
#include "graph/compute_graph.h"
#include "graph/utils/node_adapter.h"
#include "slice/data_slice_helper.h"
#include "register/infer_axis_slice_registry.h"

namespace {
using Dims = std::vector<int64_t>;
using Slice = std::vector<Dims>;
size_t checks = 0;

void Require(bool value, const char* message)
{
    ++checks;
    if (!value) {
        throw std::runtime_error(message);
    }
}

ge::TensorDesc Desc(const Dims& shape, ge::DataType type = ge::DT_FLOAT)
{
    ge::TensorDesc desc(ge::Shape(shape), ge::FORMAT_ND, type);
    desc.SetOriginShape(ge::Shape(shape));
    desc.SetOriginFormat(ge::FORMAT_ND);
    return desc;
}

ge::OpDescPtr Make(const Dims& x, const Dims& gamma, ge::DataType type = ge::DT_FLOAT)
{
    auto proxy = ge::OperatorFactory::CreateOperator("rms_axis", "RmsNorm");
    auto reduced = x;
    if (gamma.size() <= x.size()) {
        std::fill(reduced.end() - gamma.size(), reduced.end(), 1);
    }
    Require(proxy.UpdateInputDesc("x", Desc(x, type)) == ge::GRAPH_SUCCESS, "update x");
    Require(proxy.UpdateInputDesc("gamma", Desc(gamma, type)) == ge::GRAPH_SUCCESS, "update gamma");
    Require(proxy.UpdateOutputDesc("y", Desc(x, type)) == ge::GRAPH_SUCCESS, "update y");
    Require(proxy.UpdateOutputDesc("rstd", Desc(reduced)) == ge::GRAPH_SUCCESS, "update rstd");
    return ge::OpDescUtils::GetOpDescFromOperator(proxy);
}

void CheckAxes(const std::vector<ge::AxisTypeInfo>& axes, size_t prefix)
{
    Require(axes.size() == prefix, "only prefix axes are splittable");
    for (size_t i = 0; i < prefix; ++i) {
        const auto axis = static_cast<int64_t>(i);
        Require(axes[i].GetAxisType() == ge::AxisType::ELEMENTWISE, "Elementwise axis");
        Require(axes[i].GetRelateInputs() == std::vector<ge::CutInfo>{{0, {axis}}}, "gamma must not be sliced");
        Require(axes[i].GetRelateOutputs() == std::vector<ge::CutInfo>{{0, {axis}}, {1, {axis}}}, "y/rstd association");
    }
}

void CheckSlice(const Dims& x, const Dims& gamma, const ge::AxisTypeInfo& axis, const Slice& output)
{
    auto op = Make(x, gamma);
    auto proxy = ge::OpDescUtils::CreateOperatorFromOpDesc(op);
    auto callback = ge::OperatorFactoryImpl::GetInferAxisSliceFunc("RmsNorm");
    Require(static_cast<bool>(callback), "GE slice callback registered");
    ge::DataSliceInfo actual;
    Require(callback(proxy, axis, {output, output}, actual) == ge::GRAPH_SUCCESS, "registered slice callback");
    Require(actual == ge::DataSliceInfo{output}, "only selected x axis sliced; gamma excluded");
}

// Let the SDK itself read/write tensor attributes: private AttrHolder layouts
// may differ from source headers even when the public registration ABI matches.
bool captureSlice = false;
Slice seedSlice;
ge::DataSliceInfo capturedSlice;

ge::graphStatus FixtureSlice(ge::Operator&, const ge::AxisTypeInfo&, const ge::DataSliceInfo& outputs,
                             ge::DataSliceInfo& inputs)
{
    if (captureSlice) {
        capturedSlice = outputs;
    } else {
        inputs = {seedSlice};
    }
    return ge::GRAPH_SUCCESS;
}

void CheckConsumerPropagation()
{
    Require(!ge::OperatorFactoryImpl::GetInferAxisSliceFunc("Identity"), "fixture must not override a registered rule");
    ge::InferAxisSliceFuncRegister fixture("Identity", FixtureSlice);
    auto identity = ge::OperatorFactory::CreateOperator("slice_fixture", "Identity");
    auto helper = ge::OpDescUtils::GetOpDescFromOperator(identity);
    for (bool davinci : {false, true}) {
        for (int64_t index : {0, 1}) {
            auto op = Make({2, 4, 16}, {16});
            ge::Graph graph("slice_consumer");
            auto node = ge::NodeAdapter::GNode2Node(graph.AddNodeByOp(ge::OpDescUtils::CreateOperatorFromOpDesc(op)));
            std::vector<ge::AxisTypeInfo> axes;
            Require((davinci ? ge::DataSliceHelper::GetDavinciSliceInfo(node, axes) :
                               ge::DataSliceHelper::GetSliceInfo(op, axes)) == ge::SUCCESS,
                    "query consumer axes");
            ge::AxisTypeInfo helperAxis;
            helperAxis.SetAxisType(ge::AxisType::ELEMENTWISE);
            helperAxis.SetRelateInputs({{0, {index}}});
            helperAxis.SetRelateOutputs({{0, {index}}});
            seedSlice = Slice(3);
            seedSlice[index] = {0, 1};
            captureSlice = false;
            for (uint32_t output = 0; output < 2; ++output) {
                Require(helper->UpdateInputDesc(0, op->GetOutputDesc(output)) == ge::GRAPH_SUCCESS, "seed descriptor");
                Require(helper->UpdateOutputDesc(0, op->GetOutputDesc(output)) == ge::GRAPH_SUCCESS, "seed output");
                Require(ge::DataSliceHelper::InferAxisSlice(helper, helperAxis) == ge::SUCCESS,
                        "SDK seeds output slice");
                Require(op->UpdateOutputDesc(output, helper->GetInputDesc(0)) == ge::GRAPH_SUCCESS,
                        "copy seeded descriptor");
            }
            Require((davinci ? ge::DataSliceHelper::InferDavinciAxisSlice(op, axes[index]) :
                               ge::DataSliceHelper::InferAxisSlice(op, axes[index])) == ge::SUCCESS,
                    "GE consumer propagates RmsNorm slice");
            captureSlice = true;
            for (uint32_t input = 0; input < 2; ++input) {
                Require(helper->UpdateOutputDesc(0, op->GetInputDesc(input)) == ge::GRAPH_SUCCESS,
                        "read propagated descriptor");
                capturedSlice.clear();
                Require(ge::DataSliceHelper::InferAxisSlice(helper, helperAxis) == ge::SUCCESS,
                        "SDK reads propagated slice");
                Require(capturedSlice == ge::DataSliceInfo{input == 0 ? seedSlice : Slice{}},
                        "x receives the selected range and gamma remains unsliced");
            }
        }
    }
}

void Positive()
{
    for (size_t rank = 1; rank <= 8; ++rank) {
        for (size_t tail = 1; tail <= rank; ++tail) {
            Dims x(rank, 4);
            x.back() = 7;
            const Dims gamma(x.end() - tail, x.end());
            const size_t prefix = rank - tail;
            for (auto type : {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16}) {
                auto op = Make(x, gamma, type);
                std::vector<ge::AxisTypeInfo> axes;
                Require(ge::DataSliceHelper::GetSliceInfo(op, axes) == ge::SUCCESS, "OpDesc consumer registration");
                CheckAxes(axes, prefix);
                ge::Graph graph("axis_graph");
                auto gnode = graph.AddNodeByOp(ge::OpDescUtils::CreateOperatorFromOpDesc(op));
                auto node = ge::NodeAdapter::GNode2Node(gnode);
                Require(node != nullptr, "node");
                axes.clear();
                Require(ge::DataSliceHelper::GetSliceInfo(node, axes) == ge::SUCCESS, "Node consumer registration");
                CheckAxes(axes, prefix);
                axes.clear();
                Require(ge::DataSliceHelper::GetDavinciSliceInfo(node, axes) == ge::SUCCESS,
                        "format adapter registration");
                CheckAxes(axes, prefix);
                if (type != ge::DT_FLOAT) {
                    continue;
                }
                for (size_t i = 0; i < prefix; ++i) {
                    Slice slice(rank);
                    slice[i] = {0, 1, 2, 3};
                    // Query plain axes separately: the adapter owns its original-axis backup fields.
                    axes.clear();
                    Require(ge::DataSliceHelper::GetSliceInfo(op, axes) == ge::SUCCESS, "plain axes");
                    CheckSlice(x, gamma, axes[i], slice);
                }
            }
        }
    }
}

void Negative()
{
    for (const auto& shapes : std::vector<std::pair<Dims, Dims>>{{{}, {}},
                                                                 {{2, 4, 16}, {}},
                                                                 {{2, 4, 16}, {2, 16}},
                                                                 {{2, 4, 16}, {1, 2, 4, 16}},
                                                                 {{-2}, {16}},
                                                                 {{-1, 16}, {16}},
                                                                 {{2, 0, 16}, {16}},
                                                                 {Dims(9, 2), {2}}}) {
        auto op = Make(shapes.first, shapes.second);
        std::vector<ge::AxisTypeInfo> axes;
        Require(ge::DataSliceHelper::GetSliceInfo(op, axes) != ge::SUCCESS, "invalid shape rejected");
        Require(axes.empty(), "no partial axes on failure");
    }
    for (int invalid = 0; invalid < 4; ++invalid) {
        auto op = Make({2, 4, 16}, {16});
        auto proxy = ge::OpDescUtils::CreateOperatorFromOpDesc(op);
        if (invalid == 0) {
            auto desc = Desc({2, 4, 16});
            desc.SetFormat(ge::FORMAT_NCHW);
            proxy.UpdateInputDesc("x", desc);
        } else if (invalid == 1) {
            proxy.UpdateOutputDesc("y", Desc({2, 4, 8}));
        } else if (invalid == 2) {
            proxy.UpdateOutputDesc("rstd", Desc({2, 1, 1}));
        } else {
            proxy.UpdateInputDesc("x", Desc({2, 4, 16}, ge::DT_INT32));
        }
        std::vector<ge::AxisTypeInfo> axes;
        Require(ge::DataSliceHelper::GetSliceInfo(op, axes) != ge::SUCCESS, "invalid descriptor rejected");
    }
    auto valid = Make({2, 4, 16}, {16});
    std::vector<ge::AxisTypeInfo> axes;
    Require(ge::DataSliceHelper::GetSliceInfo(valid, axes) == ge::SUCCESS, "negative fixture");
    for (int invalid = 0; invalid < 10; ++invalid) {
        auto op = Make({2, 4, 16}, {16});
        auto axis = axes[0];
        Slice y{{0, 1}, {}, {}};
        Slice rstd = y;
        switch (invalid) {
            case 0:
                y[0] = {-1, 1};
                break;
            case 1:
                y[0] = {0, 2};
                break;
            case 2:
                y[0] = {1, 0};
                break;
            case 3:
                y[0] = {0};
                break;
            case 4:
                y[0].clear();
                break;
            case 5:
                y[2] = {0, 7};
                break;
            case 6:
                y.pop_back();
                break;
            case 7:
                rstd[0] = {0, 0};
                break;
            case 8:
                axis.SetRelateInputs({{0, {2}}});
                axis.SetRelateOutputs({{0, {2}}, {1, {2}}});
                y = {{}, {}, {0, 0}};
                break;
            default:
                axis.SetRelateInputs({{1, {0}}});
                break;
        }
        if (invalid != 7) {
            rstd = y;
        }
        auto proxy = ge::OpDescUtils::CreateOperatorFromOpDesc(op);
        auto callback = ge::OperatorFactoryImpl::GetInferAxisSliceFunc("RmsNorm");
        Require(static_cast<bool>(callback), "negative callback registered");
        ge::DataSliceInfo input;
        Require(callback(proxy, axis, {y, rstd}, input) != ge::GRAPH_SUCCESS, "invalid slice rejected");
        Require(input.empty(), "failed propagation leaves inputs untouched");
    }
}
} // namespace

int main()
{
    const char* soc = std::getenv("RMSNORM_TEST_SOC");
    if (soc == nullptr ||
        ge::GEInitialize({{ge::AscendString("ge.socVersion"), ge::AscendString(soc)}}) != ge::SUCCESS) {
        return 2;
    }
    int result = 0;
    try {
        Positive();
        Negative();
        CheckConsumerPropagation();
        std::cout << "RMSNORM AXIS PASSED checks=" << checks << '\n';
    } catch (const std::exception& error) {
        std::cerr << "RMSNORM AXIS FAILED check=" << checks << " reason=" << error.what() << '\n';
        result = 1;
    }
    return ge::GEFinalize() == ge::SUCCESS ? result : 3;
}
