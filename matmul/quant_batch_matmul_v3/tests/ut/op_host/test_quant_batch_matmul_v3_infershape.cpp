/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <algorithm>
#include <cctype>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <vector>

#include "ut_op_common.h"
#include "infershape_test_util.h"
#include "test_cube_util.h"
#include "runtime/infer_shape_range_context.h"
#include "kernel_run_context_facker.h"
#include "log/log.h"

namespace ge {
namespace {

struct QuantBatchMatmulV3InferShapeParam {
    std::string caseName;
    size_t inputNum = 0UL;
    gert::Shape x1;
    gert::Shape x2;
    gert::Shape scale;
    gert::Shape offset;
    gert::Shape bias;
    ge::DataType dtype = ge::DT_FLOAT16;
    bool transposeX1 = false;
    bool transposeX2 = false;
    graphStatus expectStatus = ge::GRAPH_SUCCESS;
    gert::Shape expectOutput;
};

static std::string Trim(const std::string &input)
{
    const auto first = std::find_if_not(input.begin(), input.end(), [](unsigned char ch) {
        return std::isspace(ch) != 0;
    });
    if (first == input.end()) {
        return "";
    }
    const auto last = std::find_if_not(input.rbegin(), input.rend(), [](unsigned char ch) {
        return std::isspace(ch) != 0;
    }).base();
    return std::string(first, last);
}

static void SplitByDelimiter(const std::string &input, char delimiter, std::vector<std::string> &output)
{
    output.clear();
    size_t currPos = 0UL;
    size_t nextPos = input.find(delimiter, currPos);
    while (nextPos != std::string::npos) {
        output.emplace_back(input.substr(currPos, nextPos - currPos));
        currPos = nextPos + 1UL;
        nextPos = input.find(delimiter, currPos);
    }
    output.emplace_back(input.substr(currPos));
}

static bool ParseBool(const std::string &value)
{
    const std::string trimmed = Trim(value);
    std::string lowered(trimmed.size(), '\0');
    std::transform(trimmed.begin(), trimmed.end(), lowered.begin(), [](unsigned char ch) {
        return static_cast<char>(std::tolower(ch));
    });
    return lowered == "true" || lowered == "1";
}

static gert::Shape ParseShape(const std::string &value)
{
    gert::Shape shape;
    std::istringstream stream(Trim(value));
    int64_t dim = 0;
    while (stream >> dim) {
        shape.AppendDim(dim);
    }
    return shape;
}

static ge::DataType ParseDtype(const std::string &value)
{
    static const std::map<std::string, ge::DataType> kDtypeMap = {
        {"FLOAT16", ge::DT_FLOAT16},
        {"FLOAT", ge::DT_FLOAT},
        {"BF16", ge::DT_BF16},
        {"INT8", ge::DT_INT8},
        {"INT4", ge::DT_INT4},
        {"INT32", ge::DT_INT32},
        {"INT64", ge::DT_INT64},
    };
    const auto dtypeStr = Trim(value);
    const auto it = kDtypeMap.find(dtypeStr);
    if (it != kDtypeMap.end()) {
        return it->second;
    }
    return ge::DT_FLOAT16;
}

static graphStatus ParseGraphStatus(const std::string &value)
{
    const std::string lowered = [&value]() {
        std::string ret = Trim(value);
        std::transform(ret.begin(), ret.end(), ret.begin(), [](unsigned char ch) {
            return static_cast<char>(std::tolower(ch));
        });
        return ret;
    }();
    if (lowered == "graph_failed" || lowered == "failed" || lowered == "0") {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

static std::vector<QuantBatchMatmulV3InferShapeParam> GetParams()
{
    std::vector<QuantBatchMatmulV3InferShapeParam> params;
    std::string rootPath(GetExeDirPath() + "../../../../");
    std::string casePath(rootPath +
                         "matmul/quant_batch_matmul_v3/tests/ut/op_host/test_quant_batch_matmul_v3_infershape.csv");
    std::ifstream csvData(casePath, std::ios::in);
    if (!csvData.is_open()) {
        std::cout << "cannot open case file " << casePath << ", maybe not exist" << std::endl;
        return params;
    }

    std::string line;
    bool skipHeader = true;
    while (std::getline(csvData, line)) {
        if (Trim(line).empty()) {
            continue;
        }
        if (skipHeader) {
            skipHeader = false;
            continue;
        }
        std::vector<std::string> cols;
        SplitByDelimiter(line, ',', cols);
        if (cols.size() < 12UL) {
            continue;
        }

        QuantBatchMatmulV3InferShapeParam param;
        size_t idx = 0UL;
        param.caseName = Trim(cols[idx++]);
        param.inputNum = static_cast<size_t>(std::stoll(Trim(cols[idx++])));
        param.x1 = ParseShape(cols[idx++]);
        param.x2 = ParseShape(cols[idx++]);
        param.scale = ParseShape(cols[idx++]);
        param.offset = ParseShape(cols[idx++]);
        param.bias = ParseShape(cols[idx++]);
        param.dtype = ParseDtype(cols[idx++]);
        param.transposeX1 = ParseBool(cols[idx++]);
        param.transposeX2 = ParseBool(cols[idx++]);
        param.expectStatus = ParseGraphStatus(cols[idx++]);
        param.expectOutput = ParseShape(cols[idx++]);
        params.push_back(param);
    }

    return params;
}

class TestQuantBatchMatmulV3InferShape : public testing::TestWithParam<QuantBatchMatmulV3InferShapeParam> {
protected:
    static void SetUpTestCase()
    {
        std::cout << "TestQuantBatchMatmulV3InferShape CSV Test SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "TestQuantBatchMatmulV3InferShape CSV Test TearDown" << std::endl;
    }
};

TEST_P(TestQuantBatchMatmulV3InferShape, InferShapeFromCsv)
{
    const auto &param = GetParam();
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("QuantBatchMatmulV3"), nullptr);
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("QuantBatchMatmulV3")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::Shape x1 = param.x1;
    gert::Shape x2 = param.x2;
    gert::Shape scale = param.scale;
    gert::Shape offset = param.offset;
    gert::Shape bias = param.bias;
    gert::Shape outputShape;
    std::vector<gert::Shape *> inputShapes = {&x1, &x2};
    if (param.inputNum >= 3UL) {
        inputShapes.push_back(&scale);
    }
    if (param.inputNum >= 4UL) {
        inputShapes.push_back(&offset);
    }
    if (param.inputNum >= 5UL) {
        inputShapes.push_back(&bias);
    }
    ASSERT_EQ(inputShapes.size(), param.inputNum);

    std::vector<uint32_t> irInstanceNum(param.inputNum, 1U);
    int64_t dtype = static_cast<int64_t>(param.dtype);
    auto contextHolder = gert::InferShapeContextFaker()
        .NodeIoNum(param.inputNum, 1)
        .IrInstanceNum(irInstanceNum)
        .InputShapes(inputShapes)
        .OutputShapes({&outputShape})
        .NodeAttrs({{"dtype", Ops::NN::AnyValue::CreateFrom<int64_t>(dtype)},
                    {"transpose_x1", Ops::NN::AnyValue::CreateFrom<bool>(param.transposeX1)},
                    {"transpose_x2", Ops::NN::AnyValue::CreateFrom<bool>(param.transposeX2)}})
        .Build();

    auto ret = inferShapeFunc(contextHolder.GetContext<gert::InferShapeContext>());
    ASSERT_EQ(ret, param.expectStatus) << "caseName=" << param.caseName;
    if (ret == ge::GRAPH_SUCCESS) {
        auto output = contextHolder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
        ASSERT_EQ(Ops::Base::ToString(*output), Ops::Base::ToString(param.expectOutput))
            << "caseName=" << param.caseName;
    }
}

INSTANTIATE_TEST_CASE_P(QuantBatchMatmulV3InferShapeCsv, TestQuantBatchMatmulV3InferShape,
                        testing::ValuesIn(GetParams()));

}  // namespace
}  // namespace ge