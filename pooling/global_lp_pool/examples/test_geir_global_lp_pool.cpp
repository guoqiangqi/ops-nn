/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 *
 * @brief GlobalLpPool GEIR test — graph IR pipeline verification.
 *
 * This test verifies the GlobalLpPool operator through the GEIR (Graph Engine IR)
 * pipeline since it does not have an ACLNN API interface. It builds a minimal
 * Data → GlobalLpPool → NetOutput graph, sets input data, and runs inference.
 *
 * Build: g++ -std=c++17 -O2 test_geir_global_lp_pool.cpp
 *        -I${ASCEND_HOME_PATH}/include -I${ASCEND_HOME_PATH}/include/exe_graph
 *        -L${ASCEND_HOME_PATH}/lib64 -lge_runner -lge_common -lgraph -lascendcl
 *        -Wl,-rpath,${ASCEND_HOME_PATH}/lib64
 *        -o /tmp/glp_geir_test
 * Run:   /tmp/glp_geir_test
 */

#include <iostream>
#include <fstream>
#include <string.h>
#include <stdint.h>
#include <vector>
#include <string>
#include <map>
#include <cmath>
#include "assert.h"

#include "graph.h"
#include "types.h"
#include "tensor.h"
#include "ge_error_codes.h"
#include "ge_api_types.h"
#include "ge_api.h"
#include "array_ops.h"
#include "ge_ir_build.h"

#include "../op_graph/global_lp_pool_proto.h"

#define FAILED -1
#define SUCCESS 0

using namespace ge;
using std::map;
using std::string;
using std::vector;

// ─── Generate random float data ────────────────────────────────────────────
static int GenRandomDataFloat32(const vector<int64_t>& shape, Tensor& tensor,
                                const TensorDesc& desc, float low, float high)
{
    int64_t size = 1;
    for (auto d : shape) size *= d;
    vector<float> data(size);
    for (int64_t i = 0; i < size; ++i) {
        data[i] = low + static_cast<float>(rand()) / RAND_MAX * (high - low);
    }
    tensor.SetTensorDesc(desc);
    tensor.SetData(reinterpret_cast<uint8_t*>(data.data()), size * sizeof(float));
    return SUCCESS;
}

// ─── Golden: Lp norm ───────────────────────────────────────────────────────
static float ComputeLpNorm(const vector<float>& input, float p)
{
    double sum = 0.0;
    for (auto v : input) {
        sum += std::pow(std::abs(static_cast<double>(v)), static_cast<double>(p));
    }
    return static_cast<float>(std::pow(sum, 1.0 / static_cast<double>(p)));
}

// ─── Main ──────────────────────────────────────────────────────────────────
int main()
{
    printf("[GEIR] GlobalLpPool graph IR test\n");

    // ── Test configs: (N, C, H, W, p) ──
    struct TestCase {
        vector<int64_t> shape;
        float p;
    };
    vector<TestCase> cases = {
        {{1, 64, 32, 32}, 2.0f},
        {{1, 3, 224, 224}, 2.0f},
        {{1, 256, 14, 14}, 1.0f},
        {{2, 128, 7, 7}, 3.0f},
        {{1, 512, 7, 7}, 2.0f},
    };

    for (size_t ci = 0; ci < cases.size(); ci++) {
        const auto& tc = cases[ci];
        const auto& shape = tc.shape;
        float p = tc.p;

        int64_t N = shape[0], C = shape[1];
        int64_t H = shape[2], W = shape[3];
        int64_t spatial = H * W;

        printf("\n--- Case %zu: shape=(%ld,%ld,%ld,%ld) p=%.1f ---\n",
               ci, N, C, H, W, p);

        // ── 1. Create graph ──
        Graph graph("GlobalLpPool_Test");

        // Input placeholder
        auto inputData = op::Data("input");
        vector<int64_t> inputShape = {N, C, H, W};
        TensorDesc inputDesc(Shape(inputShape), FORMAT_NCHW, DT_FLOAT);
        inputDesc.SetPlacement(kPlacementHost);
        inputDesc.SetFormat(FORMAT_NCHW);
        inputData.update_input_desc_x(inputDesc);
        inputData.update_output_desc_y(inputDesc);
        graph.AddOp(inputData);

        // GlobalLpPool op
        auto glp = op::GlobalLpPool("global_lp_pool");
        glp.set_attr_p(p);
        glp.set_input_x(inputData);
        glp.update_input_desc_x(inputDesc);

        vector<int64_t> outputShape = {N, C, 1, 1};
        TensorDesc outputDesc(Shape(outputShape), FORMAT_NCHW, DT_FLOAT);
        outputDesc.SetPlacement(kPlacementHost);
        outputDesc.SetFormat(FORMAT_NCHW);
        glp.update_output_desc_y(outputDesc);
        graph.AddOp(glp);

        // NetOutput
        auto netOutput = op::NetOutput("output");
        netOutput.set_input(glp, "y");
        netOutput.update_input_desc_x(outputDesc);
        graph.AddOp(netOutput);

        printf("  Graph built: %zu nodes\n", graph.GetAllNodes().size());

        // ── 2. Set input data ──
        int64_t inputSize = N * C * spatial;
        vector<float> inputDataVec(inputSize);
        vector<Tensor> inputs;
        {
            Tensor inputTensor;
            inputTensor.SetTensorDesc(inputDesc);
            for (int64_t i = 0; i < inputSize; ++i) {
                inputDataVec[i] = -10.0f + static_cast<float>(rand()) / RAND_MAX * 20.0f;
            }
            inputTensor.SetData(reinterpret_cast<uint8_t*>(inputDataVec.data()),
                               inputSize * sizeof(float));
            inputs.push_back(inputTensor);
        }
        printf("  Input data: %ld elements, range [-10, 10]\n", inputSize);

        // ── 3. Build and run ──
        auto irModel = BuildIRModel(graph, inputs);
        if (irModel == nullptr) {
            printf("  FAIL: BuildIRModel returned null\n");
            continue;
        }

        vector<Tensor> outputs;
        auto ret = irModel->Infer(outputs);
        if (ret != SUCCESS || outputs.empty()) {
            printf("  FAIL: Infer failed (ret=%d)\n", ret);
            continue;
        }
        printf("  Inference OK: %zu output tensors\n", outputs.size());

        // ── 4. Compare with golden ──
        const auto& outTensor = outputs[0];
        const float* outData = reinterpret_cast<const float*>(outTensor.GetData());
        int64_t outSize = N * C;

        vector<float> golden(outSize);
        for (int64_t n = 0; n < N; n++) {
            for (int64_t c = 0; c < C; c++) {
                // Extract spatial data for this (n, c)
                vector<float> spatialData(spatial);
                for (int64_t s = 0; s < spatial; s++) {
                    int64_t idx = n * C * spatial + c * spatial + s;
                    spatialData[s] = inputDataVec[idx];
                }
                golden[n * C + c] = ComputeLpNorm(spatialData, p);
            }
        }

        int mismatches = 0;
        float maxRelErr = 0.0f;
        for (int64_t i = 0; i < outSize; i++) {
            float expected = golden[i];
            float actual = outData[i];
            float absErr = std::abs(actual - expected);
            float relErr = (std::abs(expected) > 1e-6f) ? absErr / std::abs(expected) : absErr;
            if (relErr > maxRelErr) maxRelErr = relErr;
            if (relErr > 1e-4f) {
                if (mismatches < 5) {
                    printf("  Mismatch[%ld]: expected=%.6f actual=%.6f relErr=%.2e\n",
                           i, expected, actual, relErr);
                }
                mismatches++;
            }
        }

        if (mismatches == 0) {
            printf("  ✅ PASS: all %ld outputs match (maxRelErr=%.2e)\n", outSize, maxRelErr);
        } else {
            printf("  ❌ FAIL: %d/%ld mismatches (maxRelErr=%.2e)\n",
                   mismatches, outSize, maxRelErr);
        }
    }

    printf("\n[GEIR] Test complete\n");
    return SUCCESS;
}
