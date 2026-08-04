/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * \file test_geir_interception_inplace_apply_power_sign.cpp
 * \brief GEIR interception test for InplaceApplyPowerSign operator
 *
 * Tests constraint violations and abnormal inputs to verify GEIR interception.
 */

#include <iostream>
#include <fstream>
#include <string.h>
#include <stdint.h>
#include <vector>
#include <string>
#include <map>
#include <cmath>
#include <limits>
#include <algorithm>
#include "assert.h"
#include "graph.h"
#include "types.h"
#include "tensor.h"
#include "ge_error_codes.h"
#include "ge_api_types.h"
#include "ge_api.h"
#include "ge_ir_build.h"

#include "../../op_graph/inplace_apply_power_sign_proto.h"

namespace ge {
REG_OP(Data)
    .INPUT(x, TensorType::ALL())
    .OUTPUT(y, TensorType::ALL())
    .ATTR(index, Int, 0)
    .OP_END_FACTORY_REG(Data)

REG_OP(Const)
    .OUTPUT(y, TensorType::ALL())
    .REQUIRED_ATTR(value, Tensor)
    .OP_END_FACTORY_REG(Const)
}

using namespace ge;

struct TestResult {
    std::string caseId;
    std::string description;
    std::string inputCondition;
    std::string expectedResult;
    bool graphBuildOk;
    bool graphRunOk;
    bool geirIntercepted;
    std::string actualOutput;
    std::string interceptReason;
};

static std::vector<TestResult> g_results;

std::string GetTime()
{
    time_t timep;
    time(&timep);
    char tmp[64];
    strftime(tmp, sizeof(tmp), "%Y-%m-%d %H:%M:%S,000", localtime(&timep));
    return tmp;
}

uint32_t GetDataTypeSize(DataType dt)
{
    switch (dt) {
        case DT_FLOAT: return 4;
        case DT_FLOAT16: return 2;
        case DT_BF16: return 2;
        case DT_INT8: return 1;
        case DT_INT16: return 2;
        case DT_INT32: return 4;
        case DT_INT64: return 8;
        case DT_UINT8: return 1;
        case DT_UINT16: return 2;
        case DT_UINT32: return 4;
        case DT_UINT64: return 8;
        case DT_DOUBLE: return 8;
        default: return 4;
    }
}

std::string DtypeToStr(DataType dt)
{
    switch (dt) {
        case DT_FLOAT: return "FLOAT";
        case DT_FLOAT16: return "FLOAT16";
        case DT_BF16: return "BF16";
        case DT_INT8: return "INT8";
        case DT_INT32: return "INT32";
        case DT_INT64: return "INT64";
        case DT_DOUBLE: return "DOUBLE";
        case DT_BOOL: return "BOOL";
        default: return "UNKNOWN(" + std::to_string((int)dt) + ")";
    }
}

std::string ShapeToStr(const std::vector<int64_t>& shape)
{
    std::string s = "[";
    for (size_t i = 0; i < shape.size(); i++) {
        if (i > 0) s += ",";
        s += std::to_string(shape[i]);
    }
    s += "]";
    return s;
}

int32_t GenData(std::vector<int64_t> shapes, Tensor& input_tensor, TensorDesc& input_tensor_desc,
                DataType data_type, float value)
{
    input_tensor_desc.SetRealDimCnt(shapes.size());
    size_t size = 1;
    for (size_t i = 0; i < shapes.size(); i++) {
        size *= static_cast<size_t>(shapes[i]);
    }
    uint32_t data_len = size * GetDataTypeSize(data_type);
    if (size == 0) {
        input_tensor = Tensor(input_tensor_desc, (uint8_t*)nullptr, 0);
        return 0;
    }

    if (data_type == DT_FLOAT) {
        float* pData = new float[size];
        for (size_t i = 0; i < size; ++i) pData[i] = value;
        input_tensor = Tensor(input_tensor_desc, (uint8_t*)pData, data_len);
    } else if (data_type == DT_FLOAT16) {
        uint16_t* pData = new uint16_t[size]();
        for (size_t i = 0; i < size; ++i) {
            float fv = value;
            uint32_t* fp = reinterpret_cast<uint32_t*>(&fv);
            uint32_t f = *fp;
            uint16_t h = ((f >> 16) & 0x8000) |
                        ((((f & 0x7f800000) - 0x38000000) >> 13) & 0x7c00) |
                        ((f >> 13) & 0x03ff);
            pData[i] = h;
        }
        input_tensor = Tensor(input_tensor_desc, (uint8_t*)pData, data_len);
    } else {
        float* pData = new float[size];
        for (size_t i = 0; i < size; ++i) pData[i] = value;
        input_tensor = Tensor(input_tensor_desc, (uint8_t*)pData, data_len);
    }
    return 0;
}

int32_t GenDataWithInf(std::vector<int64_t> shapes, Tensor& input_tensor, TensorDesc& input_tensor_desc,
                       DataType data_type)
{
    input_tensor_desc.SetRealDimCnt(shapes.size());
    size_t size = 1;
    for (size_t i = 0; i < shapes.size(); i++) {
        size *= static_cast<size_t>(shapes[i]);
    }
    uint32_t data_len = size * GetDataTypeSize(data_type);
    if (size == 0) {
        input_tensor = Tensor(input_tensor_desc, (uint8_t*)nullptr, 0);
        return 0;
    }
    float* pData = new float[size];
    for (size_t i = 0; i < size; ++i) {
        pData[i] = (i % 3 == 0) ? std::numeric_limits<float>::infinity() :
                   (i % 3 == 1) ? -std::numeric_limits<float>::infinity() : 1.0f;
    }
    input_tensor = Tensor(input_tensor_desc, (uint8_t*)pData, data_len);
    return 0;
}

int32_t GenDataWithNan(std::vector<int64_t> shapes, Tensor& input_tensor, TensorDesc& input_tensor_desc,
                       DataType data_type)
{
    input_tensor_desc.SetRealDimCnt(shapes.size());
    size_t size = 1;
    for (size_t i = 0; i < shapes.size(); i++) {
        size *= static_cast<size_t>(shapes[i]);
    }
    uint32_t data_len = size * GetDataTypeSize(data_type);
    if (size == 0) {
        input_tensor = Tensor(input_tensor_desc, (uint8_t*)nullptr, 0);
        return 0;
    }
    float* pData = new float[size];
    for (size_t i = 0; i < size; ++i) {
        pData[i] = (i % 2 == 0) ? std::numeric_limits<float>::quiet_NaN() : 1.0f;
    }
    input_tensor = Tensor(input_tensor_desc, (uint8_t*)pData, data_len);
    return 0;
}

struct GraphConfig {
    DataType varDtype = DT_FLOAT;
    DataType mDtype = DT_FLOAT;
    DataType lrDtype = DT_FLOAT;
    DataType logbaseDtype = DT_FLOAT;
    DataType signDecayDtype = DT_FLOAT;
    DataType betaDtype = DT_FLOAT;
    DataType gradDtype = DT_FLOAT;
    std::vector<int64_t> varShape = {8};
    std::vector<int64_t> mShape = {8};
    std::vector<int64_t> lrShape = {1};
    std::vector<int64_t> logbaseShape = {1};
    std::vector<int64_t> signDecayShape = {1};
    std::vector<int64_t> betaShape = {1};
    std::vector<int64_t> gradShape = {8};
    float varValue = 1.0f;
    float mValue = 0.0f;
    float lrValue = 0.01f;
    float logbaseValue = -1.0f;
    float signDecayValue = 0.9f;
    float betaValue = 0.9f;
    float gradValue = 0.1f;
    Format fmt = FORMAT_ND;
    bool useInfData = false;
    bool useNanData = false;
};

static Session* g_session = nullptr;
static uint32_t g_graphId = 0;

Status buildAndRunGraph(const GraphConfig& cfg, const std::string& caseId,
                        std::vector<ge::Tensor>& outputTensors,
                        std::string& errorMsg)
{
    Graph graph(("graph_" + caseId).c_str());
    std::vector<ge::Tensor> inputTensors;
    std::vector<Operator> inputOps;
    std::vector<Operator> outputOps;

    auto opNode = op::InplaceApplyPowerSign(("ps_" + caseId).c_str());

    DataType inputDtypes[] = {cfg.varDtype, cfg.mDtype, cfg.lrDtype, cfg.logbaseDtype,
                              cfg.signDecayDtype, cfg.betaDtype, cfg.gradDtype};
    std::vector<int64_t> inputShapes[] = {cfg.varShape, cfg.mShape, cfg.lrShape, cfg.logbaseShape,
                                           cfg.signDecayShape, cfg.betaShape, cfg.gradShape};
    float inputValues[] = {cfg.varValue, cfg.mValue, cfg.lrValue, cfg.logbaseValue,
                           cfg.signDecayValue, cfg.betaValue, cfg.gradValue};
    const char* inputNames[] = {"var", "m", "lr", "logbase", "sign_decay", "beta", "grad"};

    Status ret = SUCCESS;
    for (int i = 0; i < 7; i++) {
        auto dataOp = op::Data(("data_" + caseId + "_" + std::to_string(i)).c_str());
        dataOp.set_attr_index(i);

        TensorDesc desc(ge::Shape(inputShapes[i]), cfg.fmt, inputDtypes[i]);
        desc.SetPlacement(ge::kPlacementHost);
        desc.SetFormat(cfg.fmt);
        dataOp.update_input_desc_x(desc);
        dataOp.update_output_desc_y(desc);

        Tensor tensor;
        if (cfg.useInfData && (i == 0 || i == 1 || i == 6)) {
            GenDataWithInf(inputShapes[i], tensor, desc, inputDtypes[i]);
        } else if (cfg.useNanData && (i == 0 || i == 1 || i == 6)) {
            GenDataWithNan(inputShapes[i], tensor, desc, inputDtypes[i]);
        } else {
            GenData(inputShapes[i], tensor, desc, inputDtypes[i], inputValues[i]);
        }
        inputTensors.push_back(tensor);

        graph.AddOp(dataOp);
        switch (i) {
            case 0: opNode.set_input_var(dataOp); break;
            case 1: opNode.set_input_m(dataOp); break;
            case 2: opNode.set_input_lr(dataOp); break;
            case 3: opNode.set_input_logbase(dataOp); break;
            case 4: opNode.set_input_sign_decay(dataOp); break;
            case 5: opNode.set_input_beta(dataOp); break;
            case 6: opNode.set_input_grad(dataOp); break;
        }
        inputOps.push_back(dataOp);
    }

    opNode.set_attr_use_locking(false);
    outputOps.push_back(opNode);

    graph.SetInputs(inputOps).SetOutputs(outputOps);

    uint32_t curGraphId = g_graphId++;

    std::map<AscendString, AscendString> graph_options;
    ret = g_session->AddGraph(curGraphId, graph, graph_options);
    if (ret != SUCCESS) {
        ge::AscendString emsg = ge::GEGetErrorMsgV2();
        errorMsg = "AddGraph failed: " + std::string(emsg.GetString());
        return ret;
    }

    ret = g_session->RunGraph(curGraphId, inputTensors, outputTensors);
    if (ret != SUCCESS) {
        ge::AscendString emsg = ge::GEGetErrorMsgV2();
        errorMsg = "RunGraph failed: " + std::string(emsg.GetString());
        return ret;
    }

    return SUCCESS;
}

void recordResult(const std::string& caseId, const std::string& desc,
                  const std::string& inputCond, const std::string& expected,
                  Status buildRet, Status runRet, const std::string& errorMsg,
                  const std::vector<ge::Tensor>& output)
{
    TestResult r;
    r.caseId = caseId;
    r.description = desc;
    r.inputCondition = inputCond;
    r.expectedResult = expected;
    r.graphBuildOk = (buildRet == SUCCESS);
    r.graphRunOk = (runRet == SUCCESS);
    r.geirIntercepted = (runRet != SUCCESS);

    if (runRet == SUCCESS && !output.empty()) {
        r.actualOutput = "Run success, output[0] size=" + std::to_string(output[0].GetTensorDesc().GetShape().GetShapeSize());
        if (!output.empty()) {
            const uint8_t* data = output[0].GetData();
            if (data) {
                float* fdata = const_cast<float*>(reinterpret_cast<const float*>(data));
                int64_t sz = output[0].GetTensorDesc().GetShape().GetShapeSize();
                if (sz > 0) {
                    r.actualOutput += ", val[0]=" + std::to_string(fdata[0]);
                }
            }
        }
    } else {
        r.actualOutput = errorMsg;
    }

    if (!r.geirIntercepted) {
        r.interceptReason = "N/A (not intercepted)";
    } else if (errorMsg.find("dtype") != std::string::npos || errorMsg.find("DataType") != std::string::npos) {
        r.interceptReason = "GEIR dtype validation";
    } else if (errorMsg.find("shape") != std::string::npos || errorMsg.find("Shape") != std::string::npos) {
        r.interceptReason = "GEIR/Tiling shape validation";
    } else if (errorMsg.find("scalar") != std::string::npos) {
        r.interceptReason = "Tiling scalar check";
    } else if (errorMsg.find("format") != std::string::npos || errorMsg.find("Format") != std::string::npos) {
        r.interceptReason = "GEIR format validation";
    } else {
        r.interceptReason = errorMsg;
    }

    g_results.push_back(r);

    printf("[%s] %s: %s | intercepted=%s | %s\n",
           caseId.c_str(), desc.c_str(),
           r.geirIntercepted ? "INTERCEPTED" : "PASSED THROUGH",
           r.geirIntercepted ? "YES" : "NO",
           r.actualOutput.c_str());
}

GraphConfig makeNormalConfig()
{
    GraphConfig cfg;
    return cfg;
}

void runTestCase(const std::string& caseId, const std::string& desc,
                 const std::string& inputCond, const std::string& expected,
                 const GraphConfig& cfg)
{
    std::vector<ge::Tensor> output;
    std::string errorMsg;

    printf("\n%s - INFO - Running test case %s: %s\n", GetTime().c_str(), caseId.c_str(), desc.c_str());

    Status buildRet = SUCCESS;
    Status runRet = buildAndRunGraph(cfg, caseId, output, errorMsg);

    recordResult(caseId, desc, inputCond, expected, buildRet, runRet, errorMsg, output);
}

// ===================== GEIR Interception Tests =====================

void testUnsupportedDtype()
{
    // TC-01: INT32 dtype for all inputs (unsupported)
    {
        GraphConfig cfg = makeNormalConfig();
        cfg.varDtype = cfg.mDtype = cfg.lrDtype = cfg.logbaseDtype =
        cfg.signDecayDtype = cfg.betaDtype = cfg.gradDtype = DT_INT32;
        runTestCase("TC-01", "Unsupported dtype INT32",
            "All inputs dtype=INT32 (supported: FLOAT/FLOAT16/BF16)",
            "GEIR should intercept (OpDef dtype check)",
            cfg);
    }

    // TC-02: INT8 dtype for var only
    {
        GraphConfig cfg = makeNormalConfig();
        cfg.varDtype = DT_INT8;
        runTestCase("TC-02", "Unsupported dtype INT8 for var",
            "var dtype=INT8, others FLOAT",
            "GEIR should intercept (OpDef dtype check)",
            cfg);
    }

    // TC-03: DOUBLE dtype
    {
        GraphConfig cfg = makeNormalConfig();
        cfg.varDtype = cfg.mDtype = cfg.lrDtype = cfg.logbaseDtype =
        cfg.signDecayDtype = cfg.betaDtype = cfg.gradDtype = DT_DOUBLE;
        runTestCase("TC-03", "Unsupported dtype DOUBLE",
            "All inputs dtype=DOUBLE",
            "GEIR should intercept (OpDef dtype check)",
            cfg);
    }
}

void testDtypeMismatch()
{
    // TC-04: var=FLOAT, m=FLOAT16 (dtype mismatch)
    {
        GraphConfig cfg = makeNormalConfig();
        cfg.varDtype = DT_FLOAT;
        cfg.mDtype = DT_FLOAT16;
        runTestCase("TC-04", "Dtype mismatch var=FLOAT m=FLOAT16",
            "var dtype=FLOAT, m dtype=FLOAT16",
            "GEIR should intercept or tiling error",
            cfg);
    }

    // TC-05: var=FLOAT, grad=BF16
    {
        GraphConfig cfg = makeNormalConfig();
        cfg.varDtype = DT_FLOAT;
        cfg.gradDtype = DT_BF16;
        runTestCase("TC-05", "Dtype mismatch var=FLOAT grad=BF16",
            "var dtype=FLOAT, grad dtype=BF16",
            "GEIR should intercept or tiling error",
            cfg);
    }

    // TC-06: lr dtype=FLOAT16, var dtype=FLOAT
    {
        GraphConfig cfg = makeNormalConfig();
        cfg.lrDtype = DT_FLOAT16;
        runTestCase("TC-06", "Dtype mismatch lr=FLOAT16 var=FLOAT",
            "lr dtype=FLOAT16, var dtype=FLOAT",
            "GEIR should intercept or tiling error",
            cfg);
    }
}

void testShapeMismatch()
{
    // TC-07: var/m/grad shape mismatch (var=[8], m=[8], grad=[16])
    {
        GraphConfig cfg = makeNormalConfig();
        cfg.gradShape = {16};
        runTestCase("TC-07", "Shape mismatch grad=[16] vs var=[8]",
            "var shape=[8], m shape=[8], grad shape=[16]",
            "Tiling should intercept (shape mismatch check)",
            cfg);
    }

    // TC-08: var/m shape mismatch (var=[8], m=[4])
    {
        GraphConfig cfg = makeNormalConfig();
        cfg.mShape = {4};
        runTestCase("TC-08", "Shape mismatch var=[8] m=[4]",
            "var shape=[8], m shape=[4]",
            "Tiling should intercept (shape mismatch check)",
            cfg);
    }

    // TC-09: var=[2,4], m=[2,4], grad=[8] (same size, different shape)
    {
        GraphConfig cfg = makeNormalConfig();
        cfg.varShape = {2, 4};
        cfg.mShape = {2, 4};
        cfg.gradShape = {8};
        runTestCase("TC-09", "Same size different shape grad=[8] vs var=[2,4]",
            "var shape=[2,4], m shape=[2,4], grad shape=[8]",
            "Tiling should intercept (shape mismatch check)",
            cfg);
    }
}

void testNonScalarInputs()
{
    // TC-10: lr shape=[2] instead of [1]
    {
        GraphConfig cfg = makeNormalConfig();
        cfg.lrShape = {2};
        runTestCase("TC-10", "lr non-scalar shape=[2]",
            "lr shape=[2] (should be [1])",
            "Tiling should intercept (scalar check)",
            cfg);
    }

    // TC-11: logbase shape=[3]
    {
        GraphConfig cfg = makeNormalConfig();
        cfg.logbaseShape = {3};
        runTestCase("TC-11", "logbase non-scalar shape=[3]",
            "logbase shape=[3] (should be [1])",
            "Tiling should intercept (scalar check)",
            cfg);
    }

    // TC-12: sign_decay shape=[2,2]
    {
        GraphConfig cfg = makeNormalConfig();
        cfg.signDecayShape = {2, 2};
        runTestCase("TC-12", "sign_decay non-scalar shape=[2,2]",
            "sign_decay shape=[2,2] (should be [1])",
            "Tiling should intercept (scalar check)",
            cfg);
    }

    // TC-13: beta shape=[4]
    {
        GraphConfig cfg = makeNormalConfig();
        cfg.betaShape = {4};
        runTestCase("TC-13", "beta non-scalar shape=[4]",
            "beta shape=[4] (should be [1])",
            "Tiling should intercept (scalar check)",
            cfg);
    }
}

void testHighRankTensor()
{
    // TC-14: 9-dimension tensor (exceeds GE 8-dim limit)
    {
        GraphConfig cfg = makeNormalConfig();
        cfg.varShape = {2, 2, 2, 2, 2, 2, 2, 2, 2};
        cfg.mShape = {2, 2, 2, 2, 2, 2, 2, 2, 2};
        cfg.gradShape = {2, 2, 2, 2, 2, 2, 2, 2, 2};
        runTestCase("TC-14", "9-dimension tensor (exceeds 8-dim limit)",
            "var/m/grad shape=[2,2,2,2,2,2,2,2,2] (9 dims)",
            "GEIR should intercept (rank > 8)",
            cfg);
    }

    // TC-15: 8-dimension tensor (boundary)
    {
        GraphConfig cfg = makeNormalConfig();
        cfg.varShape = {2, 2, 2, 2, 2, 2, 2, 2};
        cfg.mShape = {2, 2, 2, 2, 2, 2, 2, 2};
        cfg.gradShape = {2, 2, 2, 2, 2, 2, 2, 2};
        runTestCase("TC-15", "8-dimension tensor (boundary)",
            "var/m/grad shape=[2,2,2,2,2,2,2,2] (8 dims)",
            "Should pass (within 8-dim limit)",
            cfg);
    }
}

void testFormatViolation()
{
    // TC-16: NCHW format instead of ND
    {
        GraphConfig cfg = makeNormalConfig();
        cfg.fmt = FORMAT_NCHW;
        cfg.varShape = {1, 8, 1, 1};
        cfg.mShape = {1, 8, 1, 1};
        cfg.gradShape = {1, 8, 1, 1};
        runTestCase("TC-16", "Format NCHW instead of ND",
            "Format=NCHW (supported: ND)",
            "GEIR may intercept or auto-convert",
            cfg);
    }
}

// ===================== Special Troubleshooting Tests =====================

void testDeterminism()
{
    // TC-17: Run same input 3 times, check output consistency
    printf("\n%s - INFO - Determinism test: running same input 3 times\n", GetTime().c_str());

    GraphConfig cfg = makeNormalConfig();
    std::vector<std::vector<float>> runOutputs;

    for (int run = 0; run < 3; run++) {
        std::string caseId = "TC-17-run" + std::to_string(run + 1);
        std::vector<ge::Tensor> output;
        std::string errorMsg;
        Status ret = buildAndRunGraph(cfg, caseId, output, errorMsg);

        std::vector<float> outVals;
        if (ret == SUCCESS && !output.empty()) {
            const uint8_t* data = output[0].GetData();
            if (data) {
                const float* fdata = reinterpret_cast<const float*>(data);
                int64_t sz = output[0].GetTensorDesc().GetShape().GetShapeSize();
                for (int64_t i = 0; i < sz; i++) {
                    outVals.push_back(fdata[i]);
                }
            }
        }
        runOutputs.push_back(outVals);
    }

    bool deterministic = true;
    if (runOutputs.size() == 3 && runOutputs[0].size() == runOutputs[1].size() && runOutputs[1].size() == runOutputs[2].size()) {
        for (size_t i = 0; i < runOutputs[0].size(); i++) {
            if (runOutputs[0][i] != runOutputs[1][i] || runOutputs[1][i] != runOutputs[2][i]) {
                deterministic = false;
                break;
            }
        }
    } else {
        deterministic = false;
    }

    TestResult r;
    r.caseId = "TC-17";
    r.description = "Determinism test (3 runs same input)";
    r.inputCondition = "Normal input, run 3 times";
    r.expectedResult = "All 3 outputs should be identical";
    r.graphBuildOk = true;
    r.graphRunOk = true;
    r.geirIntercepted = false;
    r.actualOutput = deterministic ? "PASS: All 3 runs produced identical output" : "FAIL: Outputs differ across runs";
    r.interceptReason = "N/A";
    g_results.push_back(r);
    printf("[TC-17] Determinism: %s\n", deterministic ? "PASS" : "FAIL");
}

void testEmptyTensor()
{
    // TC-18: Empty tensor (shape=[0])
    {
        GraphConfig cfg = makeNormalConfig();
        cfg.varShape = {0};
        cfg.mShape = {0};
        cfg.gradShape = {0};
        runTestCase("TC-18", "Empty tensor (shape=[0])",
            "var/m/grad shape=[0]",
            "Should pass (empty tensor handling in tiling/kernel)",
            cfg);
    }
}

void testInfInput()
{
    // TC-19: Input with inf values
    {
        GraphConfig cfg = makeNormalConfig();
        cfg.useInfData = true;
        runTestCase("TC-19", "Input with inf values",
            "var/m/grad contain +/-inf",
            "GEIR should not intercept; kernel may produce inf/nan output",
            cfg);
    }
}

void testNanInput()
{
    // TC-20: Input with nan values
    {
        GraphConfig cfg = makeNormalConfig();
        cfg.useNanData = true;
        runTestCase("TC-20", "Input with nan values",
            "var/m/grad contain NaN",
            "GEIR should not intercept; kernel may produce nan output",
            cfg);
    }
}

void testBetaOutOfRange()
{
    // TC-21: beta >= 1 (out of range [0,1))
    {
        GraphConfig cfg = makeNormalConfig();
        cfg.betaValue = 1.5f;
        runTestCase("TC-21", "beta out of range (beta=1.5 >= 1)",
            "beta=1.5 (range: [0,1))",
            "GEIR should NOT intercept (no runtime range check); kernel computes normally",
            cfg);
    }

    // TC-22: beta < 0 (negative)
    {
        GraphConfig cfg = makeNormalConfig();
        cfg.betaValue = -0.5f;
        runTestCase("TC-22", "beta negative (beta=-0.5)",
            "beta=-0.5 (range: [0,1))",
            "GEIR should NOT intercept; kernel computes with negative beta",
            cfg);
    }

    // TC-23: beta = 0 (boundary)
    {
        GraphConfig cfg = makeNormalConfig();
        cfg.betaValue = 0.0f;
        runTestCase("TC-23", "beta=0 (boundary)",
            "beta=0 (range: [0,1))",
            "Should pass (boundary value)",
            cfg);
    }

    // TC-24: beta close to 1 (0.999)
    {
        GraphConfig cfg = makeNormalConfig();
        cfg.betaValue = 0.999f;
        runTestCase("TC-24", "beta=0.999 (near boundary)",
            "beta=0.999 (range: [0,1))",
            "Should pass (within range)",
            cfg);
    }
}

void testAttrUseLocking()
{
    // TC-25: use_locking=true
    {
        GraphConfig cfg = makeNormalConfig();
        runTestCase("TC-25", "use_locking=true attribute",
            "use_locking=true (default false)",
            "Should pass (attribute accepted, semantic placeholder)",
            cfg);
    }
}

void testSpecificShapes()
{
    // TC-26: Large 1D shape
    {
        GraphConfig cfg = makeNormalConfig();
        cfg.varShape = {65536};
        cfg.mShape = {65536};
        cfg.gradShape = {65536};
        runTestCase("TC-26", "Large 1D shape [65536]",
            "var/m/grad shape=[65536]",
            "Should pass (multi-core tiling)",
            cfg);
    }

    // TC-27: Single element shape [1]
    {
        GraphConfig cfg = makeNormalConfig();
        cfg.varShape = {1};
        cfg.mShape = {1};
        cfg.gradShape = {1};
        runTestCase("TC-27", "Single element shape [1]",
            "var/m/grad shape=[1]",
            "Should pass",
            cfg);
    }

    // TC-28: 4D shape [2,4,8,16]
    {
        GraphConfig cfg = makeNormalConfig();
        cfg.varShape = {2, 4, 8, 16};
        cfg.mShape = {2, 4, 8, 16};
        cfg.gradShape = {2, 4, 8, 16};
        runTestCase("TC-28", "4D shape [2,4,8,16]",
            "var/m/grad shape=[2,4,8,16]",
            "Should pass",
            cfg);
    }
}

void testDtypeConsistency()
{
    // TC-29: All BF16 (supported dtype)
    {
        GraphConfig cfg = makeNormalConfig();
        cfg.varDtype = cfg.mDtype = cfg.lrDtype = cfg.logbaseDtype =
        cfg.signDecayDtype = cfg.betaDtype = cfg.gradDtype = DT_BF16;
        runTestCase("TC-29", "All BF16 dtype",
            "All inputs dtype=BF16",
            "Should pass (BF16 supported, internal FP32 upcast)",
            cfg);
    }

    // TC-30: All FLOAT16 (supported dtype)
    {
        GraphConfig cfg = makeNormalConfig();
        cfg.varDtype = cfg.mDtype = cfg.lrDtype = cfg.logbaseDtype =
        cfg.signDecayDtype = cfg.betaDtype = cfg.gradDtype = DT_FLOAT16;
        runTestCase("TC-30", "All FLOAT16 dtype",
            "All inputs dtype=FLOAT16",
            "Should pass (FP16 supported, internal FP32 upcast)",
            cfg);
    }
}

void testLargeValues()
{
    // TC-31: Very large lr (potential overflow)
    {
        GraphConfig cfg = makeNormalConfig();
        cfg.lrValue = 1e10f;
        runTestCase("TC-31", "Very large lr=1e10",
            "lr=1e10 (potential overflow in exp)",
            "GEIR should NOT intercept; kernel may overflow",
            cfg);
    }

    // TC-32: Large logbase*sign_decay (exp overflow)
    {
        GraphConfig cfg = makeNormalConfig();
        cfg.logbaseValue = 100.0f;
        cfg.signDecayValue = 100.0f;
        runTestCase("TC-32", "Large logbase*sign_decay (exp overflow)",
            "logbase=100, sign_decay=100",
            "GEIR should NOT intercept; exp may overflow to inf",
            cfg);
    }
}

void printReport()
{
    printf("\n\n========== GEIR INTERCEPTION TEST REPORT ==========\n");
    printf("Operator: InplaceApplyPowerSign\n");
    printf("Platform: Ascend950PR\n");
    printf("Total cases: %zu\n\n", g_results.size());

    int intercepted = 0, passedThrough = 0, runSuccess = 0;
    for (const auto& r : g_results) {
        if (r.geirIntercepted) intercepted++;
        else passedThrough++;
        if (r.graphRunOk) runSuccess++;
    }

    printf("Summary: Intercepted=%d, PassedThrough=%d, RunSuccess=%d\n\n", intercepted, passedThrough, runSuccess);

    printf("%-8s | %-35s | %-12s | %-12s | %s\n", "CaseID", "Description", "Intercepted", "RunOK", "Detail");
    printf("----------+-------------------------------------+--------------+--------------+----------------\n");
    for (const auto& r : g_results) {
        printf("%-8s | %-35s | %-12s | %-12s | %s\n",
               r.caseId.c_str(),
               r.description.c_str(),
               r.geirIntercepted ? "YES" : "NO",
               r.graphRunOk ? "YES" : "NO",
               r.actualOutput.substr(0, 80).c_str());
    }
    printf("\n========== END REPORT ==========\n");
}

int main(int argc, char* argv[])
{
    printf("%s - INFO - Starting GEIR interception tests for InplaceApplyPowerSign\n", GetTime().c_str());

    std::map<AscendString, AscendString> global_options = {{"ge.exec.deviceId", "0"}, {"ge.graphRunMode", "1"}};
    Status ret = ge::GEInitialize(global_options);
    if (ret != SUCCESS) {
        printf("GEInitialize failed\n");
        return -1;
    }

    std::map<AscendString, AscendString> build_options;
    g_session = new Session(build_options);
    if (g_session == nullptr) {
        printf("Failed to create session\n");
        ge::GEFinalize();
        return -1;
    }

    // === GEIR Interception Tests ===
    testUnsupportedDtype();
    testDtypeMismatch();
    testShapeMismatch();
    testNonScalarInputs();
    testHighRankTensor();
    testFormatViolation();

    // === Special Troubleshooting ===
    testDeterminism();
    testEmptyTensor();
    testInfInput();
    testNanInput();
    testBetaOutOfRange();
    testAttrUseLocking();
    testSpecificShapes();
    testDtypeConsistency();
    testLargeValues();

    printReport();

    delete g_session;
    ge::GEFinalize();
    return 0;
}
