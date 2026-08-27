#include <iostream>
#include <fstream>
#include <string.h>
#include <stdint.h>
#include <vector>
#include <string>
#include <map>
#include <cmath>
#include <cstdlib>
#include "assert.h"

#include "graph.h"
#include "types.h"
#include "tensor.h"
#include "ge_error_codes.h"
#include "ge_api_types.h"
#include "ge_api.h"
#include "array_ops.h"
#include "ge_ir_build.h"
#include "nn_other.h"
#include "../op_graph/block_lstm_proto.h"

#define FAILED -1
#define SUCCESS 0

using namespace ge;
using std::map;
using std::string;
using std::vector;

static string GetTime()
{
    time_t timep;
    time(&timep);
    char tmp[64];
    strftime(tmp, sizeof(tmp), "%Y-%m-%d %H:%M:%S,000", localtime(&timep));
    return tmp;
}

static uint32_t GetDataTypeSize(DataType dt)
{
    if (dt == ge::DT_FLOAT) return 4;
    if (dt == ge::DT_INT64) return 8;
    if (dt == ge::DT_INT32) return 4;
    return 1;
}

static int32_t GenRandomFloat(vector<int64_t>& shapes, Tensor& tensor, TensorDesc& desc,
                              float scale, int seed)
{
    desc.SetRealDimCnt(shapes.size());
    desc.SetFormat(FORMAT_ND);
    size_t size = 1;
    for (auto d : shapes) size *= (size_t)d;
    uint32_t data_len = size * sizeof(float);
    float* buf = new float[size];
    srand(seed);
    for (size_t i = 0; i < size; ++i)
        buf[i] = scale * ((float)rand() / RAND_MAX * 2.0f - 1.0f);
    tensor = Tensor(desc, reinterpret_cast<uint8_t*>(buf), data_len);
    return SUCCESS;
}

static int32_t GenZeroData(vector<int64_t>& shapes, Tensor& tensor, TensorDesc& desc,
                           DataType dt)
{
    desc.SetRealDimCnt(shapes.size());
    desc.SetFormat(FORMAT_ND);
    size_t size = 1;
    for (auto d : shapes) size *= (size_t)d;
    uint32_t data_len = size * GetDataTypeSize(dt);
    uint8_t* buf = new uint8_t[data_len];
    memset(buf, 0, data_len);
    tensor = Tensor(desc, buf, data_len);
    return SUCCESS;
}

static int32_t GenScalarInt64(int64_t val, Tensor& tensor, TensorDesc& desc)
{
    desc.SetRealDimCnt(1);
    desc.SetFormat(FORMAT_ND);
    uint32_t data_len = sizeof(int64_t);
    int64_t* buf = new int64_t[1];
    buf[0] = val;
    tensor = Tensor(desc, reinterpret_cast<uint8_t*>(buf), data_len);
    return SUCCESS;
}

int T = 4, B = 4, I = 16, H = 32;

op::BlockLstm block_lstm_op("test_geir_block_lstm");
Graph* g_graph = nullptr;
Status ret = SUCCESS;

#define ADD_CONST_INPUT(idx, name, dtype, shape, genfn)                              \
    do {                                                                              \
        vector<int64_t> _shp = shape;                                                 \
        auto _op = op::Const("const_" #name);                                         \
        TensorDesc _desc = TensorDesc(ge::Shape(_shp), FORMAT_ND, dtype);             \
        _desc.SetPlacement(ge::kPlacementHost);                                       \
        Tensor _tensor;                                                               \
        genfn;                                                                        \
        _op.SetAttr("value", _tensor);                                                \
        _op.update_output_desc_y(_desc);                                              \
        g_graph->AddOp(_op);                                                          \
        block_lstm_op.set_input_##name(_op);                                          \
        block_lstm_op.update_input_desc_##name(_desc);                                \
    } while(0)

#define ADD_DATA_INPUT(idx, name, dtype, shape, scale, seed)                          \
    do {                                                                              \
        vector<int64_t> _shp = shape;                                                 \
        auto _data = op::Data("data_" #name);                                         \
        _data.set_attr_index(0);                                                      \
        TensorDesc _desc = TensorDesc(ge::Shape(_shp), FORMAT_ND, dtype);             \
        _desc.SetPlacement(ge::kPlacementHost);                                       \
        _desc.SetFormat(FORMAT_ND);                                                   \
        Tensor _tensor;                                                               \
        GenRandomFloat(_shp, _tensor, _desc, scale, seed);                            \
        _data.update_input_desc_x(_desc);                                             \
        input_tensors.push_back(_tensor);                                             \
        g_graph->AddOp(_data);                                                        \
        block_lstm_op.set_input_##name(_data);                                        \
        input_ops.push_back(_data);                                                   \
    } while(0)

#define ADD_ZERO_INPUT(idx, name, dtype, shape)                                       \
    do {                                                                              \
        vector<int64_t> _shp = shape;                                                 \
        auto _data = op::Data("data_" #name);                                         \
        _data.set_attr_index(0);                                                      \
        TensorDesc _desc = TensorDesc(ge::Shape(_shp), FORMAT_ND, dtype);             \
        _desc.SetPlacement(ge::kPlacementHost);                                       \
        _desc.SetFormat(FORMAT_ND);                                                   \
        Tensor _tensor;                                                               \
        GenZeroData(_shp, _tensor, _desc, dtype);                                     \
        _data.update_input_desc_x(_desc);                                             \
        input_tensors.push_back(_tensor);                                             \
        g_graph->AddOp(_data);                                                        \
        block_lstm_op.set_input_##name(_data);                                        \
        input_ops.push_back(_data);                                                   \
    } while(0)

#define ADD_OUTPUT(name, dtype, shape)                                                \
    do {                                                                              \
        TensorDesc _desc = TensorDesc(ge::Shape(shape), FORMAT_ND, dtype);            \
        block_lstm_op.update_output_desc_##name(_desc);                               \
    } while(0)

int main(int argc, char* argv[])
{
    T = argc > 1 ? atoi(argv[1]) : 4;
    B = argc > 2 ? atoi(argv[2]) : 4;
    I = argc > 3 ? atoi(argv[3]) : 16;
    H = argc > 4 ? atoi(argv[4]) : 32;

    const int K = I + H;
    const int N = 4 * H;

    const char* graph_name = "test_geir_block_lstm";
    Graph graph(graph_name);
    g_graph = &graph;
    std::vector<ge::Tensor> input_tensors;
    std::vector<Operator> input_ops;
    std::vector<Operator> output_ops;

    std::map<AscendString, AscendString> global_options = {
        {"ge.exec.deviceId", "0"}, {"ge.graphRunMode", "1"}};
    ret = ge::GEInitialize(global_options);
    if (ret != SUCCESS) {
        printf("GEInitialize failed\n");
        return FAILED;
    }

    vector<int64_t> slm_shape = {1};
    vector<int64_t> x_shape = {T, B, I};
    vector<int64_t> cs_prev_shape = {B, H};
    vector<int64_t> h_prev_shape = {B, H};
    vector<int64_t> w_shape = {K, N};
    vector<int64_t> b_shape = {N};
    vector<int64_t> out_shape = {T, B, H};

    ADD_CONST_INPUT(0, seq_len_max, DT_INT64, slm_shape,
                    GenScalarInt64((int64_t)T, _tensor, _desc));
    ADD_DATA_INPUT(1, x, DT_FLOAT, x_shape, 1.0f, 100);
    ADD_DATA_INPUT(2, cs_prev, DT_FLOAT, cs_prev_shape, 0.1f, 101);
    ADD_DATA_INPUT(3, h_prev, DT_FLOAT, h_prev_shape, 0.1f, 102);
    ADD_DATA_INPUT(4, w, DT_FLOAT, w_shape, 0.3f, 103);
    ADD_ZERO_INPUT(5, wci, DT_FLOAT, b_shape);
    ADD_ZERO_INPUT(6, wcf, DT_FLOAT, b_shape);
    ADD_ZERO_INPUT(7, wco, DT_FLOAT, b_shape);
    ADD_DATA_INPUT(8, b, DT_FLOAT, b_shape, 0.1f, 104);

    ADD_OUTPUT(i, DT_FLOAT, out_shape);
    ADD_OUTPUT(cs, DT_FLOAT, out_shape);
    ADD_OUTPUT(f, DT_FLOAT, out_shape);
    ADD_OUTPUT(o, DT_FLOAT, out_shape);
    ADD_OUTPUT(ci, DT_FLOAT, out_shape);
    ADD_OUTPUT(co, DT_FLOAT, out_shape);
    ADD_OUTPUT(h, DT_FLOAT, out_shape);

    block_lstm_op.set_attr_forget_bias(0.0f);
    block_lstm_op.set_attr_cell_clip(0.0f);
    block_lstm_op.set_attr_use_peephole(false);
    block_lstm_op.set_attr_gate_order("ifco");

    output_ops.push_back(block_lstm_op);
    graph.SetInputs(input_ops).SetOutputs(output_ops);

    std::map<AscendString, AscendString> build_options = {};
    ge::Session* session = new Session(build_options);
    if (session == nullptr) {
        printf("Create session failed\n");
        GEFinalize();
        return FAILED;
    }

    uint32_t graph_id = 0;
    ret = session->AddGraph(graph_id, graph, build_options);
    if (ret != SUCCESS) {
        printf("AddGraph failed: %s\n", (const char*)GEGetErrorMsgV2().GetString());
        delete session;
        GEFinalize();
        return FAILED;
    }

    aclgrphDumpGraph(graph, "./dump", 5);

    std::vector<ge::Tensor> output;
    ret = session->RunGraph(graph_id, input_tensors, output);
    if (ret != SUCCESS) {
        printf("RunGraph failed: %s\n", (const char*)GEGetErrorMsgV2().GetString());
        delete session;
        GEFinalize();
        return FAILED;
    }

    printf("RunGraph success, output count=%zu\n", output.size());
    const char* out_names[7] = {"i", "cs", "f", "o", "ci", "co", "h"};
    for (size_t i = 0; i < output.size() && i < 7; ++i) {
        int64_t sz = output[i].GetTensorDesc().GetShape().GetShapeSize();
        float* data = (float*)output[i].GetData();
        float mx = 0.0f;
        for (int64_t j = 0; j < sz; ++j)
            if (std::abs(data[j]) > mx) mx = std::abs(data[j]);
        printf("  output[%zu] %s: shape_size=%ld max_abs=%f\n", i, out_names[i], sz, mx);
    }

    delete session;
    ge::GEFinalize();
    printf("GEIR BlockLstm: PASS\n");
    return SUCCESS;
}
