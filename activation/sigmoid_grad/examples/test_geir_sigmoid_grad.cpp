/**
 * Graph mode test for SigmoidGrad operator
 * Supports: FP32, FP16, BF16
 */
#include <iostream>
#include <fstream>
#include <string.h>
#include <stdint.h>
#include <vector>
#include <string>
#include <map>
#include "assert.h"

#include "graph.h"
#include "types.h"
#include "tensor.h"
#include "ge_error_codes.h"
#include "ge_api_types.h"
#include "ge_api.h"
#include "array_ops.h"
#include "ge_ir_build.h"

#include "experiment_ops.h"
#include "nn_other.h"
#include "../op_graph/sigmoid_grad_proto.h"

#define FAILED -1
#define SUCCESS 0

using namespace ge;
using std::map;
using std::string;
using std::vector;

#define ADD_INPUT(intputIndex, intputName, intputDtype, inputShape)                          \
    vector<int64_t> placeholder##intputIndex##_shape = inputShape;                           \
    auto placeholder##intputIndex = op::Data("placeholder" #intputIndex).set_attr_index(0);  \
    TensorDesc placeholder##intputIndex##_desc =                                             \
        TensorDesc(ge::Shape(placeholder##intputIndex##_shape), FORMAT_ND, intputDtype);     \
    placeholder##intputIndex##_desc.SetPlacement(ge::kPlacementHost);                        \
    placeholder##intputIndex##_desc.SetFormat(FORMAT_ND);                                    \
    Tensor tensor_placeholder##intputIndex;                                                  \
    ret = GenOnesData(placeholder##intputIndex##_shape,                                      \
        tensor_placeholder##intputIndex,                                                     \
        placeholder##intputIndex##_desc,                                                     \
        intputDtype,                                                                         \
        2);                                                                                  \
    if (ret != SUCCESS) {                                                                    \
        printf("%s - ERROR - [XIR]: Generate input data failed\n", GetTime().c_str());       \
        return FAILED;                                                                       \
    }                                                                                        \
    placeholder##intputIndex.update_input_desc_x(placeholder##intputIndex##_desc);           \
    input.push_back(tensor_placeholder##intputIndex);                                        \
    graph.AddOp(placeholder##intputIndex);                                                   \
    sigmoid_grad1.set_input_##intputName(placeholder##intputIndex);                          \
    inputs.push_back(placeholder##intputIndex);

#define ADD_CONST_INPUT(intputIndex, intputName, intputDtype, inputShape)                    \
    vector<int64_t> placeholder##intputIndex##_shape = inputShape;                           \
    auto placeholder##intputIndex = op::Const("placeholder" #intputIndex);                   \
    TensorDesc placeholder##intputIndex##_desc =                                             \
        TensorDesc(ge::Shape(placeholder##intputIndex##_shape), FORMAT_ND, intputDtype);     \
    placeholder##intputIndex##_desc.SetPlacement(ge::kPlacementHost);                        \
    placeholder##intputIndex##_desc.SetFormat(FORMAT_ND);                                    \
    Tensor tensor_placeholder##intputIndex;                                                  \
    ret = GenOnesData(placeholder##intputIndex##_shape,                                      \
        tensor_placeholder##intputIndex,                                                     \
        placeholder##intputIndex##_desc,                                                     \
        intputDtype,                                                                         \
        2);                                                                                  \
    if (ret != SUCCESS) {                                                                    \
        printf("%s - ERROR - [XIR]: Generate input data failed\n", GetTime().c_str());       \
        return FAILED;                                                                       \
    }                                                                                        \
    placeholder##intputIndex.SetAttr("value", tensor_placeholder##intputIndex);              \
    placeholder##intputIndex.update_output_desc_y(placeholder##intputIndex##_desc);          \
    graph.AddOp(placeholder##intputIndex);                                                   \
    sigmoid_grad1.set_input_##intputName(placeholder##intputIndex);                          \
    sigmoid_grad1.update_input_desc_##intputName(placeholder##intputIndex##_desc);           \
    inputs.push_back(placeholder##intputIndex);

#define ADD_OUTPUT(outputIndex, outputName, outputDtype, outputShape)                        \
    TensorDesc outputName##outputIndex##_desc =                                              \
        TensorDesc(ge::Shape(outputShape), FORMAT_ND, outputDtype);                          \
    sigmoid_grad1.update_output_desc_##outputName(outputName##outputIndex##_desc);             

string GetTime()
{
    time_t timep;
    time(&timep);
    char tmp[64];
    strftime(tmp, sizeof(tmp), "%Y-%m-%d %H:%M:%S,000", localtime(&timep));
    return tmp;
}

uint32_t GetDataTypeSize(DataType dt)
{
    uint32_t dilation = 1;
    uint32_t oneByte = 1;
    uint32_t twoByte = 2;
    uint32_t fourByte = 4;
    uint32_t eightByte = 8;

    if (dt == ge::DT_FLOAT) {
        dilation = fourByte;
    } else if (dt == ge::DT_FLOAT16) {
        dilation = twoByte;
    } else if (dt == ge::DT_BF16) {
        dilation = twoByte;
    } else if (dt == ge::DT_INT16) {
        dilation = twoByte;
    } else if (dt == ge::DT_UINT16) {
        dilation = twoByte;
    } else if (dt == ge::DT_INT32) {
        dilation = fourByte;
    } else if (dt == ge::DT_UINT32) {
        dilation = fourByte;
    } else if (dt == ge::DT_INT64) {
        dilation = eightByte;
    } else if (dt == ge::DT_UINT64) {
        dilation = eightByte;
    } else if (dt == ge::DT_INT8) {
        dilation = oneByte;
    }
    return dilation;
}

int32_t GenOnesDataFloat32(vector<int64_t> shapes, Tensor &input_tensor, TensorDesc &input_tensor_desc, float value)
{
    input_tensor_desc.SetRealDimCnt(shapes.size());
    size_t size = 1;
    for (uint32_t i = 0; i < shapes.size(); i++) {
        size *= shapes[i];
    }
    uint32_t byteSizeFloat32 = 4;
    uint32_t data_len = size * byteSizeFloat32;
    float *pData = new (std::nothrow) float[size];
    if (pData == nullptr) {
        printf("%s - ERROR - [XIR]: Memory allocation failed\n", GetTime().c_str());
        return FAILED;
    }

    for (size_t i = 0; i < size; ++i) {
        *(pData + i) = value;
    }
    input_tensor = Tensor(input_tensor_desc, (uint8_t *)pData, data_len);
    return SUCCESS;
}

int32_t GenOnesData(
    vector<int64_t> shapes, Tensor &input_tensor, TensorDesc &input_tensor_desc, DataType data_type, int value)
{
    input_tensor_desc.SetRealDimCnt(shapes.size());
    size_t size = 1;
    for (uint32_t i = 0; i < shapes.size(); i++) {
        size *= shapes[i];
    }
    uint32_t data_len = size * GetDataTypeSize(data_type);
    int32_t *pData = new (std::nothrow) int32_t[data_len];
    if (pData == nullptr) {
        printf("%s - ERROR - [XIR]: Memory allocation failed\n", GetTime().c_str());
        return FAILED;
    }
    for (uint32_t i = 0; i < size; ++i) {
        *(pData + i) = value;
    }
    input_tensor = Tensor(input_tensor_desc, reinterpret_cast<uint8_t *>(pData), data_len);
    return SUCCESS;
}

int32_t WriteDataToFile(string bin_file, uint64_t data_size, uint8_t *inputData)
{
    FILE *fp;
    fp = fopen(bin_file.c_str(), "w");
    fwrite(inputData, sizeof(uint8_t), data_size, fp);
    fclose(fp);
    return SUCCESS;
}

int CreateOppInGraph(DataType inDtype, std::vector<ge::Tensor> &input, std::vector<Operator> &inputs,
    std::vector<Operator> &outputs, Graph &graph)
{
    Status ret = SUCCESS;
    
    // Validate data type: SigmoidGrad only supports FP32, FP16, BF16
    if (inDtype != DT_FLOAT && inDtype != DT_FLOAT16 && inDtype != DT_BF16) {
        printf("%s - ERROR - [XIR]: Unsupported data type. SigmoidGrad only supports FP32, FP16, BF16\n", 
               GetTime().c_str());
        return FAILED;
    }
    
    // Create SigmoidGrad operator
    auto sigmoid_grad1 = op::SigmoidGrad("sigmoid_grad1");
    
    // Define shapes (all inputs/outputs must have the same shape)
    std::vector<int64_t> shape = {2, 2};
    
    // Input x: gradient of loss w.r.t. sigmoid output (grad_output)
    ADD_INPUT(1, x, inDtype, shape);
    
    // Input y: forward sigmoid output
    ADD_INPUT(2, y, inDtype, shape);
    
    // Output z: gradient of loss w.r.t. sigmoid input (grad_input)
    // Formula: z = x * y * (1 - y)
    ADD_OUTPUT(1, z, inDtype, shape);

    outputs.push_back(sigmoid_grad1);
    graph.AddOp(sigmoid_grad1);

    return SUCCESS;
}

int BuildIRModel(DataType inDtype, std::string &model_path)
{
    printf("%s - INFO - [XIR]: Building IR model with data type: %d\n", GetTime().c_str(), inDtype);
    
    // Construct graph
    Graph graph("SigmoidGradGraph");
    std::vector<Operator> inputs;
    std::vector<Operator> outputs;
    std::vector<ge::Tensor> input;
    
    Status ret = CreateOppInGraph(inDtype, input, inputs, outputs, graph);
    if (ret != SUCCESS) {
        printf("%s - ERROR - [XIR]: Create op in graph failed\n", GetTime().c_str());
        return FAILED;
    }

    graph.SetInputs(inputs);
    graph.SetOutputs(outputs);

    // Build model with options
    ModelBufferData model;
    map<string, string> options;
    options.insert(std::pair<string, string>(ge::ir_option::LOG_LEVEL, "debug"));
    options.insert(std::pair<string, string>(ge::ir_option::INPUT_FORMAT, "ND"));
    options.insert(std::pair<string, string>(ge::ir_option::INPUT_SHAPE, "placeholder1:2,2;placeholder2:2,2"));
    options.insert(std::pair<string, string>(ge::ir_option::OP_DEBUG_LEVEL, "3"));
    options.insert(std::pair<string, string>(ge::ir_option::EXEC_DISABLE_REUSED_MEMORY, "1"));
    options.insert(std::pair<string, string>(ge::ir_option::PRECISION_MODE, "allow_fp32_to_fp16"));
    options.insert(std::pair<string, string>(ge::ir_option::SOC_VERSION, "Ascend910B1"));

    ret = aclgrphBuildModel(graph, options, model);
    if (ret != ge::SUCCESS) {
        printf("%s - ERROR - [XIR]: Build IR model failed\n", GetTime().c_str());
        return FAILED;
    }
    printf("%s - INFO - [XIR]: Build IR model success\n", GetTime().c_str());

    // Save model
    ret = aclgrphSaveModel(model_path, model);
    if (ret != ge::SUCCESS) {
        printf("%s - ERROR - [XIR]: Save IR model failed\n", GetTime().c_str());
        return FAILED;
    }
    printf("%s - INFO - [XIR]: Save IR model success, model path: %s\n", GetTime().c_str(), model_path.c_str());

    return SUCCESS;
}

int main(int argc, char *argv[])
{
    printf("%s - INFO - [XIR]: Test SigmoidGrad graph mode start\n", GetTime().c_str());
    printf("========================================\n");
    printf("SigmoidGrad Graph Mode Test\n");
    printf("Supported data types: FP32, FP16, BF16\n");
    printf("========================================\n\n");

    // Set data type (default: FP32)
    // Supported: DT_FLOAT (FP32), DT_FLOAT16 (FP16), DT_BF16 (BF16)
    DataType inDtype = DT_FLOAT;
    
    // Parse command line arguments for data type
    if (argc > 1) {
        std::string dtype_arg = argv[1];
        if (dtype_arg == "fp16" || dtype_arg == "FP16") {
            inDtype = DT_FLOAT16;
            printf("%s - INFO - [XIR]: Using FP16 data type\n", GetTime().c_str());
        } else if (dtype_arg == "bf16" || dtype_arg == "BF16") {
            inDtype = DT_BF16;
            printf("%s - INFO - [XIR]: Using BF16 data type\n", GetTime().c_str());
        } else if (dtype_arg == "fp32" || dtype_arg == "FP32") {
            inDtype = DT_FLOAT;
            printf("%s - INFO - [XIR]: Using FP32 data type\n", GetTime().c_str());
        } else {
            printf("%s - WARNING - [XIR]: Unknown data type '%s', using default FP32\n", 
                   GetTime().c_str(), dtype_arg.c_str());
        }
    } else {
        printf("%s - INFO - [XIR]: Using default FP32 data type\n", GetTime().c_str());
        printf("%s - INFO - [XIR]: Usage: %s [fp32|fp16|bf16]\n", GetTime().c_str(), argv[0]);
    }
    
    // Set model save path
    std::string model_path = "./sigmoid_grad_graph.om";

    // Build and save IR model
    int ret = BuildIRModel(inDtype, model_path);
    if (ret != SUCCESS) {
        printf("%s - ERROR - [XIR]: Build and save IR model failed\n", GetTime().c_str());
        return FAILED;
    }

    printf("\n========================================\n");
    printf("%s - INFO - [XIR]: Test SigmoidGrad graph mode SUCCESS\n", GetTime().c_str());
    printf("========================================\n");
    return SUCCESS;
}
