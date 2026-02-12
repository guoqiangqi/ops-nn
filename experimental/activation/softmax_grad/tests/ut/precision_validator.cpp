/**
 * 真正的精度验证测试程序
 * 对比NPU计算结果和CPU参考结果
 */

#include <iostream>
#include <vector>
#include <cmath>
#include <iomanip>
#include <cstring>
#include "acl/acl.h"
#include "aclnn_softmax_grad.h"

// Float16 转换
uint16_t float_to_half(float value) {
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(float));
    uint32_t sign = (bits >> 31) & 0x1;
    int32_t exp = ((bits >> 23) & 0xFF) - 127 + 15;
    uint32_t mantissa = bits & 0x7FFFFF;
    if (exp <= 0) {
        return static_cast<uint16_t>(sign << 15);
    } else if (exp >= 31) {
        return static_cast<uint16_t>((sign << 15) | 0x7C00);
    }
    return static_cast<uint16_t>((sign << 15) | (exp << 10) | (mantissa >> 13));
}

float half_to_float(uint16_t value) {
    uint32_t sign = (value >> 15) & 0x1;
    uint32_t exp = (value >> 10) & 0x1F;
    uint32_t mantissa = value & 0x3FF;
    uint32_t bits;
    if (exp == 0) {
        bits = sign << 31;
    } else if (exp == 31) {
        bits = (sign << 31) | 0x7F800000;
    } else {
        bits = (sign << 31) | ((exp - 15 + 127) << 23) | (mantissa << 13);
    }
    float result;
    std::memcpy(&result, &bits, sizeof(float));
    return result;
}

// BFloat16 转换
uint16_t float_to_bf16(float value) {
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(float));
    return static_cast<uint16_t>(bits >> 16);
}

float bf16_to_float(uint16_t value) {
    uint32_t bits = static_cast<uint32_t>(value) << 16;
    float result;
    std::memcpy(&result, &bits, sizeof(float));
    return result;
}

// CPU参考实现
void softmax_grad_cpu_ref(const float* grad_softmax, const float* softmax, float* grad_x,
                          size_t total_elements, size_t axis_size) {
    size_t outer_size = total_elements / axis_size;
    for (size_t i = 0; i < outer_size; i++) {
        size_t row_offset = i * axis_size;

        // Step 1: mul = grad_softmax * softmax
        std::vector<float> mul(axis_size);
        for (size_t j = 0; j < axis_size; j++) {
            mul[j] = grad_softmax[row_offset + j] * softmax[row_offset + j];
        }

        // Step 2: sum = reduce_sum(mul)
        float sum = 0.0f;
        for (size_t j = 0; j < axis_size; j++) {
            sum += mul[j];
        }

        // Step 3: grad_x = mul - sum * softmax = softmax * (grad_softmax - sum)
        for (size_t j = 0; j < axis_size; j++) {
            grad_x[row_offset + j] = softmax[row_offset + j] * (grad_softmax[row_offset + j] - sum);
        }
    }
}

struct TestConfig {
    std::string name;
    std::vector<int64_t> shape;
    aclDataType dtype;
    std::string dtype_str;
    float tolerance;
};

struct TestResult {
    std::string name;
    std::string dtype_str;
    bool passed;
    float max_abs_error;
    float max_rel_error;
    float tolerance;
};

bool run_precision_test(const TestConfig& config, aclrtStream stream, TestResult& result) {
    result.name = config.name;
    result.dtype_str = config.dtype_str;
    result.tolerance = config.tolerance;

    size_t total_elements = 1;
    for (auto dim : config.shape) total_elements *= dim;
    size_t axis_size = config.shape.back();

    // 生成测试数据 (float32)
    std::vector<float> softmax_f32(total_elements);
    std::vector<float> grad_softmax_f32(total_elements);
    std::vector<float> grad_x_cpu(total_elements);
    std::vector<float> grad_x_npu(total_elements);

    srand(42);
    for (size_t i = 0; i < total_elements; i += axis_size) {
        float sum = 0.0f;
        for (size_t j = 0; j < axis_size; j++) {
            softmax_f32[i + j] = static_cast<float>(rand()) / RAND_MAX + 0.01f;
            sum += softmax_f32[i + j];
        }
        for (size_t j = 0; j < axis_size; j++) {
            softmax_f32[i + j] /= sum;  // 归一化
            grad_softmax_f32[i + j] = static_cast<float>(rand()) / RAND_MAX - 0.5f;
        }
    }

    // CPU参考计算
    softmax_grad_cpu_ref(grad_softmax_f32.data(), softmax_f32.data(), grad_x_cpu.data(),
                         total_elements, axis_size);

    // 准备NPU数据
    size_t dtype_size = (config.dtype == ACL_FLOAT) ? 4 : 2;
    size_t bytes = total_elements * dtype_size;

    std::vector<uint8_t> softmax_host(bytes);
    std::vector<uint8_t> grad_softmax_host(bytes);
    std::vector<uint8_t> grad_x_host(bytes);

    // 转换数据类型
    if (config.dtype == ACL_FLOAT) {
        std::memcpy(softmax_host.data(), softmax_f32.data(), bytes);
        std::memcpy(grad_softmax_host.data(), grad_softmax_f32.data(), bytes);
    } else if (config.dtype == ACL_FLOAT16) {
        uint16_t* softmax_ptr = reinterpret_cast<uint16_t*>(softmax_host.data());
        uint16_t* grad_ptr = reinterpret_cast<uint16_t*>(grad_softmax_host.data());
        for (size_t i = 0; i < total_elements; i++) {
            softmax_ptr[i] = float_to_half(softmax_f32[i]);
            grad_ptr[i] = float_to_half(grad_softmax_f32[i]);
        }
    } else if (config.dtype == ACL_BF16) {
        uint16_t* softmax_ptr = reinterpret_cast<uint16_t*>(softmax_host.data());
        uint16_t* grad_ptr = reinterpret_cast<uint16_t*>(grad_softmax_host.data());
        for (size_t i = 0; i < total_elements; i++) {
            softmax_ptr[i] = float_to_bf16(softmax_f32[i]);
            grad_ptr[i] = float_to_bf16(grad_softmax_f32[i]);
        }
    }

    // 分配设备内存
    void* softmax_dev = nullptr;
    void* grad_softmax_dev = nullptr;
    void* grad_x_dev = nullptr;

    aclError ret;
    ret = aclrtMalloc(&softmax_dev, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret != ACL_SUCCESS) { std::cerr << "Malloc error\n"; return false; }
    ret = aclrtMalloc(&grad_softmax_dev, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret != ACL_SUCCESS) { aclrtFree(softmax_dev); return false; }
    ret = aclrtMalloc(&grad_x_dev, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret != ACL_SUCCESS) { aclrtFree(softmax_dev); aclrtFree(grad_softmax_dev); return false; }

    // 拷贝到设备
    aclrtMemcpy(softmax_dev, bytes, softmax_host.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(grad_softmax_dev, bytes, grad_softmax_host.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE);

    // 创建tensor
    aclTensor* softmax_tensor = aclCreateTensor(config.shape.data(), config.shape.size(),
                                                config.dtype, nullptr, 0, ACL_FORMAT_ND,
                                                config.shape.data(), config.shape.size(), softmax_dev);
    aclTensor* grad_softmax_tensor = aclCreateTensor(config.shape.data(), config.shape.size(),
                                                      config.dtype, nullptr, 0, ACL_FORMAT_ND,
                                                      config.shape.data(), config.shape.size(), grad_softmax_dev);
    aclTensor* grad_x_tensor = aclCreateTensor(config.shape.data(), config.shape.size(),
                                                config.dtype, nullptr, 0, ACL_FORMAT_ND,
                                                config.shape.data(), config.shape.size(), grad_x_dev);

    // 调用算子
    uint64_t workspace_size = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus aclnn_ret = aclnnSoftmaxGradGetWorkspaceSize(softmax_tensor, grad_softmax_tensor,
                                                              nullptr, grad_x_tensor, &workspace_size, &executor);
    if (aclnn_ret != ACL_SUCCESS) {
        std::cerr << "GetWorkspaceSize failed: " << aclnn_ret << std::endl;
        aclDestroyTensor(softmax_tensor);
        aclDestroyTensor(grad_softmax_tensor);
        aclDestroyTensor(grad_x_tensor);
        aclrtFree(softmax_dev);
        aclrtFree(grad_softmax_dev);
        aclrtFree(grad_x_dev);
        result.passed = false;
        result.max_abs_error = INFINITY;
        result.max_rel_error = INFINITY;
        return false;
    }

    void* workspace = nullptr;
    if (workspace_size > 0) {
        aclrtMalloc(&workspace, workspace_size, ACL_MEM_MALLOC_HUGE_FIRST);
    }

    aclnn_ret = aclnnSoftmaxGrad(workspace, workspace_size, executor, stream);
    if (aclnn_ret != ACL_SUCCESS) {
        std::cerr << "aclnnSoftmaxGrad failed: " << aclnn_ret << std::endl;
        if (workspace) aclrtFree(workspace);
        aclDestroyTensor(softmax_tensor);
        aclDestroyTensor(grad_softmax_tensor);
        aclDestroyTensor(grad_x_tensor);
        aclrtFree(softmax_dev);
        aclrtFree(grad_softmax_dev);
        aclrtFree(grad_x_dev);
        result.passed = false;
        result.max_abs_error = INFINITY;
        result.max_rel_error = INFINITY;
        return false;
    }

    aclrtSynchronizeStream(stream);

    // 拷贝结果回Host
    aclrtMemcpy(grad_x_host.data(), bytes, grad_x_dev, bytes, ACL_MEMCPY_DEVICE_TO_HOST);

    // 转换NPU结果为float32
    if (config.dtype == ACL_FLOAT) {
        std::memcpy(grad_x_npu.data(), grad_x_host.data(), bytes);
    } else if (config.dtype == ACL_FLOAT16) {
        uint16_t* npu_ptr = reinterpret_cast<uint16_t*>(grad_x_host.data());
        for (size_t i = 0; i < total_elements; i++) {
            grad_x_npu[i] = half_to_float(npu_ptr[i]);
        }
    } else if (config.dtype == ACL_BF16) {
        uint16_t* npu_ptr = reinterpret_cast<uint16_t*>(grad_x_host.data());
        for (size_t i = 0; i < total_elements; i++) {
            grad_x_npu[i] = bf16_to_float(npu_ptr[i]);
        }
    }

    // 计算误差
    float max_abs_error = 0.0f;
    float max_rel_error = 0.0f;
    for (size_t i = 0; i < total_elements; i++) {
        float abs_error = std::fabs(grad_x_npu[i] - grad_x_cpu[i]);
        float rel_error = abs_error / (std::fabs(grad_x_cpu[i]) + 1e-10f);
        max_abs_error = std::max(max_abs_error, abs_error);
        max_rel_error = std::max(max_rel_error, rel_error);
    }

    result.max_abs_error = max_abs_error;
    result.max_rel_error = max_rel_error;
    result.passed = (max_abs_error <= config.tolerance);

    // 清理
    if (workspace) aclrtFree(workspace);
    aclDestroyTensor(softmax_tensor);
    aclDestroyTensor(grad_softmax_tensor);
    aclDestroyTensor(grad_x_tensor);
    aclrtFree(softmax_dev);
    aclrtFree(grad_softmax_dev);
    aclrtFree(grad_x_dev);

    return true;
}

int main() {
    std::cout << std::string(100, '=') << std::endl;
    std::cout << "SoftmaxGrad 精度验证测试 (float32/float16/bfloat16)" << std::endl;
    std::cout << "精度标准: float32=1e-4, float16=1e-3, bfloat16=1.5e-3" << std::endl;
    std::cout << std::string(100, '=') << std::endl;

    // 初始化ACL
    aclError ret = aclInit(nullptr);
    if (ret != ACL_SUCCESS) {
        std::cerr << "aclInit failed" << std::endl;
        return 1;
    }

    ret = aclrtSetDevice(0);
    if (ret != ACL_SUCCESS) {
        std::cerr << "aclrtSetDevice failed" << std::endl;
        aclFinalize();
        return 1;
    }

    aclrtStream stream;
    aclrtCreateStream(&stream);

    // 测试配置
    std::vector<std::pair<std::string, std::vector<int64_t>>> shapes = {
        {"FUNC_001_basic_4x8", {4, 8}},
        {"FUNC_002_basic_8x32", {8, 32}},
        {"FUNC_003_medium_64x64", {64, 64}},
        {"FUNC_004_large_256x256", {256, 256}},
        {"SHAPE_001_2x16", {2, 16}},
        {"SHAPE_002_128x128", {128, 128}},
        {"SHAPE_003_8x512", {8, 512}},
        {"SHAPE_004_16x1024", {16, 1024}},
        {"DIM_001_3D_2x4x8", {2, 4, 8}},
        {"DIM_002_3D_4x8x16", {4, 8, 16}},
        {"DIM_003_4D_2x2x8x8", {2, 2, 8, 8}},
        {"SCALE_001_2x2048", {2, 2048}},
        {"SCALE_002_1x4096", {1, 4096}},
        {"SCALE_003_512x512", {512, 512}},
        {"SCALE_004_1024x1024", {1024, 1024}},
        {"BATCH_001_1024x8", {1024, 8}},
        {"BATCH_002_2048x16", {2048, 16}},
        {"BATCH_003_4096x32", {4096, 32}},
    };

    std::vector<std::tuple<aclDataType, std::string, float>> dtypes = {
        {ACL_FLOAT, "float32", 1e-4f},
        {ACL_FLOAT16, "float16", 1e-3f},
        {ACL_BF16, "bfloat16", 1.5e-3f},  // bfloat16 has lower precision (7-bit mantissa)
    };

    std::vector<TestResult> all_results;
    int total_passed = 0;
    int total_tests = 0;

    for (const auto& [dtype, dtype_str, tolerance] : dtypes) {
        std::cout << "\n=== 数据类型: " << dtype_str << " (精度标准: " << tolerance << ") ===" << std::endl;
        std::cout << std::left << std::setw(35) << "测试用例"
                  << std::setw(20) << "Shape"
                  << std::setw(15) << "最大绝对误差"
                  << std::setw(15) << "最大相对误差"
                  << "结果" << std::endl;
        std::cout << std::string(100, '-') << std::endl;

        int dtype_passed = 0;

        for (const auto& [name, shape] : shapes) {
            TestConfig config;
            config.name = name;
            config.shape = shape;
            config.dtype = dtype;
            config.dtype_str = dtype_str;
            config.tolerance = tolerance;

            TestResult result;
            bool success = run_precision_test(config, stream, result);

            total_tests++;
            if (result.passed) {
                total_passed++;
                dtype_passed++;
            }

            // 格式化shape
            std::stringstream ss;
            ss << "[";
            for (size_t i = 0; i < shape.size(); i++) {
                ss << shape[i];
                if (i < shape.size() - 1) ss << ",";
            }
            ss << "]";

            std::cout << std::left << std::setw(35) << (name + "_" + dtype_str)
                      << std::setw(20) << ss.str()
                      << std::scientific << std::setprecision(4)
                      << std::setw(15) << result.max_abs_error
                      << std::setw(15) << result.max_rel_error
                      << (result.passed ? "PASS" : "FAIL") << std::endl;

            all_results.push_back(result);
        }

        std::cout << dtype_str << " 通过率: " << dtype_passed << "/" << shapes.size()
                  << " (" << (100.0 * dtype_passed / shapes.size()) << "%)" << std::endl;
    }

    std::cout << "\n" << std::string(100, '=') << std::endl;
    std::cout << "精度验证总结" << std::endl;
    std::cout << std::string(100, '=') << std::endl;
    std::cout << "总测试用例: " << total_tests << std::endl;
    std::cout << "通过数量: " << total_passed << std::endl;
    std::cout << "总通过率: " << (100.0 * total_passed / total_tests) << "%" << std::endl;

    // 保存CSV结果
    FILE* fp = fopen("precision_validation_results.csv", "w");
    if (fp) {
        fprintf(fp, "test_id,dtype,max_abs_error,max_rel_error,tolerance,passed\n");
        for (const auto& r : all_results) {
            fprintf(fp, "%s,%s,%.6e,%.6e,%.6e,%s\n",
                    r.name.c_str(), r.dtype_str.c_str(),
                    r.max_abs_error, r.max_rel_error, r.tolerance,
                    r.passed ? "PASS" : "FAIL");
        }
        fclose(fp);
        std::cout << "\n结果已保存到: precision_validation_results.csv" << std::endl;
    }

    // 清理
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();

    return (total_passed == total_tests) ? 0 : 1;
}
