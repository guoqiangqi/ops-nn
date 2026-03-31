/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2024. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*!
 * \file test_aclnn_log_softmax_grad.cpp
 * \brief aclnnLogSoftmaxBackward 调用示例
 *
 * 本示例展示如何使用aclnnLogSoftmaxBackward算子计算LogSoftmax的反向传播梯度
 *
 * 编译命令:
 * g++ -std=c++17 -o test_aclnn_log_softmax_grad test_aclnn_log_softmax_grad.cpp \
 *     -I${ASCEND_HOME_PATH}/include \
 *     -I${ASCEND_HOME_PATH}/opp/vendors/custom_nn/op_api/include \
 *     -L${ASCEND_HOME_PATH}/lib64 \
 *     -L${ASCEND_HOME_PATH}/opp/vendors/custom_nn/op_api/lib \
 *     -lascendcl -lnnopbase -lcust_opapi
 *
 * 运行前设置环境变量:
 * export LD_LIBRARY_PATH=${ASCEND_HOME_PATH}/lib64:${ASCEND_HOME_PATH}/opp/vendors/custom_nn/op_api/lib:$LD_LIBRARY_PATH
 */

#include <iostream>
#include <vector>
#include <cmath>
#include <cstring>
#include "acl/acl.h"
#include "aclnn_logsoftmax_backward.h"
#include "aclnn/opdev/op_errno.h"

#define CHECK_ACL(x) do { \
    aclError ret = (x); \
    if (ret != ACL_SUCCESS) { \
        std::cerr << "ACL Error: " << ret << " at " << __FILE__ << ":" << __LINE__ << std::endl; \
        return -1; \
    } \
} while(0)

#define CHECK_ACLNN(x) do { \
    aclnnStatus ret = (x); \
    if (ret != ACLNN_SUCCESS) { \
        std::cerr << "ACLNN Error: " << ret << " at " << __FILE__ << ":" << __LINE__ << std::endl; \
        return -1; \
    } \
} while(0)

// CPU参考实现: log_softmax_grad = grad - exp(x) * sum(grad, axis)
void log_softmax_grad_cpu_ref(const float* grad, const float* logsoftmax_output,
                               float* grad_x, size_t total_elements, size_t axis_size) {
    size_t outer_size = total_elements / axis_size;
    for (size_t i = 0; i < outer_size; i++) {
        size_t offset = i * axis_size;

        // Step 1: sum = reduce_sum(grad, axis)
        float sum_grad = 0.0f;
        for (size_t j = 0; j < axis_size; j++) {
            sum_grad += grad[offset + j];
        }

        // Step 2: grad_x = grad - exp(logsoftmax_output) * sum_grad
        // Note: exp(logsoftmax_output) = softmax_output
        for (size_t j = 0; j < axis_size; j++) {
            grad_x[offset + j] = grad[offset + j] - std::exp(logsoftmax_output[offset + j]) * sum_grad;
        }
    }
}

// CPU实现: logsoftmax前向
void log_softmax_cpu(const float* input, float* output, size_t total_elements, size_t axis_size) {
    size_t outer_size = total_elements / axis_size;
    for (size_t i = 0; i < outer_size; i++) {
        size_t offset = i * axis_size;

        // Find max for numerical stability
        float max_val = input[offset];
        for (size_t j = 1; j < axis_size; j++) {
            max_val = std::max(max_val, input[offset + j]);
        }

        // Compute log(softmax)
        float sum_exp = 0.0f;
        for (size_t j = 0; j < axis_size; j++) {
            sum_exp += std::exp(input[offset + j] - max_val);
        }
        float log_sum_exp = std::log(sum_exp);

        for (size_t j = 0; j < axis_size; j++) {
            output[offset + j] = input[offset + j] - max_val - log_sum_exp;
        }
    }
}

int main() {
    std::cout << "========================================" << std::endl;
    std::cout << "aclnnLogSoftmaxBackward 调用示例" << std::endl;
    std::cout << "========================================" << std::endl;

    // 1. 初始化ACL
    CHECK_ACL(aclInit(nullptr));
    CHECK_ACL(aclrtSetDevice(0));

    aclrtStream stream = nullptr;
    CHECK_ACL(aclrtCreateStream(&stream));

    // 2. 定义测试数据
    std::vector<int64_t> shape = {4, 8};  // 4行8列
    size_t total_elements = 4 * 8;
    size_t axis_size = 8;  // 沿最后一维
    size_t bytes = total_elements * sizeof(float);

    // 生成输入数据
    std::vector<float> input_host(total_elements);
    std::vector<float> logsoftmax_output_host(total_elements);
    std::vector<float> grad_host(total_elements);
    std::vector<float> grad_x_cpu(total_elements);
    std::vector<float> grad_x_npu(total_elements);

    srand(42);
    for (size_t i = 0; i < total_elements; i++) {
        input_host[i] = static_cast<float>(rand()) / RAND_MAX * 2.0f - 1.0f;  // [-1, 1]
        grad_host[i] = static_cast<float>(rand()) / RAND_MAX * 2.0f - 1.0f;
    }

    // 3. CPU计算logsoftmax输出 (作为算子的x输入)
    log_softmax_cpu(input_host.data(), logsoftmax_output_host.data(), total_elements, axis_size);

    // 4. CPU参考计算梯度
    log_softmax_grad_cpu_ref(grad_host.data(), logsoftmax_output_host.data(),
                              grad_x_cpu.data(), total_elements, axis_size);

    // 5. 分配设备内存
    void* logsoftmax_output_dev = nullptr;
    void* grad_dev = nullptr;
    void* grad_x_dev = nullptr;

    CHECK_ACL(aclrtMalloc(&logsoftmax_output_dev, bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&grad_dev, bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&grad_x_dev, bytes, ACL_MEM_MALLOC_HUGE_FIRST));

    // 6. 拷贝数据到设备
    CHECK_ACL(aclrtMemcpy(logsoftmax_output_dev, bytes, logsoftmax_output_host.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(grad_dev, bytes, grad_host.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE));

    // 7. 创建tensor描述符
    aclTensor* logsoftmax_output_tensor = aclCreateTensor(shape.data(), shape.size(),
                                                ACL_FLOAT, nullptr, 0, ACL_FORMAT_ND,
                                                shape.data(), shape.size(), logsoftmax_output_dev);
    aclTensor* grad_tensor = aclCreateTensor(shape.data(), shape.size(),
                                                     ACL_FLOAT, nullptr, 0, ACL_FORMAT_ND,
                                                     shape.data(), shape.size(), grad_dev);
    aclTensor* grad_x_tensor = aclCreateTensor(shape.data(), shape.size(),
                                               ACL_FLOAT, nullptr, 0, ACL_FORMAT_ND,
                                               shape.data(), shape.size(), grad_x_dev);

    // 8. 获取workspace大小
    // API: aclnnLogSoftmaxBackwardGetWorkspaceSize(gradOutput, output, dim, out, workspaceSize, executor)
    // gradOutput: 上游梯度
    // output: logsoftmax前向输出 (x)
    // dim: 归约轴 (-1表示最后一维)
    uint64_t workspace_size = 0;
    aclOpExecutor* executor = nullptr;
    CHECK_ACLNN(aclnnLogSoftmaxBackwardGetWorkspaceSize(grad_tensor, logsoftmax_output_tensor,
                                                         -1, grad_x_tensor,
                                                         &workspace_size, &executor));

    // 9. 分配workspace
    void* workspace = nullptr;
    if (workspace_size > 0) {
        CHECK_ACL(aclrtMalloc(&workspace, workspace_size, ACL_MEM_MALLOC_HUGE_FIRST));
    }

    // 10. 执行算子
    std::cout << "\n执行aclnnLogSoftmaxBackward..." << std::endl;
    CHECK_ACLNN(aclnnLogSoftmaxBackward(workspace, workspace_size, executor, stream));
    CHECK_ACL(aclrtSynchronizeStream(stream));
    std::cout << "执行完成!" << std::endl;

    // 11. 拷贝结果回主机
    CHECK_ACL(aclrtMemcpy(grad_x_npu.data(), bytes, grad_x_dev, bytes, ACL_MEMCPY_DEVICE_TO_HOST));

    // 12. 验证精度
    float max_diff = 0.0f;
    for (size_t i = 0; i < total_elements; i++) {
        float diff = std::abs(grad_x_npu[i] - grad_x_cpu[i]);
        max_diff = std::max(max_diff, diff);
    }

    std::cout << "\n========================================" << std::endl;
    std::cout << "精度验证结果" << std::endl;
    std::cout << "========================================" << std::endl;
    std::cout << "Shape: [4, 8]" << std::endl;
    std::cout << "数据类型: float32" << std::endl;
    std::cout << "Axis: -1 (最后一维)" << std::endl;
    std::cout << "最大绝对误差: " << max_diff << std::endl;
    std::cout << "精度标准: 1e-4" << std::endl;
    std::cout << "验证结果: " << (max_diff < 1e-4 ? "PASS" : "FAIL") << std::endl;

    // 13. 打印部分结果
    std::cout << "\n前8个元素对比:" << std::endl;
    std::cout << "Index\tCPU\t\tNPU\t\tDiff" << std::endl;
    for (int i = 0; i < 8; i++) {
        std::cout << i << "\t" << grad_x_cpu[i] << "\t" << grad_x_npu[i] << "\t"
                  << std::abs(grad_x_npu[i] - grad_x_cpu[i]) << std::endl;
    }

    // 14. 清理资源
    aclDestroyTensor(logsoftmax_output_tensor);
    aclDestroyTensor(grad_tensor);
    aclDestroyTensor(grad_x_tensor);
    if (workspace) aclrtFree(workspace);
    aclrtFree(logsoftmax_output_dev);
    aclrtFree(grad_dev);
    aclrtFree(grad_x_dev);
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();

    std::cout << "\n测试完成!" << std::endl;
    return 0;
}