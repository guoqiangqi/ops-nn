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
 * \file test_aclnn_softmax_grad.cpp
 * \brief aclnnSoftmaxBackward 调用示例
 *
 * 本示例展示如何使用aclnnSoftmaxBackward算子计算Softmax的反向传播梯度
 *
 * 编译命令:
 * g++ -std=c++17 -o test_aclnn_softmax_grad test_aclnn_softmax_grad.cpp \
 *     -I${ASCEND_HOME_PATH}/include \
 *     -I${ASCEND_HOME_PATH}/opp/vendors/custom_nn_nn/op_api/include \
 *     -L${ASCEND_HOME_PATH}/lib64 \
 *     -L${ASCEND_HOME_PATH}/opp/vendors/custom_nn_nn/op_api/lib \
 *     -lascendcl -lnnopbase -lcust_opapi
 *
 * 运行前设置环境变量:
 * export LD_LIBRARY_PATH=${ASCEND_HOME_PATH}/lib64:${ASCEND_HOME_PATH}/opp/vendors/custom_nn_nn/op_api/lib:$LD_LIBRARY_PATH
 */

#include <iostream>
#include <vector>
#include <cmath>
#include <cstring>
#include "acl/acl.h"
#include "aclnn_softmax_backward.h"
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

// CPU参考实现
void softmax_grad_cpu_ref(const float* grad_softmax, const float* softmax,
                          float* grad_x, size_t total_elements, size_t axis_size) {
    size_t outer_size = total_elements / axis_size;
    for (size_t i = 0; i < outer_size; i++) {
        size_t offset = i * axis_size;

        // Step 1: mul = grad_softmax * softmax
        std::vector<float> mul(axis_size);
        for (size_t j = 0; j < axis_size; j++) {
            mul[j] = grad_softmax[offset + j] * softmax[offset + j];
        }

        // Step 2: sum = reduce_sum(mul)
        float sum = 0.0f;
        for (size_t j = 0; j < axis_size; j++) {
            sum += mul[j];
        }

        // Step 3: grad_x = softmax * (grad_softmax - sum)
        for (size_t j = 0; j < axis_size; j++) {
            grad_x[offset + j] = softmax[offset + j] * (grad_softmax[offset + j] - sum);
        }
    }
}

int main() {
    std::cout << "========================================" << std::endl;
    std::cout << "aclnnSoftmaxBackward 调用示例" << std::endl;
    std::cout << "========================================" << std::endl;

    // 1. 初始化ACL
    CHECK_ACL(aclInit(nullptr));
    CHECK_ACL(aclrtSetDevice(0));

    aclrtStream stream = nullptr;
    CHECK_ACL(aclrtCreateStream(&stream));

    // 2. 定义测试数据
    std::vector<int64_t> shape = {4, 8};  // 4行8列
    size_t total_elements = 4 * 8;
    size_t axis_size = 8;  // 沿最后一维求softmax
    size_t bytes = total_elements * sizeof(float);

    // 生成softmax输出 (每行和为1)
    std::vector<float> softmax_host(total_elements);
    std::vector<float> grad_softmax_host(total_elements);
    std::vector<float> grad_x_cpu(total_elements);
    std::vector<float> grad_x_npu(total_elements);

    srand(42);
    for (size_t i = 0; i < total_elements; i += axis_size) {
        float sum = 0.0f;
        for (size_t j = 0; j < axis_size; j++) {
            softmax_host[i + j] = static_cast<float>(rand()) / RAND_MAX + 0.01f;
            sum += softmax_host[i + j];
        }
        for (size_t j = 0; j < axis_size; j++) {
            softmax_host[i + j] /= sum;
            grad_softmax_host[i + j] = static_cast<float>(rand()) / RAND_MAX - 0.5f;
        }
    }

    // 3. CPU参考计算
    softmax_grad_cpu_ref(grad_softmax_host.data(), softmax_host.data(),
                         grad_x_cpu.data(), total_elements, axis_size);

    // 4. 分配设备内存
    void* softmax_dev = nullptr;
    void* grad_softmax_dev = nullptr;
    void* grad_x_dev = nullptr;

    CHECK_ACL(aclrtMalloc(&softmax_dev, bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&grad_softmax_dev, bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&grad_x_dev, bytes, ACL_MEM_MALLOC_HUGE_FIRST));

    // 5. 拷贝数据到设备
    CHECK_ACL(aclrtMemcpy(softmax_dev, bytes, softmax_host.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(grad_softmax_dev, bytes, grad_softmax_host.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE));

    // 6. 创建tensor描述符
    aclTensor* softmax_tensor = aclCreateTensor(shape.data(), shape.size(),
                                                ACL_FLOAT, nullptr, 0, ACL_FORMAT_ND,
                                                shape.data(), shape.size(), softmax_dev);
    aclTensor* grad_softmax_tensor = aclCreateTensor(shape.data(), shape.size(),
                                                     ACL_FLOAT, nullptr, 0, ACL_FORMAT_ND,
                                                     shape.data(), shape.size(), grad_softmax_dev);
    aclTensor* grad_x_tensor = aclCreateTensor(shape.data(), shape.size(),
                                               ACL_FLOAT, nullptr, 0, ACL_FORMAT_ND,
                                               shape.data(), shape.size(), grad_x_dev);

    // 7. 获取workspace大小
    // API: aclnnSoftmaxBackwardGetWorkspaceSize(gradOutput, output, dim, out, workspaceSize, executor)
    // gradOutput: 上游梯度
    // output: softmax前向输出
    // dim: 归约轴 (-1表示最后一维)
    uint64_t workspace_size = 0;
    aclOpExecutor* executor = nullptr;
    CHECK_ACLNN(aclnnSoftmaxBackwardGetWorkspaceSize(grad_softmax_tensor, softmax_tensor,
                                                     -1, grad_x_tensor,
                                                     &workspace_size, &executor));

    // 8. 分配workspace
    void* workspace = nullptr;
    if (workspace_size > 0) {
        CHECK_ACL(aclrtMalloc(&workspace, workspace_size, ACL_MEM_MALLOC_HUGE_FIRST));
    }

    // 9. 执行算子
    std::cout << "\n执行aclnnSoftmaxBackward..." << std::endl;
    CHECK_ACLNN(aclnnSoftmaxBackward(workspace, workspace_size, executor, stream));
    CHECK_ACL(aclrtSynchronizeStream(stream));
    std::cout << "执行完成!" << std::endl;

    // 10. 拷贝结果回主机
    CHECK_ACL(aclrtMemcpy(grad_x_npu.data(), bytes, grad_x_dev, bytes, ACL_MEMCPY_DEVICE_TO_HOST));

    // 11. 验证精度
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

    // 12. 打印部分结果
    std::cout << "\n前8个元素对比:" << std::endl;
    std::cout << "Index\tCPU\t\tNPU\t\tDiff" << std::endl;
    for (int i = 0; i < 8; i++) {
        std::cout << i << "\t" << grad_x_cpu[i] << "\t" << grad_x_npu[i] << "\t"
                  << std::abs(grad_x_npu[i] - grad_x_cpu[i]) << std::endl;
    }

    // 13. 清理资源
    aclDestroyTensor(softmax_tensor);
    aclDestroyTensor(grad_softmax_tensor);
    aclDestroyTensor(grad_x_tensor);
    if (workspace) aclrtFree(workspace);
    aclrtFree(softmax_dev);
    aclrtFree(grad_softmax_dev);
    aclrtFree(grad_x_dev);
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();

    std::cout << "\n测试完成!" << std::endl;
    return 0;
}