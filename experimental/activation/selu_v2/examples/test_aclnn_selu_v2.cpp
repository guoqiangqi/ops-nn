/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
* 我们正常的版权申明，下面是我们的备注
*
* NOTE: Portions of this code were AI-generated and have been
* technically reviewed for functional accuracy and security
*/

/**
 * @file test_aclnn_selu_v2.cpp
 * @brief SeluV2 算子调用示例
 *
 * 演示如何通过 aclnn 接口在 NPU 上调用 SeluV2 算子。
 *
 * 公式: SELU(x) = scale * [max(0, x) + min(0, alpha * (exp(x) - 1))]
 *   alpha = 1.6732632423543772848170429916717
 *   scale = 1.0507009873554804934193349852946
 *
 * 编译方法:
 *   1. 先编译并安装算子包:
 *      cd ops/selu_v2 && bash build.sh --pkg --soc=ascend910b
 *      cd build_out && ./custom_opp_ubuntu_aarch64.run
 *      source $ASCEND_OPP_PATH/vendors/selu_v2_custom/bin/set_env.bash
 *
 *   2. 编译本示例:
 *      g++ -o test_aclnn_selu_v2 test_aclnn_selu_v2.cpp \
 *          -I${ASCEND_HOME_PATH}/include \
 *          -L${ASCEND_HOME_PATH}/lib64 \
 *          -lascendcl -lnnopbase -lopapi -lacl_op_compiler
 *
 * 运行方法:
 *   ./test_aclnn_selu_v2
 */

#include <iostream>
#include <vector>
#include <cmath>
#include <cstring>
#include <cstdint>

#include "acl/acl.h"
#include "aclnn_selu_v2.h"

#define CHECK_ACL(expr)                                                     \
    do {                                                                    \
        auto _ret = (expr);                                                 \
        if (_ret != ACL_SUCCESS) {                                          \
            std::cerr << "ACL Error: " << #expr << " returned " << _ret    \
                      << " at " << __FILE__ << ":" << __LINE__ << std::endl;\
            return 1;                                                       \
        }                                                                   \
    } while (0)

// SELU 固定常数
constexpr float ALPHA = 1.6732632423543772848170429916717f;
constexpr float SCALE = 1.0507009873554804934193349852946f;

// CPU 参考实现
static float seluRef(float x)
{
    if (x > 0.0f) {
        return SCALE * x;
    }
    return SCALE * ALPHA * (expf(x) - 1.0f);
}

int main()
{
    // ========================================================================
    // 1. 参数设置
    // ========================================================================
    constexpr int64_t ELEM_COUNT = 8;
    const int64_t shape[] = {ELEM_COUNT};
    const int64_t strides[] = {1};
    constexpr int64_t ndim = 1;

    // 输入数据: 包含正值、负值、零
    float hostInput[ELEM_COUNT] = {-3.0f, -1.0f, -0.5f, 0.0f, 0.5f, 1.0f, 2.0f, 3.0f};

    // ========================================================================
    // 2. ACL 初始化
    // ========================================================================
    CHECK_ACL(aclInit(nullptr));
    CHECK_ACL(aclrtSetDevice(0));

    aclrtStream stream = nullptr;
    CHECK_ACL(aclrtCreateStream(&stream));

    // ========================================================================
    // 3. 设备内存分配 & 数据拷贝
    // ========================================================================
    size_t dataBytes = ELEM_COUNT * sizeof(float);

    void *devInput = nullptr;
    void *devOutput = nullptr;
    CHECK_ACL(aclrtMalloc(&devInput, dataBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&devOutput, dataBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemset(devOutput, dataBytes, 0, dataBytes));
    CHECK_ACL(aclrtMemcpy(devInput, dataBytes, hostInput, dataBytes, ACL_MEMCPY_HOST_TO_DEVICE));

    // ========================================================================
    // 4. 创建 aclTensor
    // ========================================================================
    aclTensor *selfTensor = aclCreateTensor(shape, ndim, ACL_FLOAT, strides, 0,
                                            ACL_FORMAT_ND, shape, ndim, devInput);
    aclTensor *outTensor = aclCreateTensor(shape, ndim, ACL_FLOAT, strides, 0,
                                           ACL_FORMAT_ND, shape, ndim, devOutput);

    // ========================================================================
    // 5. 调用 aclnnSeluV2（无 alpha 属性参数，仅输入和输出）
    // ========================================================================
    uint64_t workspaceSize = 0;
    aclOpExecutor *executor = nullptr;

    CHECK_ACL(aclnnSeluV2GetWorkspaceSize(selfTensor, outTensor,
                                          &workspaceSize, &executor));

    void *workspace = nullptr;
    if (workspaceSize > 0) {
        CHECK_ACL(aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST));
    }

    CHECK_ACL(aclnnSeluV2(workspace, workspaceSize, executor, stream));
    CHECK_ACL(aclrtSynchronizeStream(stream));

    // ========================================================================
    // 6. 读取输出 & 精度验证
    // ========================================================================
    float hostOutput[ELEM_COUNT] = {};
    CHECK_ACL(aclrtMemcpy(hostOutput, dataBytes, devOutput, dataBytes, ACL_MEMCPY_DEVICE_TO_HOST));

    std::cout << "SeluV2 Example" << std::endl;
    std::cout << "  SELU(x) = scale * [max(0,x) + min(0, alpha*(exp(x)-1))]" << std::endl;
    std::cout << "  alpha = " << ALPHA << ", scale = " << SCALE << std::endl;
    std::cout << "-----------------------------------------------------" << std::endl;
    std::cout << "  Index |     Input |    Output |  Expected |   Diff" << std::endl;
    std::cout << "-----------------------------------------------------" << std::endl;

    int passCount = 0;
    constexpr float rtol = 1e-4f;
    constexpr float atol = 1e-4f;

    for (int i = 0; i < ELEM_COUNT; ++i) {
        float x = hostInput[i];
        float expected = seluRef(x);
        float diff = std::fabs(hostOutput[i] - expected);
        float threshold = atol + rtol * std::fabs(expected);
        bool pass = (diff <= threshold);
        passCount += pass ? 1 : 0;

        printf("  %5d | %9.4f | %9.4f | %9.4f | %7.1e %s\n",
               i, x, hostOutput[i], expected, diff, pass ? "PASS" : "FAIL");
    }

    std::cout << "-----------------------------------------------------" << std::endl;
    std::cout << "Result: " << passCount << "/" << ELEM_COUNT << " passed" << std::endl;

    // ========================================================================
    // 7. 资源释放
    // ========================================================================
    aclDestroyTensor(selfTensor);
    aclDestroyTensor(outTensor);
    if (workspace) aclrtFree(workspace);
    aclrtFree(devInput);
    aclrtFree(devOutput);
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();

    if (passCount == ELEM_COUNT) {
        std::cout << "SeluV2 example finished successfully." << std::endl;
        return 0;
    } else {
        std::cerr << "SeluV2 example FAILED." << std::endl;
        return 1;
    }
}
