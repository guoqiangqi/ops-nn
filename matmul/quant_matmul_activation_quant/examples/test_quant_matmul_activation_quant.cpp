/**
 * 测试样例：quant_matmul_activation_quant
 */

#include <iostream>
#include <cstring>
#include "acl/acl.h"
#include "aclnn_quant_matmul_activation_quant.h"

int main() {
    constexpr int64_t M = 128;
    constexpr int64_t K = 512;
    constexpr int64_t N = 1024;
    constexpr int64_t BLOCK_SIZE = 32;
    
    aclrtStream stream;
    aclrtCreateStream(&stream);
    
    // 创建输入tensor (FP8 E4M3FN)
    aclTensor* x1 = CreateAclTensor({M, K}, ACL_FLOAT8_E4M3FN);
    aclTensor* x2 = CreateAclTensor({K, N}, ACL_FLOAT8_E4M3FN);
    
    // 创建scale tensor (可选, E8M0)
    aclTensor* x1_scale = CreateAclTensor({M, K / BLOCK_SIZE}, ACL_FLOAT8_E8M0);
    aclTensor* x2_scale = CreateAclTensor({K / BLOCK_SIZE, N}, ACL_FLOAT8_E8M0);
    
    // 创建bias tensor (可选, FP32)
    aclTensor* bias = nullptr;  // 可选输入
    
    // 创建输出tensor
    aclTensor* y = CreateAclTensor({M, N}, ACL_FLOAT8_E4M3FN);
    aclTensor* y_scale = CreateAclTensor({M, N / BLOCK_SIZE}, ACL_FLOAT8_E8M0);
    
    // 设置属性
    bool transposeX1 = false;
    bool transposeX2 = true;
    char activationType[] = "gelu_tanh";
    int64_t axis = -1;
    char roundMode[] = "rint";
    int64_t scaleAlg = 0;  // OCP实现
    double dstTypeMax = 6.0;
    
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    
    aclnnStatus status = QuantMatmulActivationQuantGetWorkspaceSize(
        x1, x2, x1_scale, x2_scale, bias,
        transposeX1, transposeX2, activationType,
        axis, roundMode, scaleAlg, dstTypeMax,
        y, y_scale, &workspaceSize, &executor);
    
    if (status != ACLNN_SUCCESS) {
        std::cerr << "GetWorkspaceSize failed: " << status << std::endl;
        return -1;
    }
    
    void* workspace = nullptr;
    aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_ONLY);
    
    status = QuantMatmulActivationQuant(workspace, workspaceSize, executor, stream);
    
    if (status != ACLNN_SUCCESS) {
        std::cerr << "Execution failed: " << status << std::endl;
        return -1;
    }
    
    aclrtSynchronizeStream(stream);
    
    std::cout << "Test passed successfully!" << std::endl;
    std::cout << "Activation: " << activationType << std::endl;
    std::cout << "ScaleAlg: " << scaleAlg << " (OCP)" << std::endl;
    std::cout << "DstTypeMax: " << dstTypeMax << std::endl;
    
    aclrtFree(workspace);
    aclrtDestroyStream(stream);
    
    return 0;
}