/**
 * 测试样例：qbmm_gelu_quant_fusion
 */

#include <iostream>
#include "acl/acl.h"
#include "aclnn_qbmm_gelu_quant_fusion.h"

int main() {
    constexpr int64_t M = 128;
    constexpr int64_t K = 512;
    constexpr int64_t N = 1024;
    constexpr int64_t BLOCK_SIZE = 32;
    
    aclrtStream stream;
    aclrtCreateStream(&stream);
    
    aclTensor* x1 = CreateAclTensor({M, K}, ACL_FLOAT8_E4M3FN);
    aclTensor* x2 = CreateAclTensor({K, N}, ACL_FLOAT8_E4M3FN);
    aclTensor* x1_scale = CreateAclTensor({M, K / BLOCK_SIZE}, ACL_FLOAT8_E8M0);
    aclTensor* x2_scale = CreateAclTensor({K / BLOCK_SIZE, N}, ACL_FLOAT8_E8M0);
    aclTensor* y = CreateAclTensor({M, N}, ACL_FLOAT8_E4M3FN);
    aclTensor* y_scale = CreateAclTensor({M, N / BLOCK_SIZE}, ACL_FLOAT8_E8M0);
    
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    
    aclnnStatus status = aclnnQbmmGeluQuantFusionGetWorkspaceSize(
        x1, x2, x1_scale, x2_scale, BLOCK_SIZE, y, y_scale,
        &workspaceSize, &executor);
    
    if (status != ACLNN_SUCCESS) {
        std::cerr << "GetWorkspaceSize failed: " << status << std::endl;
        return -1;
    }
    
    void* workspace = nullptr;
    aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_ONLY);
    
    status = aclnnQbmmGeluQuantFusion(workspace, workspaceSize, executor, stream);
    
    if (status != ACLNN_SUCCESS) {
        std::cerr << "Execution failed: " << status << std::endl;
        return -1;
    }
    
    aclrtSynchronizeStream(stream);
    
    std::cout << "Test passed successfully!" << std::endl;
    
    aclrtFree(workspace);
    aclrtDestroyStream(stream);
    
    return 0;
}