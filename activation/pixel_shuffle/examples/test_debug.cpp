// test_debug.cpp
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnn_pixel_shuffle.h"

int main() {
    std::cout << "Step 1: 初始化ACL" << std::endl;
    
    // 1. 初始化
    auto ret = aclInit(nullptr);
    if (ret != ACL_SUCCESS) {
        std::cout << "aclInit failed: " << ret << std::endl;
        return -1;
    }
    std::cout << "  ✓ aclInit成功" << std::endl;
    
    // 2. 设置设备
    ret = aclrtSetDevice(0);
    if (ret != ACL_SUCCESS) {
        std::cout << "aclrtSetDevice failed: " << ret << std::endl;
        return -1;
    }
    std::cout << "  ✓ aclrtSetDevice成功" << std::endl;
    
    // 3. 创建stream
    aclrtStream stream = nullptr;
    ret = aclrtCreateStream(&stream);
    if (ret != ACL_SUCCESS) {
        std::cout << "aclrtCreateStream failed: " << ret << std::endl;
        return -1;
    }
    std::cout << "  ✓ aclrtCreateStream成功" << std::endl;
    
    // 4. 测试内存分配
    void* test_ptr = nullptr;
    ret = aclrtMalloc(&test_ptr, 1024, ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret != ACL_SUCCESS) {
        std::cout << "aclrtMalloc failed: " << ret << std::endl;
        return -1;
    }
    std::cout << "  ✓ 内存分配成功: " << test_ptr << std::endl;
    aclrtFree(test_ptr);
    
    // 5. 测试tensor创建（最简化）
    int64_t shape[] = {1, 4, 2, 2};
    void* device_addr = nullptr;
    ret = aclrtMalloc(&device_addr, 16 * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST);
    
    std::cout << "Step 2: 创建tensor" << std::endl;
    aclTensor* tensor = aclCreateTensor(
        shape, 4, 
        ACL_FLOAT,
        nullptr, 0, 0,
        shape, 4,
        device_addr
    );
    
    if (tensor == nullptr) {
        std::cout << "aclCreateTensor failed!" << std::endl;
        return -1;
    }
    std::cout << "  ✓ tensor创建成功" << std::endl;
    
    // 6. 获取tensor格式
    aclFormat format;
    ret = aclGetFormat(tensor, &format);
    if (ret == ACL_SUCCESS) {
        std::cout << "  ✓ tensor格式: " << format << std::endl;
    }
    
    // 7. 清理
    aclDestroyTensor(tensor);
    aclrtFree(device_addr);
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();
    
    std::cout << "=== 所有测试通过 ===" << std::endl;
    return 0;
}