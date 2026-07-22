/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * ACLNN InplaceApplyFtrl 两段式接口调用示例
 *
 * 本示例演示如何使用 aclnnInplaceApplyFtrl 两段式接口：
 * 1. aclnnInplaceApplyFtrlGetWorkspaceSize - 获取 workspace 大小
 * 2. aclnnInplaceApplyFtrl - 执行算子
 */

#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnn_inplace_apply_ftrl.h"

#define CHECK_ACL(x) do { \
    aclError ret = (x); \
    if (ret != ACL_SUCCESS) { \
        std::cerr << "ACL Error at " << __FILE__ << ":" << __LINE__ << ", code=" << ret << std::endl; \
        return -1; \
    } \
} while(0)

int main() {
    std::cout << "========================================" << std::endl;
    std::cout << "ACLNN InplaceApplyFtrl 两段式接口示例" << std::endl;
    std::cout << "========================================" << std::endl;

    // 1. 初始化 ACL
    CHECK_ACL(aclInit(nullptr));
    CHECK_ACL(aclrtSetDevice(0));

    // 2. 创建 stream
    aclrtStream stream;
    CHECK_ACL(aclrtCreateStream(&stream));

    // 3. 准备测试数据（shape=[2,3]，float32，mlbl=false）
    const int64_t shape[] = {2, 3};
    const int64_t dimCount = 2;
    const size_t elemCount = 6;
    const size_t byteSize = elemCount * sizeof(float);

    std::vector<float> h_var    = {1.0f,  2.0f,  3.0f,  4.0f,  5.0f,  6.0f};
    std::vector<float> h_accum  = {0.1f,  0.2f,  0.3f,  0.4f,  0.5f,  0.6f};
    std::vector<float> h_linear = {0.5f, -0.5f,  1.0f, -1.0f,  0.2f, -0.2f};
    std::vector<float> h_grad   = {0.5f, -0.5f,  1.0f, -1.0f,  2.0f, -2.0f};
    std::vector<float> h_lr     = {1.0f};
    std::vector<float> h_l1     = {0.1f};
    std::vector<float> h_l2     = {0.01f};
    std::vector<float> h_lr_power = {-0.5f};

    // 4. 分配 device 内存并拷贝数据
    void *d_var, *d_accum, *d_linear, *d_grad, *d_lr, *d_l1, *d_l2, *d_lr_power;
    CHECK_ACL(aclrtMalloc(&d_var,      byteSize, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&d_accum,    byteSize, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&d_linear,   byteSize, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&d_grad,     byteSize, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&d_lr,       sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&d_l1,       sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&d_l2,       sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&d_lr_power, sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST));

    CHECK_ACL(aclrtMemcpy(d_var,      byteSize,       h_var.data(),      byteSize,       ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(d_accum,    byteSize,       h_accum.data(),    byteSize,       ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(d_linear,   byteSize,       h_linear.data(),   byteSize,       ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(d_grad,     byteSize,       h_grad.data(),     byteSize,       ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(d_lr,       sizeof(float),  h_lr.data(),       sizeof(float),  ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(d_l1,       sizeof(float),  h_l1.data(),       sizeof(float),  ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(d_l2,       sizeof(float),  h_l2.data(),       sizeof(float),  ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(d_lr_power, sizeof(float),  h_lr_power.data(), sizeof(float),  ACL_MEMCPY_HOST_TO_DEVICE));

    // 5. 创建 aclTensor（输入）
    aclTensor *var    = aclCreateTensor(shape, dimCount, ACL_FLOAT, nullptr, 0, ACL_FORMAT_ND, shape, dimCount, d_var);
    aclTensor *accum  = aclCreateTensor(shape, dimCount, ACL_FLOAT, nullptr, 0, ACL_FORMAT_ND, shape, dimCount, d_accum);
    aclTensor *linear = aclCreateTensor(shape, dimCount, ACL_FLOAT, nullptr, 0, ACL_FORMAT_ND, shape, dimCount, d_linear);
    aclTensor *grad   = aclCreateTensor(shape, dimCount, ACL_FLOAT, nullptr, 0, ACL_FORMAT_ND, shape, dimCount, d_grad);

    int64_t scalarShape[] = {1};
    aclTensor *lr       = aclCreateTensor(scalarShape, 1, ACL_FLOAT, nullptr, 0, ACL_FORMAT_ND, scalarShape, 1, d_lr);
    aclTensor *l1       = aclCreateTensor(scalarShape, 1, ACL_FLOAT, nullptr, 0, ACL_FORMAT_ND, scalarShape, 1, d_l1);
    aclTensor *l2       = aclCreateTensor(scalarShape, 1, ACL_FLOAT, nullptr, 0, ACL_FORMAT_ND, scalarShape, 1, d_l2);
    aclTensor *lrPower  = aclCreateTensor(scalarShape, 1, ACL_FLOAT, nullptr, 0, ACL_FORMAT_ND, scalarShape, 1, d_lr_power);

    // 6. 创建 aclTensor（输出，inplace alias 输入）
    aclTensor *varOut    = aclCreateTensor(shape, dimCount, ACL_FLOAT, nullptr, 0, ACL_FORMAT_ND, shape, dimCount, d_var);
    aclTensor *accumOut  = aclCreateTensor(shape, dimCount, ACL_FLOAT, nullptr, 0, ACL_FORMAT_ND, shape, dimCount, d_accum);
    aclTensor *linearOut = aclCreateTensor(shape, dimCount, ACL_FLOAT, nullptr, 0, ACL_FORMAT_ND, shape, dimCount, d_linear);

    // 7. 两段式调用
    // 7.1 第一段：获取 workspace 大小
    uint64_t workspaceSize = 0;
    aclOpExecutor *executor = nullptr;
    bool useLocking = false;
    bool multiplyLinearByLr = false;  // 标准路径

    std::cout << "\n[Step 1] aclnnInplaceApplyFtrlGetWorkspaceSize..." << std::endl;
    CHECK_ACL(aclnnInplaceApplyFtrlGetWorkspaceSize(
        var, accum, linear, grad, lr, l1, l2, lrPower,
        useLocking, multiplyLinearByLr,
        varOut, accumOut, linearOut,
        &workspaceSize, &executor));
    std::cout << "  Workspace size: " << workspaceSize << " bytes" << std::endl;

    // 7.2 分配 workspace
    void *workspace = nullptr;
    if (workspaceSize > 0) {
        CHECK_ACL(aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST));
    }

    // 7.3 第二段：执行算子
    std::cout << "\n[Step 2] aclnnInplaceApplyFtrl..." << std::endl;
    CHECK_ACL(aclnnInplaceApplyFtrl(workspace, workspaceSize, executor, stream));

    // 8. 同步
    CHECK_ACL(aclrtSynchronizeStream(stream));
    std::cout << "  Execution completed." << std::endl;

    // 9. 回读结果
    std::vector<float> h_var_out(elemCount);
    std::vector<float> h_accum_out(elemCount);
    std::vector<float> h_linear_out(elemCount);
    CHECK_ACL(aclrtMemcpy(h_var_out.data(),    byteSize, d_var,    byteSize, ACL_MEMCPY_DEVICE_TO_HOST));
    CHECK_ACL(aclrtMemcpy(h_accum_out.data(),  byteSize, d_accum,  byteSize, ACL_MEMCPY_DEVICE_TO_HOST));
    CHECK_ACL(aclrtMemcpy(h_linear_out.data(), byteSize, d_linear, byteSize, ACL_MEMCPY_DEVICE_TO_HOST));

    // 10. 打印结果
    std::cout << "\n========================================" << std::endl;
    std::cout << "Results:" << std::endl;
    std::cout << "========================================" << std::endl;
    std::cout << "var_out   = [";
    for (size_t i = 0; i < elemCount; ++i) std::cout << h_var_out[i] << (i < elemCount-1 ? ", " : "");
    std::cout << "]" << std::endl;
    std::cout << "accum_out = [";
    for (size_t i = 0; i < elemCount; ++i) std::cout << h_accum_out[i] << (i < elemCount-1 ? ", " : "");
    std::cout << "]" << std::endl;
    std::cout << "linear_out= [";
    for (size_t i = 0; i < elemCount; ++i) std::cout << h_linear_out[i] << (i < elemCount-1 ? ", " : "");
    std::cout << "]" << std::endl;

    // 11. 清理资源
    aclDestroyTensor(var);
    aclDestroyTensor(accum);
    aclDestroyTensor(linear);
    aclDestroyTensor(grad);
    aclDestroyTensor(lr);
    aclDestroyTensor(l1);
    aclDestroyTensor(l2);
    aclDestroyTensor(lrPower);
    aclDestroyTensor(varOut);
    aclDestroyTensor(accumOut);
    aclDestroyTensor(linearOut);

    if (workspace) aclrtFree(workspace);
    aclrtFree(d_var);
    aclrtFree(d_accum);
    aclrtFree(d_linear);
    aclrtFree(d_grad);
    aclrtFree(d_lr);
    aclrtFree(d_l1);
    aclrtFree(d_l2);
    aclrtFree(d_lr_power);

    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();

    std::cout << "\n========================================" << std::endl;
    std::cout << "ACLNN InplaceApplyFtrl 示例执行完成" << std::endl;
    std::cout << "========================================" << std::endl;

    return 0;
}
