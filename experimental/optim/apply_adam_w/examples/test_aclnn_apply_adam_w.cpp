#include <iostream>
#include <vector>
#include <cmath>
#include "acl/acl.h"
#include "aclnnop/aclnn_apply_adam_w.h"

#define CHECK_RET(cond, return_expr) \
    do {                             \
        if (!(cond)) {               \
            return_expr;             \
        }                            \
    } while (0)

#define LOG_PRINT(message, ...)         \
    do {                                \
        printf(message, ##__VA_ARGS__); \
    } while (0)

int64_t GetShapeSize(const std::vector<int64_t>& shape)
{
    int64_t shape_size = 1;
    for (auto i : shape) {
        shape_size *= i;
    }
    return shape_size;
}

int Init(int32_t deviceId, aclrtStream* stream)
{
    // 固定写法，资源初始化
    auto ret = aclInit(nullptr);
    if (ret != ACL_SUCCESS) {
        std::cout << "aclInit failed. ERROR: " << ret << std::endl;
        return ret;
    }
    ret = aclrtSetDevice(deviceId);
    if (ret != ACL_SUCCESS) {
        std::cout << "aclrtSetDevice failed. ERROR: " << ret << std::endl;
        return ret;
    }
    ret = aclrtCreateStream(stream);
    if (ret != ACL_SUCCESS) {
        std::cout << "aclrtCreateStream failed. ERROR: " << ret << std::endl;
        return ret;
    }
    return 0;
}

template <typename T>
int CreateAclTensor(
    const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr, aclDataType dataType,
    aclTensor** tensor)
{
    auto size = GetShapeSize(shape) * sizeof(T);
    // 调用aclrtMalloc申请device侧内存
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret != ACL_SUCCESS) {
        std::cout << "aclrtMalloc failed. ERROR: " << ret << std::endl;
        return ret;
    }

    // 调用aclrtMemcpy将host侧数据拷贝到device侧内存上
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    if (ret != ACL_SUCCESS) {
        std::cout << "aclrtMemcpy failed. ERROR: " << ret << std::endl;
        return ret;
    }

    // 计算连续tensor的strides
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    // 调用aclCreateTensor接口创建aclTensor
    *tensor = aclCreateTensor(
        shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(),
        *deviceAddr);
    return 0;
}

// 预留备用：如果 CANN 接口通过 yaml 强制将部分 Input 映射为了 aclScalar，可换用此接口
template <typename T>
int CreateAclScalar(const T& value, aclDataType dataType, aclScalar** scalar)
{
    *scalar = aclCreateScalar((void*)&value, dataType);
    if (*scalar == nullptr) {
        std::cout << "aclCreateScalar failed for dataType=" << dataType << std::endl;
        return -1;
    }
    return 0;
}

int main()
{
    // 1. 初始化 device/stream
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    if (ret != 0) {
        std::cout << "Init acl failed. ERROR: " << ret << std::endl;
        return ret;
    }

    // 2. 构造输入与输出形状
    std::vector<int64_t> tensorShape = {32, 64};  // 主张量shape
    std::vector<int64_t> scalarShape = {1};       // 标量参数shape(OpDef注册为Input，用Shape[1]最稳妥)
    int64_t tensorSize = GetShapeSize(tensorShape);

    // Device内存地址指针
    void *varAddr = nullptr, *mAddr = nullptr, *vAddr = nullptr, *gradAddr = nullptr;
    void *beta1PowerAddr = nullptr, *beta2PowerAddr = nullptr, *lrAddr = nullptr, *wdAddr = nullptr;
    void *beta1Addr = nullptr, *beta2Addr = nullptr, *epsAddr = nullptr;
    void *varOutAddr = nullptr, *mOutAddr = nullptr, *vOutAddr = nullptr;

    // ACLNN Tensor 指针
    aclTensor *var = nullptr, *m = nullptr, *v = nullptr, *grad = nullptr, *max_grad_norm = nullptr;
    aclTensor *beta1_power = nullptr, *beta2_power = nullptr, *lr = nullptr, *weight_decay = nullptr;
    aclTensor *beta1 = nullptr, *beta2 = nullptr, *epsilon = nullptr;
    aclTensor *var_out = nullptr, *m_out = nullptr, *v_out = nullptr;


    std::vector<float> varHostData(tensorSize);
    std::vector<float> mHostData(tensorSize, 0.0f);
    std::vector<float> vHostData(tensorSize, 0.0f);
    std::vector<float> gradHostData(tensorSize);
    for (size_t i = 0; i < tensorSize; i++) {
        varHostData[i] = 0.5f + 0.1f * sin(i * 0.2f);
        gradHostData[i] = 0.01f * (1 + sin(i * 0.1f));
    }

    std::vector<float> beta1PowerHostData = {0.9f};
    std::vector<float> beta2PowerHostData = {0.999f};
    std::vector<float> lrHostData = {0.001f};
    std::vector<float> wdHostData = {0.01f};
    std::vector<float> beta1HostData = {0.9f};
    std::vector<float> beta2HostData = {0.999f};
    std::vector<float> epsHostData = {1e-8f};

    // 输出数据初始化为0
    std::vector<float> varOutHostData(tensorSize, 0.0f);
    std::vector<float> mOutHostData(tensorSize, 0.0f);
    std::vector<float> vOutHostData(tensorSize, 0.0f);

    // -------------------------------------------------------------
    // 创建 ACL Tensors
    // -------------------------------------------------------------
    ret = CreateAclTensor(varHostData, tensorShape, &varAddr, aclDataType::ACL_FLOAT, &var);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(mHostData, tensorShape, &mAddr, aclDataType::ACL_FLOAT, &m);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(vHostData, tensorShape, &vAddr, aclDataType::ACL_FLOAT, &v);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(gradHostData, tensorShape, &gradAddr, aclDataType::ACL_FLOAT, &grad);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // 对于 OpDef 中的标量变量(Shape=1)
    ret = CreateAclTensor(beta1PowerHostData, scalarShape, &beta1PowerAddr, aclDataType::ACL_FLOAT, &beta1_power);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(beta2PowerHostData, scalarShape, &beta2PowerAddr, aclDataType::ACL_FLOAT, &beta2_power);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(lrHostData, scalarShape, &lrAddr, aclDataType::ACL_FLOAT, &lr);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(wdHostData, scalarShape, &wdAddr, aclDataType::ACL_FLOAT, &weight_decay);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(beta1HostData, scalarShape, &beta1Addr, aclDataType::ACL_FLOAT, &beta1);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(beta2HostData, scalarShape, &beta2Addr, aclDataType::ACL_FLOAT, &beta2);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(epsHostData, scalarShape, &epsAddr, aclDataType::ACL_FLOAT, &epsilon);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // max_grad_norm 注册为了 OPTIONAL，且当前测试用例 amsgrad 为 false，传入 nullptr 即可
    max_grad_norm = nullptr; 

    // 创建输出 Tensors
    ret = CreateAclTensor(varOutHostData, tensorShape, &varOutAddr, aclDataType::ACL_FLOAT, &var_out);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(mOutHostData, tensorShape, &mOutAddr, aclDataType::ACL_FLOAT, &m_out);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(vOutHostData, tensorShape, &vOutAddr, aclDataType::ACL_FLOAT, &v_out);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // 设置 Attr
    bool amsgrad = false;
    bool maximize = false;

    // -------------------------------------------------------------
    // 3. 调用 CANN ACLNN 算子库 API
    // -------------------------------------------------------------
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    // 第一段接口：计算 workspace 大小 (严格按照 OpDef 的 Input -> Attr -> Output 顺序)
    ret = aclnnApplyAdamWGetWorkspaceSize(
        var, m, v, beta1_power, beta2_power, lr, weight_decay, 
        beta1, beta2, epsilon, grad, max_grad_norm, 
        amsgrad, maximize, 
        var_out, m_out, v_out,
        &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnApplyAdamWGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);

    // 分配 workspace
    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }

    // 第二段接口：下发执行任务
    ret = aclnnApplyAdamW(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnApplyAdamW failed. ERROR: %d\n", ret); return ret);

    // 4. 同步流，等待硬件执行完毕
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    // -------------------------------------------------------------
    // 5. 将结果从 Device 拷贝回 Host 并验证
    // -------------------------------------------------------------
    std::vector<float> resultVarOut(tensorSize, 0.0f);
    std::vector<float> resultMOut(tensorSize, 0.0f);
    std::vector<float> resultVOut(tensorSize, 0.0f);

    ret = aclrtMemcpy(resultVarOut.data(), resultVarOut.size() * sizeof(float), varOutAddr, tensorSize * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy var_out failed.\n"); return ret);
    ret = aclrtMemcpy(resultMOut.data(), resultMOut.size() * sizeof(float), mOutAddr, tensorSize * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy m_out failed.\n"); return ret);
    ret = aclrtMemcpy(resultVOut.data(), resultVOut.size() * sizeof(float), vOutAddr, tensorSize * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy v_out failed.\n"); return ret);

    LOG_PRINT("=== ApplyAdamW Test Results ===\n");
    LOG_PRINT("Sample results (first 5 elements):\n");
    for (int i = 0; i < 5 && i < tensorSize; i++) {
        LOG_PRINT("  [%d] grad=%.6f, var_old: %.6f -> var_new: %.6f (delta=%.6f)\n",
                  i, gradHostData[i], varHostData[i], resultVarOut[i], resultVarOut[i] - varHostData[i]);
    }

    // 验证参数确实被更新了
    bool paramUpdated = false;
    for (int i = 0; i < tensorSize; i++) {
        if (std::abs(resultVarOut[i] - varHostData[i]) > 1e-6f) {
            paramUpdated = true;
            break;
        }
    }
    LOG_PRINT("\nValidation: %s\n", paramUpdated ? "PASS - Parameters were updated" : "FAIL - Parameters not updated");

    // -------------------------------------------------------------
    // 6. 释放资源
    // -------------------------------------------------------------
    aclDestroyTensor(var); aclDestroyTensor(m); aclDestroyTensor(v); aclDestroyTensor(grad);
    aclDestroyTensor(beta1_power); aclDestroyTensor(beta2_power); aclDestroyTensor(lr); aclDestroyTensor(weight_decay);
    aclDestroyTensor(beta1); aclDestroyTensor(beta2); aclDestroyTensor(epsilon);
    aclDestroyTensor(var_out); aclDestroyTensor(m_out); aclDestroyTensor(v_out);

    aclrtFree(varAddr); aclrtFree(mAddr); aclrtFree(vAddr); aclrtFree(gradAddr);
    aclrtFree(beta1PowerAddr); aclrtFree(beta2PowerAddr); aclrtFree(lrAddr); aclrtFree(wdAddr);
    aclrtFree(beta1Addr); aclrtFree(beta2Addr); aclrtFree(epsAddr);
    aclrtFree(varOutAddr); aclrtFree(mOutAddr); aclrtFree(vOutAddr);

    if (workspaceSize > 0) aclrtFree(workspaceAddr);
    
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();

    LOG_PRINT("\n=== ApplyAdamW Test Completed Successfully ===\n");
    return 0;
}