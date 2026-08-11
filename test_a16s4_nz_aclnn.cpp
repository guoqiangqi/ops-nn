/**
 * A16S4 INT4 NZ per-channel aclnn 直调演示
 */
#include <iostream>
#include <vector>
#include <cstring>
#include "acl/acl.h"
#include "aclnn_weight_quant_preprocess.h"

int main() {
    // 初始化 ACL
    aclInit(nullptr);
    aclrtSetDevice(0);

    // 参数设置
    int64_t K = 256;
    int64_t N = 128;
    aclDataType xDtype = ACL_FLOAT16;
    aclDataType weightDtype = ACL_INT4;
    aclDataType scaleDtype = ACL_FLOAT16;
    aclDataType xScaleDtype = ACL_DT_UNDEFINED;
    int64_t kGroupSize = 0;  // per-channel

    std::cout << "=== A16S4 INT4 NZ per-channel aclnn 直调 ===" << std::endl;
    std::cout << "K=" << K << ", N=" << N << std::endl;

    // 创建输入 tensor
    // weight: 物理存储用 UINT8, 逻辑类型是 INT4
    // shape=(K, N), 每字节存2个INT4, 所以物理存储是 K * N / 2 字节
    // 需要转置存储: stride = [1, K] (逻辑元素, 不是物理字节)
    std::vector<int64_t> weightShape = {K, N};
    std::vector<int64_t> weightStride = {1, K};  // 转置存储, stride 是逻辑元素
    std::vector<int64_t> weightStorageShape = {K, N / 2};  // INT4 物理存储 shape
    uint64_t weightSize = K * (N / 2);  // INT4: 每字节2个值
    void* weightHost = nullptr;
    aclrtMallocHost(&weightHost, weightSize);
    memset(weightHost, 0, weightSize);

    void* weightDevice = nullptr;
    aclrtMalloc(&weightDevice, weightSize, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMemcpy(weightDevice, weightSize, weightHost, weightSize, ACL_MEMCPY_HOST_TO_DEVICE);

    // 创建 tensor 时用 UINT8, 通过 weightDtype 参数指定实际是 INT4
    aclTensor* weight = aclCreateTensor(weightShape.data(), weightShape.size(),
                                         ACL_UINT8, weightStride.data(), 0,
                                         ACL_FORMAT_ND, weightStorageShape.data(), weightStorageShape.size(), weightDevice);

    std::cout << "weight created: shape=(" << weightShape[0] << "," << weightShape[1] 
              << "), stride=(" << weightStride[0] << "," << weightStride[1] 
              << "), dtype=" << weightDtype << ", size=" << weightSize << std::endl;

    // weightScale: FP16, shape=(N,)
    std::vector<int64_t> scaleShape = {N};
    std::vector<int64_t> scaleStride = {1};
    uint64_t scaleSize = N * 2;  // FP16 = 2 bytes
    void* scaleHost = nullptr;
    aclrtMallocHost(&scaleHost, scaleSize);
    memset(scaleHost, 0, scaleSize);

    void* scaleDevice = nullptr;
    aclrtMalloc(&scaleDevice, scaleSize, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMemcpy(scaleDevice, scaleSize, scaleHost, scaleSize, ACL_MEMCPY_HOST_TO_DEVICE);

    aclTensor* weightScale = aclCreateTensor(scaleShape.data(), scaleShape.size(),
                                              scaleDtype, scaleStride.data(), 0,
                                              ACL_FORMAT_ND, nullptr, 0, scaleDevice);

    std::cout << "weightScale created: shape=(" << scaleShape[0] 
              << "), stride=(" << scaleStride[0] 
              << "), dtype=" << scaleDtype << std::endl;

    // 创建输出 tensor
    // outWeight: INT4, NZ_C0_16, storage shape = (ceil(K/16), ceil(N/16), 16, 16)
    int64_t outK = (K + 15) / 16;
    int64_t outN = (N + 15) / 16;
    std::vector<int64_t> outWeightViewShape = {K, N};
    std::vector<int64_t> outWeightStorageShape = {outK, outN, 16, 16};
    std::vector<int64_t> outWeightViewStride = {N, 1};
    std::vector<int64_t> outWeightStorageStride = {outN * 16 * 16, 16 * 16, 16, 1};
    uint64_t outWeightSize = outK * outN * 16 * 16;  // uint8 字节数

    void* outWeightDevice = nullptr;
    aclrtMalloc(&outWeightDevice, outWeightSize, ACL_MEM_MALLOC_HUGE_FIRST);

    aclTensor* outWeight = aclCreateTensor(outWeightViewShape.data(), outWeightViewShape.size(),
                                            weightDtype, outWeightViewStride.data(), 0,
                                            ACL_FORMAT_FRACTAL_NZ_C0_16,
                                            outWeightStorageShape.data(), outWeightStorageShape.size(),
                                            outWeightDevice);

    std::cout << "outWeight created: viewShape=(" << outWeightViewShape[0] << "," << outWeightViewShape[1]
              << "), storageShape=(" << outWeightStorageShape[0] << "," << outWeightStorageShape[1] 
              << "," << outWeightStorageShape[2] << "," << outWeightStorageShape[3]
              << "), format=NZ_C0_16" << std::endl;

    // outWeightScale: FP16, shape=(N,)
    void* outScaleDevice = nullptr;
    aclrtMalloc(&outScaleDevice, scaleSize, ACL_MEM_MALLOC_HUGE_FIRST);

    aclTensor* outWeightScale = aclCreateTensor(scaleShape.data(), scaleShape.size(),
                                                 scaleDtype, scaleStride.data(), 0,
                                                 ACL_FORMAT_ND, nullptr, 0, outScaleDevice);

    // 可选输入设为 nullptr
    aclTensor* weightOffset = nullptr;
    aclTensor* bias = nullptr;
    aclTensor* outWeightOffset = nullptr;
    aclTensor* outBias = nullptr;

    // 获取 workspace
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus status = aclnnWeightQuantPreprocessGetWorkspaceSize(
        weight, weightScale, weightOffset, bias,
        xDtype, xScaleDtype, weightDtype, kGroupSize,
        outWeight, outWeightScale, outWeightOffset, outBias,
        &workspaceSize, &executor);

    if (status != ACL_SUCCESS) {
        std::cerr << "GetWorkspaceSize failed: " << status << std::endl;
        return 1;
    }
    std::cout << "workspaceSize=" << workspaceSize << std::endl;

    // 分配 workspace
    void* workspace = nullptr;
    if (workspaceSize > 0) {
        aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    }

    // 执行算子
    aclrtStream stream = nullptr;
    aclrtCreateStream(&stream);

    status = aclnnWeightQuantPreprocess(
        workspace, workspaceSize, executor, stream);

    if (status != ACL_SUCCESS) {
        std::cerr << "Execute failed: " << status << std::endl;
        return 1;
    }

    aclrtSynchronizeStream(stream);
    std::cout << "PASS: A16S4 INT4 NZ per-channel 执行成功" << std::endl;

    // 清理
    aclDestroyTensor(weight);
    aclDestroyTensor(weightScale);
    aclDestroyTensor(outWeight);
    aclDestroyTensor(outWeightScale);
    aclrtFree(weightDevice);
    aclrtFree(scaleDevice);
    aclrtFree(outWeightDevice);
    aclrtFree(outScaleDevice);
    if (workspace) aclrtFree(workspace);
    aclrtDestroyStream(stream);
    aclrtFreeHost(weightHost);
    aclrtFreeHost(scaleHost);
    aclrtResetDevice(0);
    aclFinalize();

    return 0;
}
