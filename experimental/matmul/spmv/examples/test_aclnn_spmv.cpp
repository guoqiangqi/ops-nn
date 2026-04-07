/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <vector>
#include <random>
#include "acl/acl.h"
#include "aclnn_spmv.h"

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


template <typename T>
void GenerateRandomCSR(uint32_t numRows, uint32_t numCols, float sparsity,
                       std::vector<uint32_t>& rowPtr,
                       std::vector<uint32_t>& colIdx,
                       std::vector<T>& vals, 
                       std::vector<T>& x) 
{
    // 清空输出容器
    rowPtr.clear();
    colIdx.clear();
    vals.clear();
    x.clear();

    // CSR 的 rowPtr 第一个元素永远是 0
    rowPtr.push_back(0);

    // 设置随机数引擎
    std::random_device rd;
    std::mt19937 gen(rd());
    
    // 生成 0.0 到 1.0 的概率分布，用于决定是否为非零元素
    std::uniform_real_distribution<float> probDis(0.0f, 1.0f);
    // 生成非零元素的值的分布（比如 -5.0 到 5.0 之间）
    std::uniform_real_distribution<float> valDis(-5.0f, 5.0f);

    // float density = 1.0f - sparsity; // 密度 = 1 - 稀疏度
    uint32_t currentNnz = 0;         // 记录当前的非零元素总数

    for (uint32_t i = 0; i < numRows; ++i) {
        for (uint32_t j = 0; j < numCols; ++j) {
            if(i==0){
                x.push_back(static_cast<T>(valDis(gen)));
            }
            // 如果生成的随机概率小于密度，则生成一个非零元素
            if (probDis(gen) < sparsity) {
                colIdx.push_back(j);
                vals.push_back(static_cast<T>(valDis(gen)));
                currentNnz++;
            }
        }
        // 当前行遍历结束，将当前的非零元素总数压入 rowPtr
        rowPtr.push_back(currentNnz);
    }

    std::cout << "[INFO] Generate CSR Matrix Success!" << std::endl;
    std::cout << "[INFO] Shape: (" << numRows << ", " << numCols << "), Sparsity: " << sparsity << std::endl;
    std::cout << "[INFO] Total Non-Zeros (NNZ): " << currentNnz << std::endl;
}

template <typename T>
std::vector<T> SpmvCpu(const std::vector<uint32_t>& rowPtr, const std::vector<uint32_t>& colIdx, const std::vector<T>& vals, const std::vector<T>& x){
    uint32_t M = rowPtr.size() -1;
    std::vector<T> y(M);
    for(int i=0; i<M; i++){
        T sum = 0;
        for(int j=rowPtr[i]; j<rowPtr[i+1]; j++){
            sum += vals[j] * x[colIdx[j]];
        }
        y[i] =sum;
    }
    return y;
}

template <typename T>
bool VectorsEqual(const std::vector<T>& a, const std::vector<T>& b, double eps = 1e-9) {
    if (a.size() != b.size()) { return false; }
    for (int i = 0; i < a.size(); i++) {
        if (std::fabs(a[i] - b[i]) > eps) return false;
    }
    return true;
}

int64_t GetShapeSize(const std::vector<int64_t>& shape)
{
    int64_t shapeSize = 1;
    for (auto i : shape) {
        shapeSize *= i;
    }
    return shapeSize;
}

template <typename T>
std::vector<T> GetPrintOutResult(std::vector<int64_t>& shape, void** deviceAddr)
{
    // If you want to print more data, please modify the code.
    auto size = GetShapeSize(shape);
    std::vector<T> resultData(size, 0);
    auto ret = aclrtMemcpy(
        resultData.data(), resultData.size() * sizeof(resultData[0]), *deviceAddr, size * sizeof(resultData[0]),
        ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return resultData);
    LOG_PRINT("Notice: Only printing the first 10 elements. If you need to print more, please modify the code.\n");
    for (int64_t i = 0; i < std::min(size, static_cast<int64_t>(10)); i++) {
        if(std::is_same<T, float>::value){
            LOG_PRINT("result[%ld] is: %f\n", i, resultData[i]);
        }
        else if(std::is_same<T, int32_t>::value){
            LOG_PRINT("result[%ld] is: %d\n", i, resultData[i]);
        }
        else{
            LOG_PRINT("Not supported type!");
        }
    }
    return resultData;
}

int Init(int32_t deviceId, aclrtStream* stream)
{
    // 固定写法，初始化
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
    return 0;
}

template <typename T>
int CreateAclTensor(
    const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr, aclDataType dataType,
    aclTensor** tensor)
{
    auto size = GetShapeSize(shape) * sizeof(T);
    // 2. 申请device侧内存
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    // 3. 调用aclrtMemcpy将host侧数据拷贝到device侧内存上
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

    // 计算连续tensor的strides
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    // 调用aclCreateTensor接口创建aclTensor
    *tensor = aclCreateTensor(
        shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(),
        *deviceAddr);

    if (*tensor == nullptr) {
        LOG_PRINT("aclCreateTensor failed.\n");
        aclrtFree(*deviceAddr);
        *deviceAddr = nullptr;
        return -1;
    }
    return 0;
}

template <typename T>
int Test(int64_t M, int64_t N, float sparsity, aclDataType dataType){
    std::vector<uint32_t> rowPtrCpu, colIdxCpu;
    std::vector<T> valsCpu, xCpu;
    GenerateRandomCSR<T>(M, N, sparsity, rowPtrCpu, colIdxCpu, valsCpu, xCpu);
    std::vector<T> golden = SpmvCpu(rowPtrCpu, colIdxCpu, valsCpu, xCpu);
    for(int i=0; i<std::min(M, static_cast<int64_t>(10)); i++){ 
        std::cout<<"golden["<<i<<"]="<<golden[i]<<"\n";
    }

    // 1. 调用acl进行device/stream初始化
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    // 2. 构造输入与输出，需要根据API的接口自定义构造
    aclTensor* rowPtr = nullptr;
    void* rowPtrDeviceAddr = nullptr;
    // 当前样例算子未进行shape、dtype全泛化，其他输入场景可能存在不支持情况
    std::vector<int64_t> rowPtrShape = {rowPtrCpu.size()};
    std::vector<uint32_t> rowPtrHostData = rowPtrCpu;
    ret = CreateAclTensor(rowPtrHostData, rowPtrShape, &rowPtrDeviceAddr, aclDataType::ACL_UINT32, &rowPtr);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    aclTensor* colIdx = nullptr;
    void* colIdxDeviceAddr = nullptr;
    std::vector<int64_t> colIdxShape = {colIdxCpu.size()};
    std::vector<uint32_t> colIdxHostData = colIdxCpu;
    ret = CreateAclTensor(colIdxHostData, colIdxShape, &colIdxDeviceAddr, aclDataType::ACL_UINT32, &colIdx);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    aclTensor* vals = nullptr;
    void* valsDeviceAddr = nullptr;
    std::vector<int64_t> valsShape = {valsCpu.size()};
    std::vector<T> valsHostData = valsCpu;
    ret = CreateAclTensor(valsHostData, valsShape, &valsDeviceAddr, dataType, &vals);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    aclTensor* x = nullptr;
    void* xDeviceAddr = nullptr;
    std::vector<int64_t> xShape = {xCpu.size()};
    std::vector<T> xHostData = xCpu;
    ret = CreateAclTensor(xHostData, xShape, &xDeviceAddr, dataType, &x);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    aclTensor* out = nullptr;
    void* outDeviceAddr = nullptr;
    std::vector<int64_t> outShape = {M};
    std::vector<T> outHostData(M, 0);
    ret = CreateAclTensor(outHostData, outShape, &outDeviceAddr, dataType, &out);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // 3. 调用CANN算子库API，需要修改为具体的Api名称
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor;

    // 4. 调用aclnnAddExample第一段接口
    ret = aclnnSpmvGetWorkspaceSize(rowPtr, colIdx, vals, x, out, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnSpmvGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);

    // 根据第一段接口计算出的workspaceSize申请device内存
    void* workspaceAddr = nullptr;
    if (workspaceSize > static_cast<uint64_t>(0)) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }

    // 5. 调用aclnnAddExample第二段接口
    ret = aclnnSpmv(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnSpmvExample failed. ERROR: %d\n", ret); return ret);

    // 6. （固定写法）同步等待任务执行结束
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    // 7. 获取输出的值，将device侧内存上的结果拷贝至host侧，需要根据具体API的接口定义修改
    std::vector<T> ResultData = GetPrintOutResult<T>(outShape, &outDeviceAddr);

    // 8. 精度验证
    bool checkRst = VectorsEqual<T>(ResultData, golden, 1e-2);
    if(checkRst){printf("Recision check passed!\n");}
    else{printf("Recision check failed!\n");}

    // 9. 释放aclTensor，需要根据具体API的接口定义修改
    aclDestroyTensor(rowPtr);
    aclDestroyTensor(colIdx);
    aclDestroyTensor(vals);
    aclDestroyTensor(x);
    aclDestroyTensor(out);

    // 10. 释放device资源
    aclrtFree(rowPtrDeviceAddr);
    aclrtFree(colIdxDeviceAddr);
    aclrtFree(valsDeviceAddr);
    aclrtFree(xDeviceAddr);
    aclrtFree(outDeviceAddr);
    if (workspaceSize > static_cast<uint64_t>(0)) {
        aclrtFree(workspaceAddr);
    }
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);

    // 11. acl去初始化
    aclFinalize();

    return 0;
}

int main()
{
    int64_t M = 1024;
    int64_t N = 512;
    float sparsity = 0.1;
    Test<float>(M, N, sparsity, aclDataType::ACL_FLOAT);
    Test<int32_t>(M, N, sparsity, aclDataType::ACL_INT32);
    return 0;
}