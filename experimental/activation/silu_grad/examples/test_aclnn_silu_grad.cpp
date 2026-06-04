/**
* Copyright (c) 2026 Huawei Technologies Co., Ltd.
* This program is free software, you can redistribute it and/or modify it under the terms and conditions of
* CANN Open Software License Agreement Version 2.0 (the "License")
* Please refer to the License for details. You may not use this file except in compliance with the License.
* THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
* INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
* See LICENSE in the root of the software repository for the full text of the License.
*/

 #include <cmath>
 #include <cstdio>
 #include <cstring>
 #include <iomanip>
 #include <iostream>
 #include <vector>
 
 #include "acl/acl.h"
 #include "aclnn_silu_grad.h"
 
 #define CHECK_ACL_RET(expr)                                                       \
     do {                                                                          \
         auto _ret = (expr);                                                       \
         if (_ret != ACL_SUCCESS) {                                                \
             std::printf("ACL call failed, ret=%d at line %d\n", _ret, __LINE__); \
             return false;                                                         \
         }                                                                         \
     } while (0)
 
 namespace {
 bool gIsDevice = false;
 
 struct OperatorDesc {
     std::vector<aclTensorDesc*> inputDesc;
     std::vector<aclTensorDesc*> outputDesc;
 
     ~OperatorDesc()
     {
         for (auto* desc : inputDesc) {
             aclDestroyTensorDesc(desc);
         }
         for (auto* desc : outputDesc) {
             aclDestroyTensorDesc(desc);
         }
     }
 
     OperatorDesc& AddInputTensorDesc(aclDataType dataType, int numDims, const int64_t* dims, aclFormat format)
     {
         inputDesc.emplace_back(aclCreateTensorDesc(dataType, numDims, dims, format));
         return *this;
     }
 
     OperatorDesc& AddOutputTensorDesc(aclDataType dataType, int numDims, const int64_t* dims, aclFormat format)
     {
         outputDesc.emplace_back(aclCreateTensorDesc(dataType, numDims, dims, format));
         return *this;
     }
 };
 
 class OpRunner {
 public:
     explicit OpRunner(OperatorDesc* opDesc) : opDesc_(opDesc)
     {
         numInputs_ = opDesc_->inputDesc.size();
         numOutputs_ = opDesc_->outputDesc.size();
     }
 
     ~OpRunner()
     {
         for (size_t i = 0; i < inputTensor_.size(); ++i) {
             aclDestroyTensor(inputTensor_[i]);
             aclDestroyDataBuffer(inputBuffers_[i]);
             aclrtFree(devInputs_[i]);
             if (gIsDevice) {
                 aclrtFree(hostInputs_[i]);
             } else {
                 aclrtFreeHost(hostInputs_[i]);
             }
         }
         for (size_t i = 0; i < outputTensor_.size(); ++i) {
             aclDestroyTensor(outputTensor_[i]);
             aclDestroyDataBuffer(outputBuffers_[i]);
             aclrtFree(devOutputs_[i]);
             if (gIsDevice) {
                 aclrtFree(hostOutputs_[i]);
             } else {
                 aclrtFreeHost(hostOutputs_[i]);
             }
         }
     }
 
     bool Init()
     {
         for (size_t i = 0; i < numInputs_; ++i) {
             size_t size = aclGetTensorDescSize(opDesc_->inputDesc[i]);
             void* devMem = nullptr;
             CHECK_ACL_RET(aclrtMalloc(&devMem, size, ACL_MEM_MALLOC_NORMAL_ONLY));
             devInputs_.push_back(devMem);
             inputBuffers_.push_back(aclCreateDataBuffer(devMem, size));
 
             void* hostMem = nullptr;
             if (gIsDevice) {
                 CHECK_ACL_RET(aclrtMalloc(&hostMem, size, ACL_MEM_MALLOC_NORMAL_ONLY));
             } else {
                 CHECK_ACL_RET(aclrtMallocHost(&hostMem, size));
             }
             hostInputs_.push_back(hostMem);
 
             auto shape = GetShape(opDesc_->inputDesc[i]);
             aclTensor* tensor = aclCreateTensor(
                 shape.data(),
                 shape.size(),
                 aclGetTensorDescType(opDesc_->inputDesc[i]),
                 nullptr,
                 0,
                 aclGetTensorDescFormat(opDesc_->inputDesc[i]),
                 shape.data(),
                 shape.size(),
                 devMem);
             if (tensor == nullptr) {
                 return false;
             }
             inputTensor_.push_back(tensor);
         }
 
         for (size_t i = 0; i < numOutputs_; ++i) {
             size_t size = aclGetTensorDescSize(opDesc_->outputDesc[i]);
             void* devMem = nullptr;
             CHECK_ACL_RET(aclrtMalloc(&devMem, size, ACL_MEM_MALLOC_NORMAL_ONLY));
             devOutputs_.push_back(devMem);
             outputBuffers_.push_back(aclCreateDataBuffer(devMem, size));
 
             void* hostMem = nullptr;
             if (gIsDevice) {
                 CHECK_ACL_RET(aclrtMalloc(&hostMem, size, ACL_MEM_MALLOC_NORMAL_ONLY));
             } else {
                 CHECK_ACL_RET(aclrtMallocHost(&hostMem, size));
             }
             hostOutputs_.push_back(hostMem);
 
             auto shape = GetShape(opDesc_->outputDesc[i]);
             aclTensor* tensor = aclCreateTensor(
                 shape.data(),
                 shape.size(),
                 aclGetTensorDescType(opDesc_->outputDesc[i]),
                 nullptr,
                 0,
                 aclGetTensorDescFormat(opDesc_->outputDesc[i]),
                 shape.data(),
                 shape.size(),
                 devMem);
             if (tensor == nullptr) {
                 return false;
             }
             outputTensor_.push_back(tensor);
         }
 
         return true;
     }
 
     template <typename T>
     T* GetInputBuffer(size_t index)
     {
         return reinterpret_cast<T*>(hostInputs_[index]);
     }
 
     template <typename T>
     T* GetOutputBuffer(size_t index)
     {
         return reinterpret_cast<T*>(hostOutputs_[index]);
     }
 
     size_t GetInputSize(size_t index) const
     {
         return aclGetTensorDescSize(opDesc_->inputDesc[index]);
     }
 
     size_t GetOutputSize(size_t index) const
     {
         return aclGetTensorDescSize(opDesc_->outputDesc[index]);
     }
 
     bool RunOp()
     {
         for (size_t i = 0; i < numInputs_; ++i) {
             auto size = GetInputSize(i);
             auto kind = gIsDevice ? ACL_MEMCPY_DEVICE_TO_DEVICE : ACL_MEMCPY_HOST_TO_DEVICE;
             CHECK_ACL_RET(aclrtMemcpy(devInputs_[i], size, hostInputs_[i], size, kind));
         }
 
         aclrtStream stream = nullptr;
         CHECK_ACL_RET(aclrtCreateStream(&stream));
 
         uint64_t workspaceSize = 0;
         aclOpExecutor* executor = nullptr;
         // SiluGrad 没有属性参数
         CHECK_ACL_RET(aclnnSiluGradGetWorkspaceSize(
             inputTensor_[0], inputTensor_[1], outputTensor_[0], &workspaceSize, &executor));
 
         void* workspace = nullptr;
         if (workspaceSize > 0) {
             CHECK_ACL_RET(aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_NORMAL_ONLY));
         }
 
         CHECK_ACL_RET(aclnnSiluGrad(workspace, workspaceSize, executor, stream));
         CHECK_ACL_RET(aclrtSynchronizeStreamWithTimeout(stream, 5000));
 
         for (size_t i = 0; i < numOutputs_; ++i) {
             auto size = GetOutputSize(i);
             auto kind = gIsDevice ? ACL_MEMCPY_DEVICE_TO_DEVICE : ACL_MEMCPY_DEVICE_TO_HOST;
             CHECK_ACL_RET(aclrtMemcpy(hostOutputs_[i], size, devOutputs_[i], size, kind));
         }
 
         if (workspace != nullptr) {
             aclrtFree(workspace);
         }
         aclrtDestroyStream(stream);
         return true;
     }
 
 private:
     static std::vector<int64_t> GetShape(const aclTensorDesc* desc)
     {
         std::vector<int64_t> shape;
         for (size_t i = 0; i < aclGetTensorDescNumDims(desc); ++i) {
             int64_t dim = 0;
             aclGetTensorDescDimV2(desc, i, &dim);
             shape.push_back(dim);
         }
         return shape;
     }
 
 private:
     OperatorDesc* opDesc_;
     size_t numInputs_ = 0;
     size_t numOutputs_ = 0;
     std::vector<void*> devInputs_;
     std::vector<void*> devOutputs_;
     std::vector<void*> hostInputs_;
     std::vector<void*> hostOutputs_;
     std::vector<aclDataBuffer*> inputBuffers_;
     std::vector<aclDataBuffer*> outputBuffers_;
     std::vector<aclTensor*> inputTensor_;
     std::vector<aclTensor*> outputTensor_;
 };
 
 bool InitResource()
 {
     CHECK_ACL_RET(aclInit(nullptr));
     CHECK_ACL_RET(aclrtSetDevice(0));
 
     aclrtRunMode runMode = ACL_HOST;
     CHECK_ACL_RET(aclrtGetRunMode(&runMode));
     gIsDevice = (runMode == ACL_DEVICE);
     return true;
 }
 
 void DestroyResource()
 {
     aclrtResetDevice(0);
     aclFinalize();
 }
 
 // 计算 golden 数据：dx = dy * sigmoid(x) * (1 + x * (1 - sigmoid(x)))
 float Sigmoid(float x)
 {
     return 1.0f / (1.0f + std::exp(-x));
 }
 
 std::vector<float> ComputeGolden(const std::vector<float>& dy, const std::vector<float>& x)
 {
     std::vector<float> golden(dy.size(), 0.0F);
     for (size_t i = 0; i < dy.size(); ++i) {
         float sig = Sigmoid(x[i]);
         float grad = sig * (1.0f + x[i] * (1.0f - sig));
         golden[i] = dy[i] * grad;
     }
     return golden;
 }
 } // namespace
 
 int main()
 {
     if (!InitResource()) {
         return 1;
     }
 
     std::vector<int64_t> shape = {20480};
     OperatorDesc opDesc;
     opDesc.AddInputTensorDesc(ACL_FLOAT16, shape.size(), shape.data(), ACL_FORMAT_ND)
         .AddInputTensorDesc(ACL_FLOAT16, shape.size(), shape.data(), ACL_FORMAT_ND)
         .AddOutputTensorDesc(ACL_FLOAT16, shape.size(), shape.data(), ACL_FORMAT_ND);
 
     OpRunner runner(&opDesc);
     if (!runner.Init()) {
         DestroyResource();
         return 1;
     }
 
     // 生成测试数据
     std::vector<float> dyFp32(shape[0]);
     std::vector<float> xFp32(shape[0]);
     for (size_t i = 0; i < dyFp32.size(); ++i) {
         dyFp32[i] = static_cast<float>((static_cast<int>(i % 17) - 8)) / 4.0F;
         xFp32[i] = static_cast<float>((static_cast<int>(i % 19) - 9)) / 4.0F;
     }
 
     auto* dy = runner.GetInputBuffer<aclFloat16>(0);
     auto* x = runner.GetInputBuffer<aclFloat16>(1);
     for (size_t i = 0; i < dyFp32.size(); ++i) {
         dy[i] = aclFloatToFloat16(dyFp32[i]);
         x[i] = aclFloatToFloat16(xFp32[i]);
     }
 
     if (!runner.RunOp()) {
         DestroyResource();
         return 1;
     }
 
     auto golden = ComputeGolden(dyFp32, xFp32);
     auto* output = runner.GetOutputBuffer<aclFloat16>(0);
     bool pass = true;
     for (size_t i = 0; i < golden.size(); ++i) {
         float actual = aclFloat16ToFloat(output[i]);
         float diff = std::fabs(actual - golden[i]);
         if (diff > 1e-3F) {
             std::printf("mismatch at %zu, expect=%f actual=%f diff=%f\n", i, golden[i], actual, diff);
             pass = false;
             break;
         }
     }
 
     DestroyResource();
     if (!pass) {
         return 1;
     }
 
     std::cout << "test pass" << std::endl;
     return 0;
 }