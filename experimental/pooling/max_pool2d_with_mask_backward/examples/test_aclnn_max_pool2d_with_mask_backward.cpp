/**
 * Copyright (c) 2026 linfengxu.
 * Licensed under CANN Open Software License Agreement Version 2.0.
 * See LICENSE in the repository root for terms and disclaimers.
 */
#include <acl/acl.h>
#include "aclnn_max_pool2d_with_mask_backward.h"
#include <cstdint>
#include <cstring>
#include <dlfcn.h>
#include <iostream>
#include <stdexcept>
#include <vector>

static void Check(int status)
{
    if (status) throw std::runtime_error(std::to_string(status));
}
struct Tensor {
    void* data = nullptr;
    aclTensor* tensor = nullptr;
    size_t bytes;
    Tensor(std::vector<int64_t> shape, aclDataType dtype, const void* host, size_t size) : bytes(size)
    {
        std::vector<int64_t> strides(shape.size(), 1);
        for (int i = static_cast<int>(shape.size()) - 2; i >= 0; --i) strides[i] = strides[i+1] * shape[i+1];
        Check(aclrtMalloc(&data, bytes, ACL_MEM_MALLOC_HUGE_FIRST));
        Check(aclrtMemcpy(data, bytes, host, bytes, ACL_MEMCPY_HOST_TO_DEVICE));
        tensor = aclCreateTensor(shape.data(), shape.size(), dtype, strides.data(), 0, ACL_FORMAT_ND,
                                 shape.data(), shape.size(), data);
        if (!tensor) throw std::runtime_error("aclCreateTensor");
    }
    ~Tensor() { if (tensor) aclDestroyTensor(tensor); if (data) aclrtFree(data); }
    Tensor(const Tensor&) = delete;
};
int main()
{
    aclrtStream stream = nullptr;
    void* workspace = nullptr;
    std::vector<aclIntArray*> attrs;
    bool initialized = false, deviceSet = false;
    int result = 0;
    try {
        Check(aclInit(nullptr)); initialized = true;
        Check(aclrtSetDevice(0)); deviceSet = true;
        Check(aclrtCreateStream(&stream));
        // 2x2 overlapping windows over a 3x3 input. All select input position 4.
        std::vector<float> x{0,1,2,3,9,4,5,6,7}, go{1,2,-3,4}, zeros(9,0);
        std::vector<int8_t> mask(4*64,0);
        std::vector<int32_t> index(4,4);
        std::memcpy(mask.data(),index.data(),index.size()*sizeof(int32_t));
        Tensor self({1,1,3,3}, ACL_FLOAT, x.data(), x.size()*4);
        Tensor gradOut({1,1,2,2}, ACL_FLOAT, go.data(), go.size()*4);
        Tensor indices({1,1,4,64}, ACL_INT8, mask.data(), mask.size());
        Tensor gradIn({1,1,3,3}, ACL_FLOAT, zeros.data(), zeros.size()*4);
        for (int64_t value : {2,1,0,1}) {
            int64_t values[2]{value,value};
            attrs.push_back(aclCreateIntArray(values,2));
            if (!attrs.back()) throw std::runtime_error("aclCreateIntArray");
        }
        Dl_info info{};
        dladdr(dlsym(RTLD_DEFAULT,"aclnnMaxPool2dWithMaskBackwardGetWorkspaceSize"),&info);
        std::cout << "api_library=" << (info.dli_fname ? info.dli_fname : "unknown") << std::endl;
        if (!info.dli_fname || !std::strstr(info.dli_fname,"libcust_opapi.so"))
            throw std::runtime_error("expected the custom API library");
        uint64_t workspaceSize = 0; aclOpExecutor* executor = nullptr;
        Check(aclnnMaxPool2dWithMaskBackwardGetWorkspaceSize(gradOut.tensor,self.tensor,indices.tensor,
            attrs[0],attrs[1],attrs[2],attrs[3],false,gradIn.tensor,&workspaceSize,&executor));
        if(workspaceSize) Check(aclrtMalloc(&workspace,workspaceSize,ACL_MEM_MALLOC_HUGE_FIRST));
        Check(aclnnMaxPool2dWithMaskBackward(workspace,workspaceSize,executor,stream));
        Check(aclrtSynchronizeStream(stream));
        Check(aclrtMemcpy(zeros.data(),zeros.size()*4,gradIn.data,zeros.size()*4,ACL_MEMCPY_DEVICE_TO_HOST));
        for(size_t i=0;i<zeros.size();++i) if(zeros[i] != (i==4 ? 4.0f : 0.0f))
            throw std::runtime_error("gradient mismatch at " + std::to_string(i));
        std::cout << "PASS: custom FP32 overlapping gradient equals the independent reference" << std::endl;
    } catch(const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << std::endl;
        const char* detail = aclGetRecentErrMsg();
        if(detail) std::cerr << detail << std::endl;
        result = 1;
    }
    for(auto* attr : attrs) if(attr) aclDestroyIntArray(attr);
    if(workspace) aclrtFree(workspace);
    if(stream) aclrtDestroyStream(stream);
    if(deviceSet) aclrtResetDevice(0);
    if(initialized) aclFinalize();
    return result;
}
