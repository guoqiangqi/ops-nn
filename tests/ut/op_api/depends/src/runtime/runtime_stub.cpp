#include "ut_stub.h"
#include "acl/acl.h"
#include "acl/acl_rt.h"
#include <iostream>

using namespace std;
char aclSocVersion[128U] = "Ascend910A";
extern "C" {
rtError_t rtGetSocVersion(char *version, const uint32_t maxLen)
{
    if (UtMock::GetInstance().Delegated()) {
        return UtMock::GetInstance().rtGetSocVersion(version, maxLen);
    } else {
        return 507000;
    }
}
const char* aclrtGetSocName(){
    if (UtMock::GetInstance().Delegated()) {
        (void)UtMock::GetInstance().rtGetSocVersion(aclSocVersion, 128U);
        return aclSocVersion;
    } else {
        return aclSocVersion;
    }
}

aclError aclrtMalloc(void **devPtr, size_t size, aclrtMemMallocPolicy policy)
{
    return 0;
}

aclError aclrtMemcpy(void *dst, size_t destMax, const void *src, size_t count, aclrtMemcpyKind kind)
{
    if (kind != ACL_MEMCPY_DEVICE_TO_HOST) {
        memcpy(dst, src, count);
    } else if (destMax == 75 * 1024 * 1024 && count == 75 * 1024 * 1024) {
        memcpy(dst, src, count);
    } else if (std::getenv("MEMCPY_ENV") != nullptr) {
        memcpy(dst, src, count);
    } 
    return 0;
}
aclError aclrtSynchronizeStream(aclrtStream stream)
{
    return 0;
}
aclError aclrtFree(void *devPtr)
{
    delete[] (uint8_t *)devPtr;
    return 0;
}
aclError aclrtMemcpyAsync(void *dst, size_t destMax, const void *src, size_t count, aclrtMemcpyKind kind,
    aclrtStream stream)
{
    return 0;
}

aclError aclrtGetThreadLastTaskId(uint32_t *taskId)
{
    return 0;
}
aclError aclrtStreamGetId(aclrtStream stream, int32_t *streamId)
{
    return 0;
}
aclError aclrtGetDevice(int32_t *deviceId)
{
    *deviceId = 0;
    return 0;
}
aclError aclrtCtxGetSysParamOpt(aclSysParamOpt opt, int64_t *value)
{
    if (opt == ACL_OPT_DETERMINISTIC) {
        *value = 0;
    } else if (opt == SYS_OPT_ENABLE_DEBUG_KERNEL) {
        *value = 1;
    }
    return 0;
}
aclError aclrtGetDeviceSatMode(aclrtFloatOverflowMode *floatOverflowMode)
{
    *floatOverflowMode = ACL_RT_OVERFLOW_MODE_SATURATION;
    return 0;
}

aclError aclrtMallocWithCfg(void **devPtr, size_t size, aclrtMemMallocPolicy policy, aclrtMallocConfig *cfg)
{
    *devPtr = new uint8_t[size];
    memset_s(*devPtr, size, 0, size);
    return 0;
}

aclError aclrtRecordEvent(aclrtEvent event, aclrtStream stream)
{
    return 0;
}
aclError aclrtStreamWaitEvent(aclrtStream stream, aclrtEvent event)
{
    return 0;
}
aclError aclrtResetEvent(aclrtEvent event, aclrtStream stream)
{
    return 0;
}

rtError_t rtGetDeviceInfo(uint32_t device_id, int32_t module_type, int32_t info_type, int64_t *val)
{
    if (UtMock::GetInstance().Delegated()) {
        return UtMock::GetInstance().rtGetDeviceInfo(device_id, module_type, info_type, val);
    } else {
        return 507000;
    }
}

rtError_t rtCtxGetDevice(int32_t *device)
{
    return 0;
//    if (UtMock::GetInstance().Delegated()) {
//        return UtMock::GetInstance().rtCtxGetDevice(device);
//    } else {
//        return 507000;
//    }
}

rtError_t rtGetDevice(int32_t *device)
{
    if (UtMock::GetInstance().Delegated()) {
        return UtMock::GetInstance().rtGetDevice(device);
    } else {
        return 507000;
    }
}

rtError_t rtGetDevicePhyIdByIndex(uint32_t device_id, uint32_t *phy_id)
{
    if (UtMock::GetInstance().Delegated()) {
        return UtMock::GetInstance().rtGetDevicePhyIdByIndex(device_id, phy_id);
    } else {
        return 507000;
    }
}

rtError_t rtAicpuKernelLaunchExWithArgs(const uint32_t kernelType, const char * const opName,
                                        const uint32_t blockDim, const rtAicpuArgsEx_t *argsInfo,
                                        rtSmDesc_t * const smDesc, const rtStream_t stm,
                                        const uint32_t flags)
{
    if (UtMock::GetInstance().Delegated()) {
        return UtMock::GetInstance().rtAicpuKernelLaunchExWithArgs(kernelType, opName, blockDim,
                                                                argsInfo, smDesc, stm, flags);
    } else {
        return 507000;
    }
}

rtError_t rtKernelLaunchEx([[maybe_unused]] void* args, [[maybe_unused]] uint32_t argsSize,
                           [[maybe_unused]] uint32_t flags, [[maybe_unused]] rtStream_t stm)
{
    return RT_ERROR_NONE;
}

rtError_t rtsBinaryLoadFromFile([[maybe_unused]] const char * const binPath, [[maybe_unused]] const rtLoadBinaryConfig_t *const optionalCfg,
    [[maybe_unused]] rtBinHandle *binHandle)
{
    if (UtMock::GetInstance().Delegated()) {
        return UtMock::GetInstance().rtsBinaryLoadFromFile(binPath, optionalCfg, binHandle);
    } else {
        return 507000;
    }
}

rtError_t rtsFuncGetByName([[maybe_unused]] const rtBinHandle binHandle, [[maybe_unused]] const char *kernelName,
    [[maybe_unused]] rtFuncHandle *funcHandle)
{
    if (UtMock::GetInstance().Delegated()) {
        return UtMock::GetInstance().rtsFuncGetByName(binHandle, kernelName, funcHandle);
    } else {
        return 507000;
    }
}

rtError_t rtsLaunchCpuKernel([[maybe_unused]] const rtFuncHandle funcHandle, [[maybe_unused]]  const uint32_t blockDim,
    [[maybe_unused]] rtStream_t st, [[maybe_unused]] const rtKernelLaunchCfg_t *cfg, [[maybe_unused]] rtCpuKernelArgs_t *argsInfo)
{
    if (UtMock::GetInstance().Delegated()) {
        return UtMock::GetInstance().rtsLaunchCpuKernel(funcHandle, blockDim, st, cfg, argsInfo);
    } else {
        return 507000;
    }
}

aclError aclrtBinaryLoadFromFile([[maybe_unused]] const char* binPath, [[maybe_unused]] aclrtBinaryLoadOptions *options,
    [[maybe_unused]] aclrtBinHandle *binHandle)
{
    aclrtBinHandle tmp_binHandle = nullptr;
    *binHandle = &tmp_binHandle;
    return RT_ERROR_NONE;
}

aclError aclrtBinaryGetFunction([[maybe_unused]] const aclrtBinHandle binHandle, [[maybe_unused]] const char *kernelName,
    [[maybe_unused]] aclrtFuncHandle *funcHandle)
{
    aclrtFuncHandle tmp_funcHandle = nullptr;
    *funcHandle = &tmp_funcHandle;
    return RT_ERROR_NONE;
}
}

rtError_t UtStub::rtGetSocVersion([[maybe_unused]] char *version, [[maybe_unused]] const uint32_t maxLen)
{
    return RT_ERROR_NONE;
}

rtError_t UtStub::rtGetDeviceInfo([[maybe_unused]] uint32_t device_id, [[maybe_unused]] int32_t module_type,
                                  [[maybe_unused]] int32_t info_type, [[maybe_unused]] int64_t *val)
{
    return RT_ERROR_NONE;
}

rtError_t UtStub::rtCtxGetDevice([[maybe_unused]] int32_t *device)
{
    return RT_ERROR_NONE;
}

rtError_t UtStub::rtGetDevice([[maybe_unused]] int32_t *device)
{
    return RT_ERROR_NONE;
}

rtError_t UtStub::rtGetDevicePhyIdByIndex([[maybe_unused]] uint32_t device_id, uint32_t *phy_id)
{
    return RT_ERROR_NONE;
}

rtError_t UtStub::rtAicpuKernelLaunchExWithArgs([[maybe_unused]] const uint32_t kernelType,
                                                [[maybe_unused]] const char *const opName,
                                                [[maybe_unused]] const uint32_t blockDim,
                                                [[maybe_unused]] const rtAicpuArgsEx_t *argsInfo,
                                                [[maybe_unused]] rtSmDesc_t *const smDesc,
                                                [[maybe_unused]]  const rtStream_t stm,
                                                [[maybe_unused]] const uint32_t flags)
{
    return RT_ERROR_NONE;
}

rtError_t UtStub::rtsBinaryLoadFromFile([[maybe_unused]] const char * const binPath, [[maybe_unused]] const rtLoadBinaryConfig_t *const optionalCfg,
    [[maybe_unused]] rtBinHandle *binHandle)
{
    return RT_ERROR_NONE;
}

rtError_t UtStub::rtsFuncGetByName([[maybe_unused]] const rtBinHandle binHandle, [[maybe_unused]] const char *kernelName,
    [[maybe_unused]] rtFuncHandle *funcHandle)
{
    return RT_ERROR_NONE;
}


rtError_t UtStub::rtsLaunchCpuKernel([[maybe_unused]] const rtFuncHandle funcHandle, [[maybe_unused]]  const uint32_t blockDim,
    [[maybe_unused]] rtStream_t st, [[maybe_unused]] const rtKernelLaunchCfg_t *cfg, [[maybe_unused]] rtCpuKernelArgs_t *argsInfo)
{
    return RT_ERROR_NONE;
}

string UtStub::GetSoFilePath() {
    return "";
}
