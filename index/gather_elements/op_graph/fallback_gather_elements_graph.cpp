/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file fallback_gather_elements_graph.cpp
 * \brief Fallback implementation of GatherElements operator to aclnnGather in graph execution mode.
 */

#include "log/log.h"
#include "log/error_code.h"
#include "aclnn/aclnn_base.h"
#include "exe_graph/runtime/op_execute_context.h"
#include "exe_graph/runtime/tensor.h"
#include "register/op_impl_registry.h"
#include <dlfcn.h>
#include <functional>
#include <tuple>
#include <type_traits>
#include <vector>
#include <unordered_map>
#include <typeinfo>

#if __has_include("runtime/base.h")
#include "runtime/base.h"
#else
#include "runtime/rt_external_base.h"
#endif

#ifdef __cplusplus
extern "C" {
#endif

namespace fallback {

using namespace ge;
using namespace gert;

static const size_t X_INDEX = 0;
static const size_t INDEX_INDEX = 1;
static const size_t Y_INDEX = 0;
static const size_t ATTR_DIM_INDEX = 0;

using aclOpExecutor = struct aclOpExecutor;
using aclTensor = struct aclTensor;

using _aclCreateTensor = aclTensor *(*)(const int64_t *viewDims, uint64_t viewDimsNum, aclDataType dataType,
                                        const int64_t *stride, int64_t offset, aclFormat format,
                                        const int64_t *storageDims, uint64_t storageDimsNum, void *tensorData);
using _aclDestroyTensor = int (*)(const aclTensor *tensor);
using ResetCacheThreadLocal = void (*)();

inline const char *GetOpApiLibName(void)
{
    return "libopapi.so";
}

inline const char *GetCustOpApiLibName(void)
{
    return "libcust_opapi.so";
}

inline void *GetOpApiLibHandler(const char *libName)
{
    auto handler = dlopen(libName, RTLD_LAZY);
    if (handler == nullptr) {
        OP_LOGW("aclnnfallback", "dlopen %s failed, error:%s.", libName, dlerror());
    }
    return handler;
}

inline void *GetOpApiFuncAddrInLib(void *handler, const char *libName, const char *apiName)
{
    auto funcAddr = dlsym(handler, apiName);
    if (funcAddr == nullptr) {
        OP_LOGW("aclnnfallback", "dlsym %s from %s failed, error:%s.", apiName, libName, dlerror());
    }
    return funcAddr;
}

inline void *GetAclnnAddrByApiName(const char *apiName)
{
    static const std::vector<std::string> libs = {"libaclnn_ops_infer.so", "libaclnn_ops_train.so",
                                                   "libaclnn_math.so", "libaclnn_rand.so", "libaclnn_sparse.so",
                                                   "libaclnn_fft.so"};
    for (const auto &libName : libs) {
        static auto libHandler = GetOpApiLibHandler(libName.c_str());
        if (libHandler != nullptr) {
            auto funcAddr = GetOpApiFuncAddrInLib(libHandler, libName.c_str(), apiName);
            if (funcAddr != nullptr) {
                return funcAddr;
            }
        }
    }
    OP_LOGE("aclnnfallback", "api %s can't find in any aclnn lib.", apiName);
    return nullptr;
}

inline void *GetOpApiFuncAddr(const char *apiName)
{
    static auto custOpApiHandler = GetOpApiLibHandler(GetCustOpApiLibName());
    if (custOpApiHandler != nullptr) {
        auto funcAddr = GetOpApiFuncAddrInLib(custOpApiHandler, GetCustOpApiLibName(), apiName);
        if (funcAddr != nullptr) {
            return funcAddr;
        }
    }

    static auto opApiHandler = GetOpApiLibHandler(GetOpApiLibName());
    if (opApiHandler != nullptr) {
        auto funcAddr = GetOpApiFuncAddrInLib(opApiHandler, GetOpApiLibName(), apiName);
        if (funcAddr != nullptr) {
            return funcAddr;
        }
    }
    OP_LOGD("aclnnfallback", "opapi lib is not exist, will use aclnn lib.");
    return GetAclnnAddrByApiName(apiName);
}

inline aclDataType GetConvertType(const gert::Tensor *geTensor)
{
    static const std::unordered_map<ge::DataType, aclDataType> dataTypeMap = {
        {DT_FLOAT, aclDataType::ACL_FLOAT},
        {DT_FLOAT16, aclDataType::ACL_FLOAT16},
        {DT_BF16, aclDataType::ACL_BF16},
        {DT_BOOL, aclDataType::ACL_BOOL},
        {DT_INT64, aclDataType::ACL_INT64},
        {DT_UINT64, aclDataType::ACL_UINT64},
        {DT_INT32, aclDataType::ACL_INT32},
        {DT_UINT32, aclDataType::ACL_UINT32},
        {DT_INT16, aclDataType::ACL_INT16},
        {DT_UINT16, aclDataType::ACL_UINT16},
        {DT_INT8, aclDataType::ACL_INT8},
        {DT_UINT8, aclDataType::ACL_UINT8},
        {DT_DOUBLE, aclDataType::ACL_DOUBLE}
    };
    auto dataTypeGe = geTensor->GetDataType();
    auto dataTypeIter = dataTypeMap.find(dataTypeGe);
    if (dataTypeIter != dataTypeMap.end()) {
        return dataTypeIter->second;
    }
    return aclDataType::ACL_FLOAT16;
}

inline aclTensor *ConvertType(const gert::Tensor *geTensor)
{
    if (geTensor == nullptr) {
        return nullptr;
    }

    static const auto aclCreateTensor = reinterpret_cast<_aclCreateTensor>(GetOpApiFuncAddr("aclCreateTensor"));
    OP_CHECK_IF(aclCreateTensor == nullptr, OP_LOGE("aclnnfallback", "aclCreateTensor nullptr"), return nullptr);

    void *deviceAddr = const_cast<void *>(geTensor->GetAddr());
    auto dataType = GetConvertType(geTensor);
    OP_LOGD("aclnnfallback", "aclCreateTensor: tensor type is %d", static_cast<int32_t>(dataType));

    auto gertShape = geTensor->GetStorageShape();
    std::vector<int64_t> shape;
    for (size_t i = 0; i < gertShape.GetDimNum(); ++i) {
        shape.push_back(gertShape.GetDim(i));
    }

    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    aclTensor *out = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0,
                                     aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(), deviceAddr);
    OP_CHECK_IF(out == nullptr, OP_LOGE("aclnnfallback", "out nullptr"), return nullptr);
    return out;
}

} // namespace fallback
#ifdef __cplusplus
} // extern "C"
#endif

// 模板不能具有 C 链接，需放在 extern "C" 块之外定义
namespace fallback {

template <typename T>
T ConvertType(T value)
{
    return value;
}

inline void Release(aclTensor *p)
{
    static const auto aclDestroyTensor = reinterpret_cast<_aclDestroyTensor>(GetOpApiFuncAddr("aclDestroyTensor"));
    OP_CHECK_IF(aclDestroyTensor == nullptr, OP_LOGE("aclnnfallback", "aclDestroyTensor is null"), return);
    aclDestroyTensor(p);
}

template <typename T>
void Release(T value)
{
    (void)value;
}

namespace std_utils {
template <std::size_t... Is>
struct index_sequence {};

template <std::size_t N, std::size_t... Is>
struct make_index_sequence_helper : make_index_sequence_helper<N - 1, N - 1, Is...> {};

template <std::size_t... Is>
struct make_index_sequence_helper<0, Is...> {
    using type = index_sequence<Is...>;
};

template <std::size_t N>
using make_index_sequence = typename make_index_sequence_helper<N>::type;
} // namespace std_utils

template <typename Tuple, std::size_t... I>
void CallRelease(Tuple t, std_utils::index_sequence<I...>)
{
    (void)std::initializer_list<int>{(Release(std::get<I>(t)), 0)...};
}

template <typename Tuple>
void ReleaseConvertTypes(Tuple &t)
{
    static constexpr auto size = std::tuple_size<Tuple>::value;
    CallRelease(t, std_utils::make_index_sequence<size>{});
}

template <typename... Ts>
auto ConvertTypes(Ts &...args) -> decltype(std::make_tuple(ConvertType(args)...))
{
    auto tp = std::make_tuple(ConvertType(args)...);
    return tp;
}

template <typename Function, typename Tuple, std::size_t... I>
auto call(Function f, Tuple t, std_utils::index_sequence<I...>) -> int
{
    return f(std::get<I>(t)...);
}

template <typename Function, typename Tuple>
auto call(Function f, Tuple t) -> int
{
    static constexpr auto size = std::tuple_size<Tuple>::value;
    return call(f, t, std_utils::make_index_sequence<size>{});
}

template <typename Tuple, std::size_t... I>
auto ConvertToOpApiFunc(const Tuple &params, void *opApiAddr, std_utils::index_sequence<I...>)
    -> int (*)(typename std::decay<decltype(std::get<I>(params))>::type...)
{
    using LocalOpApiFunc = int (*)(typename std::decay<decltype(std::get<I>(params))>::type...);
    auto func = reinterpret_cast<LocalOpApiFunc>(opApiAddr);
    return func;
}

template <typename Tuple>
auto ConvertToOpApiFunc(const Tuple &params, void *opApiAddr)
    -> typename std::enable_if<std::tuple_size<Tuple>::value != 0,
                               decltype(ConvertToOpApiFunc(params, opApiAddr,
                                                           std_utils::make_index_sequence<std::tuple_size<Tuple>::value>{}))>::type
{
    static constexpr auto size = std::tuple_size<Tuple>::value;
    return ConvertToOpApiFunc(params, opApiAddr, std_utils::make_index_sequence<size>{});
}

} // namespace fallback

#ifdef __cplusplus
extern "C" {
#endif

namespace fallback {

#define EXEC_OPAPI_CMD(aclnn_api, ...)                                                                                \
    ({                                                                                                                \
        static auto ret = GRAPH_SUCCESS;                                                                              \
        do {                                                                                                          \
            static const auto ResetCacheThreadLocalAddr = GetOpApiFuncAddr("ResetCacheThreadLocal");                  \
            static const auto getWorkspaceSizeFuncAddr = GetOpApiFuncAddr(#aclnn_api "GetWorkspaceSize");             \
            static const auto opApiFuncAddr = GetOpApiFuncAddr(#aclnn_api);                                           \
            if (getWorkspaceSizeFuncAddr == nullptr || opApiFuncAddr == nullptr ||                                    \
                ResetCacheThreadLocalAddr == nullptr) {                                                               \
                OP_LOGE("aclnnfallback", "%s or %s not found or ResetCacheThreadLocal not found.",                    \
                        #aclnn_api "GetWorkspaceSize", #aclnn_api);                                                  \
                ret = GRAPH_FAILED;                                                                                   \
                break;                                                                                                \
            }                                                                                                         \
            auto ResetCacheThreadLocalFunc = reinterpret_cast<ResetCacheThreadLocal>(ResetCacheThreadLocalAddr);      \
            ResetCacheThreadLocalFunc();                                                                              \
            uint64_t workspaceSize = 0;                                                                               \
            uint64_t *workspaceSizeAddr = &workspaceSize;                                                             \
            aclOpExecutor *executor = nullptr;                                                                        \
            aclOpExecutor **executorAddr = &executor;                                                                 \
            auto convertedParams = ConvertTypes(__VA_ARGS__, workspaceSizeAddr, executorAddr);                        \
            static auto getWorkspaceSizeFunc = ConvertToOpApiFunc(convertedParams, getWorkspaceSizeFuncAddr);         \
            auto workspaceStatus = call(getWorkspaceSizeFunc, convertedParams);                                       \
            if (workspaceStatus != 0) {                                                                               \
                OP_LOGE("aclnnfallback", "call %s failed:", #aclnn_api);                                              \
                ReleaseConvertTypes(convertedParams);                                                                 \
                ret = GRAPH_FAILED;                                                                                   \
                break;                                                                                                \
            }                                                                                                         \
            void *workspaceAddr = nullptr;                                                                            \
            if (workspaceSize > 0) {                                                                                  \
                workspaceAddr = host_api_ctx->MallocWorkspace(workspaceSize);                                         \
                if (workspaceAddr == nullptr) {                                                                       \
                    OP_LOGE("aclnnfallback", "call %s allocate workspace failed", #aclnn_api);                       \
                    ReleaseConvertTypes(convertedParams);                                                             \
                    ret = GRAPH_FAILED;                                                                               \
                    break;                                                                                            \
                }                                                                                                     \
            }                                                                                                         \
            auto aclStream = host_api_ctx->GetStream();                                                               \
            auto aclCall = [convertedParams, workspaceAddr, workspaceSize, host_api_ctx, aclStream,                   \
                            executor]() -> int {                                                                      \
                using OpApiFunc = int (*)(void *, uint64_t, aclOpExecutor *, const aclrtStream);                     \
                OpApiFunc opApiFunc = reinterpret_cast<OpApiFunc>(opApiFuncAddr);                                     \
                auto apiRetInner = opApiFunc(workspaceAddr, workspaceSize, executor, aclStream);                      \
                ReleaseConvertTypes(convertedParams);                                                                 \
                host_api_ctx->FreeWorkspace();                                                                        \
                if (apiRetInner != 0) {                                                                               \
                    OP_LOGE("aclnnfallback", "call %s failed api_ret_inner: %d", #aclnn_api, apiRetInner);            \
                    return GRAPH_FAILED;                                                                              \
                }                                                                                                     \
                return apiRetInner;                                                                                   \
            };                                                                                                        \
            ret = aclCall();                                                                                          \
        } while (false);                                                                                              \
        (ret);                                                                                                        \
    })

static graphStatus GatherElementsHostExecuteFunc(OpExecuteContext *host_api_ctx)
{
    OP_CHECK_IF(host_api_ctx == nullptr, OP_LOGE("aclnnfallback", "host_api_ctx is null"), return GRAPH_FAILED);

    const gert::Tensor *x = host_api_ctx->GetInputTensor(X_INDEX);
    OP_CHECK_IF(x == nullptr, OP_LOGE(host_api_ctx->GetNodeName(), "x is null"), return GRAPH_FAILED);

    const gert::Tensor *index = host_api_ctx->GetInputTensor(INDEX_INDEX);
    OP_CHECK_IF(index == nullptr, OP_LOGE(host_api_ctx->GetNodeName(), "index is null"), return GRAPH_FAILED);

    const gert::Tensor *y = host_api_ctx->GetOutputTensor(Y_INDEX);
    OP_CHECK_IF(y == nullptr, OP_LOGE(host_api_ctx->GetNodeName(), "y is null"), return GRAPH_FAILED);

    auto attrs = host_api_ctx->GetAttrs();
    OP_CHECK_IF(attrs == nullptr, OP_LOGE(host_api_ctx->GetNodeName(), "attrs is null"), return GRAPH_FAILED);

    const auto *dimAttr = attrs->GetAttrPointer<int32_t>(ATTR_DIM_INDEX);
    OP_CHECK_IF(dimAttr == nullptr, OP_LOGE(host_api_ctx->GetNodeName(), "dim attr is null"), return GRAPH_FAILED);
    int64_t dim = static_cast<int64_t>(*dimAttr);

    OP_LOGD(host_api_ctx->GetNodeName(), "GatherElements fallback to aclnnGather begin, dim = %ld", dim);

    auto apiRet = EXEC_OPAPI_CMD(aclnnGather, x, dim, index, y);
    OP_CHECK_IF(apiRet != GRAPH_SUCCESS, OP_LOGE(host_api_ctx->GetNodeName(), "aclnnGather failed: %u", apiRet),
                return GRAPH_FAILED);

    return GRAPH_SUCCESS;
}

IMPL_OP(GatherElements).OpExecuteFunc(GatherElementsHostExecuteFunc);

} // namespace fallback

#ifdef __cplusplus
}
#endif
