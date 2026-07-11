// #include "aclnn_common.h"

// static std::unordered_map<const aclDataType, const at::ScalarType>
//     ACL_TYPE_TO_SCALAR_TYPE_MAP = {{ACL_DT_UNDEFINED, at::ScalarType::Undefined},
//                                    {ACL_FLOAT, at::ScalarType::Float},
//                                    {ACL_FLOAT16, at::ScalarType::Half},
//                                    {ACL_INT8, at::ScalarType::Char},
//                                    {ACL_INT32, at::ScalarType::Int},
//                                    {ACL_UINT8, at::ScalarType::Byte},
//                                    {ACL_INT16, at::ScalarType::Short},
//                                    {ACL_UINT16, at::ScalarType::UInt16},
//                                    {ACL_UINT32, at::ScalarType::UInt32},
//                                    {ACL_INT64, at::ScalarType::Long},
//                                    {ACL_UINT64, at::ScalarType::UInt64},
//                                    {ACL_DOUBLE, at::ScalarType::Double},
//                                    {ACL_BOOL, at::ScalarType::Bool},
//                                    {ACL_STRING, at::ScalarType::Undefined},
//                                    {ACL_COMPLEX64, at::ScalarType::ComplexFloat},
//                                    {ACL_COMPLEX128, at::ScalarType::ComplexDouble},
//                                    {ACL_BF16, at::ScalarType::BFloat16},
//                                    {ACL_INT4, at::ScalarType::Undefined},
//                                    {ACL_UINT1, at::ScalarType::Undefined},
//                                    {ACL_COMPLEX32, at::ScalarType::ComplexHalf},
//                                    {ACL_HIFLOAT8, at::ScalarType::Byte},
//                                    {ACL_FLOAT8_E5M2, at::ScalarType::Float8_e5m2},
//                                    {ACL_FLOAT8_E4M3FN, at::ScalarType::Float8_e4m3fn},
//                                    {ACL_FLOAT8_E8M0, at::ScalarType::Float8_e8m0fnu},
//                                    {ACL_FLOAT6_E3M2, at::ScalarType::Byte},
//                                    {ACL_FLOAT6_E2M3, at::ScalarType::Byte},
//                                    {ACL_FLOAT4_E2M1, at::ScalarType::Byte},
//                                    {ACL_FLOAT4_E1M2, at::ScalarType::Byte}};


// at::ScalarType ConvertToScalarType(const aclDataType data_type)
// {
//     auto iter = ACL_TYPE_TO_SCALAR_TYPE_MAP.find(data_type);
//     if (iter == ACL_TYPE_TO_SCALAR_TYPE_MAP.end()) {
//         TORCH_CHECK(false,
//             std::string("aclDataType:") + std::to_string(data_type) + " has not been supported")
//     }
    
//     return iter->second;
// }


// at::ScalarType convert_to_scalar_type(const aclDataType data_type)
// {
//     return ConvertToScalarType(data_type);
// }


// extern const std::vector<std::string> g_custom_lib_path;
// extern const std::vector<std::string> g_default_custom_lib_path;
// void *GetOpApiFuncAddrFromFeatureLib(const char *api_name);


// inline  std::string real_path(const std::string &path)
// {
//     if (path.empty() || path.size() > PATH_MAX) {
//         return "";
//     }
//     char realPath[PATH_MAX] = {0};
//     if (realpath(path.c_str(), realPath) == nullptr) {
//         return "";
//     }
//     return std::string(realPath);
// }


// inline const char *GetCustOpApiLibName(void)
// {
//     return "libcust_opapi.so";
// }


// inline const char *GetOpApiLibName(void)
// {
//     return "libopapi.so";
// }


// inline void *GetOpApiLibHandler(const char *libName)
// {
//     auto handler = dlopen(libName, RTLD_LAZY);
//     if (handler == nullptr) {
//         ASCEND_LOGW("dlopen %s failed, error:%s.", libName, dlerror());
//     }
//     return handler;
// }


// inline void *GetOpApiFuncAddrInLib(void *handler, const char *libName, const char *apiName)
// {
//     auto funcAddr = dlsym(handler, apiName);
//     if (funcAddr == nullptr) {
//         ASCEND_LOGW("dlsym %s from %s failed, error:%s.", apiName, libName, dlerror());
//     }
//     return funcAddr;
// }


// #define GET_OP_API_FUNC_FROM_FEATURE_LIB(lib_handler, lib_name, api_name)      \
//   do {                                                                         \
//     static auto lib_handler = GetOpApiLibHandler(lib_name);                    \
//     if ((lib_handler) != nullptr) {                                            \
//       auto funcAddr = GetOpApiFuncAddrInLib(lib_handler, lib_name, api_name);  \
//       if (funcAddr != nullptr) {                                               \
//         return funcAddr;                                                       \
//       }                                                                        \
//     }                                                                          \
//   } while (0)


// inline void *GetOpApiFuncAddr(const char *apiName)
// {
//     if (!g_custom_lib_path.empty()) {
//         for (auto &it : g_custom_lib_path) {
//             auto cust_opapi_lib = real_path(it + "/" + GetCustOpApiLibName());
//             if (cust_opapi_lib.empty()) {
//                 continue;
//             }
//             auto custOpApiHandler = GetOpApiLibHandler(cust_opapi_lib.c_str());
//             if (custOpApiHandler != nullptr) {
//                 auto funcAddr =
//                     GetOpApiFuncAddrInLib(custOpApiHandler, GetCustOpApiLibName(), apiName);
//                 if (funcAddr != nullptr) {
//                     ASCEND_LOGI("%s is found in %s.", apiName, cust_opapi_lib.c_str());
//                     return funcAddr;
//                 }
//             }
//         }
//         ASCEND_LOGI("%s is not in custom lib.", apiName);
//     }

//     if (!g_default_custom_lib_path.empty()) {
//         for (auto &it : g_default_custom_lib_path) {
//             auto default_cust_opapi_lib = real_path(it + "/" + GetCustOpApiLibName());
//             if (default_cust_opapi_lib.empty()) {
//                 continue;
//             }
//             auto custOpApiHandler = GetOpApiLibHandler(default_cust_opapi_lib.c_str());
//             if (custOpApiHandler != nullptr) {
//                 auto funcAddr =
//                     GetOpApiFuncAddrInLib(custOpApiHandler, GetCustOpApiLibName(), apiName);
//                 if (funcAddr != nullptr) {
//                     ASCEND_LOGI("%s is found in %s.", apiName, default_cust_opapi_lib.c_str());
//                     return funcAddr;
//                 }
//             }
//         }
//         ASCEND_LOGI("%s is not in default custom lib.", apiName);
//     }

//     GET_OP_API_FUNC_FROM_FEATURE_LIB(opapiMathHandler, "libopapi_math.so", apiName);
//     GET_OP_API_FUNC_FROM_FEATURE_LIB(opapiNnHandler, "libopapi_nn.so", apiName);
//     GET_OP_API_FUNC_FROM_FEATURE_LIB(opapiCvHandler, "libopapi_cv.so", apiName);
//     GET_OP_API_FUNC_FROM_FEATURE_LIB(opapiTransformerHandler, "libopapi_transformer.so", apiName);
//     GET_OP_API_FUNC_FROM_FEATURE_LIB(opapiLegacyHandler, "libopapi_legacy.so", apiName);

//     static auto opApiHandler = GetOpApiLibHandler(GetOpApiLibName());
//     if (opApiHandler != nullptr) {
//         auto funcAddr = GetOpApiFuncAddrInLib(opApiHandler, GetOpApiLibName(), apiName);
//         if (funcAddr != nullptr) {
//             return funcAddr;
//         }
//     }
//     return GetOpApiFuncAddrFromFeatureLib(apiName);
// }


// #define EXEC_NPU_CMD_V1(aclnn_api, ...)                                                                                \
//     do {                                                                                                               \
//         static const auto getWorkspaceSizeFuncAddr = GetOpApiFuncAddr(#aclnn_api "GetWorkspaceSize");                  \
//         static const auto opApiFuncAddr = GetOpApiFuncAddr(#aclnn_api);                                                \
//         static const auto initMemAddr = GetOpApiFuncAddr("InitHugeMemThreadLocal");                                    \
//         static const auto unInitMemAddr = GetOpApiFuncAddr("UnInitHugeMemThreadLocal");                                \
//         static const auto releaseMemAddr = GetOpApiFuncAddr("ReleaseHugeMem");                                         \
//         static const auto initPTACacheThreadLocalAddr = GetOpApiFuncAddr("InitPTACacheThreadLocal");                   \
//         static const auto setPTAHashKeyAddr = GetOpApiFuncAddr("SetPTAHashKey");                                       \
//         TORCH_CHECK(getWorkspaceSizeFuncAddr != nullptr && opApiFuncAddr != nullptr, #aclnn_api, " or ",               \
//                     #aclnn_api "GetWorkspaceSize", " not in ", GetOpApiLibName(), ", or ", GetOpApiLibName(),          \
//                     "not found.");                                                                                     \
//         auto acl_stream = c10_npu::getCurrentNPUStream().stream(false);                                                \
//         uint64_t workspace_size = 0;                                                                                   \
//         uint64_t *workspace_size_addr = &workspace_size;                                                               \
//         aclOpExecutor *executor = nullptr;                                                                             \
//         aclOpExecutor **executor_addr = &executor;                                                                     \
//         InitHugeMemThreadLocal initMemFunc = reinterpret_cast<InitHugeMemThreadLocal>(initMemAddr);                    \
//         UnInitHugeMemThreadLocal unInitMemFunc = reinterpret_cast<UnInitHugeMemThreadLocal>(unInitMemAddr);            \
//         InitPTACacheThreadLocal initPTACacheThreadLocalFunc =                                                          \
//             reinterpret_cast<InitPTACacheThreadLocal>(initPTACacheThreadLocalAddr);                                    \
//         SetPTAHashKey setPTAHashKeyFunc = reinterpret_cast<SetPTAHashKey>(setPTAHashKeyAddr);                          \
//         if (initPTACacheThreadLocalFunc && setPTAHashKeyFunc) {                                                        \
//             initPTACacheThreadLocalFunc();                                                                             \
//             setPTAHashKeyFunc(0);                                                                                      \
//         }                                                                                                              \
//         if (initMemFunc) {                                                                                             \
//             initMemFunc(nullptr, false);                                                                               \
//         }                                                                                                              \
//         auto converted_params = ConvertTypes(__VA_ARGS__, workspace_size_addr, executor_addr);                         \
//         static auto getWorkspaceSizeFunc = ConvertToOpApiFunc(converted_params, getWorkspaceSizeFuncAddr);             \
//         auto workspace_status = call(getWorkspaceSizeFunc, converted_params);                                          \
//         TORCH_CHECK(workspace_status== 0, "call " #aclnn_api " failed");                                               \
//         void *workspace_addr = nullptr;                                                                                \
//         at::Tensor workspace_tensor;                                                                                   \
//         if (workspace_size != 0) {                                                                                     \
//             at::TensorOptions options =                                                                                \
//                 at::TensorOptions(torch_npu::utils::get_npu_device_type());                                            \
//             auto workspace_tensor =                                                                                    \
//                 at::empty({static_cast<int64_t>(workspace_size)}, options.dtype(at::kByte));                           \
//             workspace_addr = const_cast<void *>(workspace_tensor.storage().data());                                    \
//         }                                                                                                              \
//         auto acl_call = [converted_params, workspace_addr, workspace_size, acl_stream, executor]()->int {              \
//             OpApiFunc opApiFunc = reinterpret_cast<OpApiFunc>(opApiFuncAddr);                                          \
//             auto api_ret = opApiFunc(workspace_addr, workspace_size, executor, acl_stream);                            \
//             TORCH_CHECK(api_ret==0, "call " #aclnn_api " failed");                                                     \
//             ReleaseConvertTypes(converted_params);                                                                     \
//             ReleaseHugeMem releaseMemFunc = reinterpret_cast<ReleaseHugeMem>(releaseMemAddr);                          \
//             if (releaseMemFunc) {                                                                                      \
//                 releaseMemFunc(nullptr, false);                                                                        \
//             }                                                                                                          \
//             return api_ret;                                                                                            \
//         };                                                                                                             \
//         at_npu::native::OpCommand::RunOpApiV2(#aclnn_api, acl_call);                                                   \
//         if (unInitMemFunc) {                                                                                           \
//             unInitMemFunc(nullptr, false);                                                                             \
//         }                                                                                                              \
//         UnInitCacheThreadLocal();                                                                                      \
//     } while (false)


// #define EXEC_NPU_CMD_v0(aclnn_api, ...)                                          \
//     do {                                                                        \
//         static const auto getWorkspaceSizeFuncAddr =                              \
//             GetOpApiFuncAddr(#aclnn_api "GetWorkspaceSize");                      \
//         static const auto opApiFuncAddr = GetOpApiFuncAddr(#aclnn_api);           \
//         static const auto initMemAddr =                                           \
//             GetOpApiFuncAddr("InitHugeMemThreadLocal");                           \
//         static const auto unInitMemAddr =                                         \
//             GetOpApiFuncAddr("UnInitHugeMemThreadLocal");                         \
//         static const auto releaseMemAddr = GetOpApiFuncAddr("ReleaseHugeMem");    \
//         TORCH_CHECK(                                                              \
//             getWorkspaceSizeFuncAddr != nullptr && opApiFuncAddr != nullptr,      \
//             #aclnn_api, " or ", #aclnn_api "GetWorkspaceSize", " not in ",        \
//             GetOpApiLibName(), ", or ", GetOpApiLibName(), "not found.");         \
//         auto acl_stream = c10_npu::getCurrentNPUStream().stream(false);           \
//         uint64_t workspace_size = 0;                                              \
//         uint64_t *workspace_size_addr = &workspace_size;                          \
//         aclOpExecutor *executor = nullptr;                                        \
//         aclOpExecutor **executor_addr = &executor;                                \
//         InitHugeMemThreadLocal initMemFunc =                                      \
//             reinterpret_cast<InitHugeMemThreadLocal>(initMemAddr);                \
//         UnInitHugeMemThreadLocal unInitMemFunc =                                  \
//             reinterpret_cast<UnInitHugeMemThreadLocal>(unInitMemAddr);            \
//         if (initMemFunc) {                                                        \
//         initMemFunc(nullptr, false);                                            \
//         }                                                                         \
//         auto converted_params =                                                   \
//             ConvertTypes(__VA_ARGS__, workspace_size_addr, executor_addr);        \
//         static auto getWorkspaceSizeFunc =                                        \
//             ConvertToOpApiFunc(converted_params, getWorkspaceSizeFuncAddr);       \
//         auto workspace_status = call(getWorkspaceSizeFunc, converted_params);     \
//         TORCH_CHECK(workspace_status == 0,                                        \
//                     "call " #aclnn_api " failed, detail:", aclGetRecentErrMsg()); \
//         void *workspace_addr = nullptr;                                           \
//         if (workspace_size != 0) {                                                \
//         at::TensorOptions options =                                             \
//             at::TensorOptions(torch_npu::utils::get_npu_device_type());         \
//         auto workspace_tensor =                                                 \
//             at::empty({workspace_size}, options.dtype(at::kByte));                  \
//         workspace_addr = const_cast<void *>(workspace_tensor.storage().data()); \
//         }                                                                         \
//         auto acl_call = [converted_params, workspace_addr, workspace_size,        \
//                         acl_stream, executor]() -> int {                         \
//         typedef int (*OpApiFunc)(void *, uint64_t, aclOpExecutor *,             \
//                                 const aclrtStream);                            \
//         OpApiFunc opApiFunc = reinterpret_cast<OpApiFunc>(opApiFuncAddr);       \
//         auto api_ret =                                                          \
//             opApiFunc(workspace_addr, workspace_size, executor, acl_stream);    \
//         TORCH_CHECK(api_ret == 0, "call " #aclnn_api " failed, detail:",        \
//                     aclGetRecentErrMsg());                                      \
//         ReleaseConvertTypes(converted_params);                                  \
//         ReleaseHugeMem releaseMemFunc =                                         \
//             reinterpret_cast<ReleaseHugeMem>(releaseMemAddr);                   \
//         if (releaseMemFunc) {                                                   \
//             releaseMemFunc(nullptr, false);                                       \
//         }                                                                       \
//         return api_ret;                                                         \
//         };                                                                        \
//         at_npu::native::OpCommand cmd;                                            \
//         cmd.Name(#aclnn_api);                                                     \
//         cmd.SetCustomHandler(acl_call);                                           \
//         cmd.Run();                                                                \
//         if (unInitMemFunc) {                                                      \
//         unInitMemFunc(nullptr, false);                                          \
//         }                                                                         \
//     } while (false)