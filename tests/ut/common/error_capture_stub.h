/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * You may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 * LICENSE in the root of the software repository.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 */

#ifndef OPS_NN_UT_ERROR_CAPTURE_STUB_H_
#define OPS_NN_UT_ERROR_CAPTURE_STUB_H_

#include <cstddef>
#include <dlfcn.h>
#include <map>
#include <string>
#include <vector>
#include "base/err_msg.h"

namespace error_message {

struct CapturedError {
    std::string code;
    std::vector<std::string> keys;
    std::vector<std::string> values;
};
inline thread_local CapturedError g_last_error;
inline thread_local int g_report_count = 0;
inline thread_local std::vector<std::string> g_all_codes; // 记录用例全程上报过的全部错误码

// 本头文件内的 weak 覆盖在链接后对整个 UT 进程生效：算子侧 REPORT_PREDEFINED_ERR_MSG
// 全部进入这里的 capture。若只 capture 不透传，其他用例通过
// ErrorManager::GetInstance().GetRawErrorMessages() 断言正式错误码时会拿到空列表而误报失败。
// 因此 capture 完成后把上报透传给进程内真实的 ErrorManager（liberror_manager 导出的
// ErrorManager::ReportErrMessage 成员函数，非 weak、不会被本文件的覆盖折叠影响），
// 保证 capture 断言与 ErrorManager 断言两条链路同时可用。注意不能透传给
// ReportPredefinedErrMsgForC：其内部会回调本文件的 weak 覆盖导致无限递归。
// 通过 dlsym 动态解析，无链接期依赖；若进程未加载 liberror_manager 则安全跳过。
class ErrorManager;

inline int32_t ForwardToErrorManager(const char* error_code, const char** key, const char** value,
                                     unsigned long argNum)
{
    if (error_code == nullptr) {
        return -1;
    }
    using GetInstanceFn = ErrorManager& (*)();
    using ReportErrFn = int32_t (*)(ErrorManager&, const std::string&, const std::map<std::string, std::string>&);
    static GetInstanceFn getInstanceFn = reinterpret_cast<GetInstanceFn>(dlsym(RTLD_DEFAULT,
        "_ZN12ErrorManager11GetInstanceEv"));
    static ReportErrFn reportErrFn = reinterpret_cast<ReportErrFn>(dlsym(RTLD_DEFAULT,
        "_ZN12ErrorManager16ReportErrMessageESsRKSt3mapISsSsSt4lessISsESaISt4pairIKSsSsEEE"));
    if (getInstanceFn == nullptr || reportErrFn == nullptr) {
        return -1;
    }
    std::map<std::string, std::string> args;
    for (unsigned long i = 0; i < argNum; ++i) {
        if (key[i] != nullptr && value[i] != nullptr) {
            args.emplace(key[i], value[i]);
        }
    }
    return reportErrFn(getInstanceFn(), error_code, args);
}

__attribute__((weak)) void ResetCapture()
{
    g_last_error.code.clear();
    g_last_error.keys.clear();
    g_last_error.values.clear();
    g_report_count = 0;
    g_all_codes.clear();
}

__attribute__((weak)) std::string GetLastError() { return g_last_error.code; }

__attribute__((weak)) int GetReportCount() { return g_report_count; }

__attribute__((weak)) bool HasCode(const std::string& c)
{
    for (const auto& code : g_all_codes) {
        if (code == c) {
            return true;
        }
    }
    return false;
}

__attribute__((weak)) int32_t ReportPredefinedErrMsg(const char* error_code, const std::vector<const char*>& key,
                                                     const std::vector<const char*>& value)
{
    g_last_error.code = error_code ? error_code : "";
    if (error_code != nullptr) {
        g_all_codes.push_back(error_code);
    }
    g_last_error.keys.clear();
    g_last_error.values.clear();
    for (const auto& k : key)
        g_last_error.keys.push_back(k ? k : "");
    for (const auto& v : value)
        g_last_error.values.push_back(v ? v : "");
    g_report_count++;
    const size_t argNum = key.size() < value.size() ? key.size() : value.size();
    std::vector<const char*> keyVec(key.begin(), key.begin() + static_cast<std::ptrdiff_t>(argNum));
    std::vector<const char*> valueVec(value.begin(), value.begin() + static_cast<std::ptrdiff_t>(argNum));
    (void)ForwardToErrorManager(error_code, argNum > 0 ? keyVec.data() : nullptr,
                                argNum > 0 ? valueVec.data() : nullptr, static_cast<unsigned long>(argNum));
    return 0;
}

__attribute__((weak)) int32_t ReportPredefinedErrMsg(const char* error_code)
{
    g_last_error.code = error_code ? error_code : "";
    if (error_code != nullptr) {
        g_all_codes.push_back(error_code);
    }
    g_report_count++;
    (void)ForwardToErrorManager(error_code, nullptr, nullptr, 0);
    return 0;
}

// 变参接口无法透传（真实实现未导出 va_list 版本），仅 capture；
// 正式错误码断言（GetRawErrorMessages）只依赖 ReportPredefinedErrMsg 链路，不受影响。
__attribute__((weak)) int32_t ReportInnerErrMsg(const char* f, const char* fn, uint32_t l, const char* ec,
                                                const char* fmt, ...)
{
    g_last_error.code = ec ? ec : "";
    if (ec != nullptr) {
        g_all_codes.push_back(ec);
    }
    g_report_count++;
    return 0;
}

} // namespace error_message

#endif // OPS_NN_UT_ERROR_CAPTURE_STUB_H_
