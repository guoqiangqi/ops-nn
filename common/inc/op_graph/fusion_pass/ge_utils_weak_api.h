/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef NN_GE_UTILS_WEAK_API_H
#define NN_GE_UTILS_WEAK_API_H

// GeUtils::CheckNodeSupportOnAicore 的弱镜像（9.3.0 新增 GE 符号，GE >=903 宏隔离只保编译不保运行）：
// 用 asm 标签把符号钉到 GE 真实导出的 mangled name 上并声明为 weak——
//   9.3.0 运行库：弱引用绑定 libge/libgraph 强定义，正常执行；
//   9.2.0 运行库：符号缺失，解析为 nullptr，调用侧判空降级（treat as unsupported），插件照常加载。
// 函数名/签名/mangled name 必须与 9.3.0 ge_utils.h 声明及 nm 输出逐字一致，修改前先用 nm 复核。
// 对应真实验证命令：nm -D libgraph.so | grep CheckNodeSupportOnAicore
extern "C" {
ge::Status ge_weak_CheckNodeSupportOnAicore(const ge::GNode& node, bool& isSupported,
                                            ge::AscendString& unsupportedReason)
    __asm__("_ZN2ge7GeUtils24CheckNodeSupportOnAicoreERKNS_5GNodeERbRNS_12AscendStringE") __attribute__((weak));
}

#endif // NN_GE_UTILS_WEAK_API_H
