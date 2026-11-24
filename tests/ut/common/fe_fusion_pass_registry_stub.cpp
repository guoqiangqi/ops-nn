/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file fe_fusion_pass_registry_stub.cpp
 * \brief 桩登记 UT 的 fe 注册接口 stub：强符号覆盖 libregister 同名实现记录构造调用，
 *        并提供环境变量可控的 StubQueryGeCompilerVersionHook 强符号（桩头弱声明钩子），用于门控分层验证。
 */

#include "fe_fusion_pass_registry_ut_stub.h"

#include <cstdlib>
#include <map>

namespace ut_stub_fe {

std::vector<RegRecord>& GetRecords()
{
    static std::vector<RegRecord> records;
    return records;
}

} // namespace ut_stub_fe

namespace fe {

FusionPassRegistrar::FusionPassRegistrar(const GraphFusionPassType& pass_type, const std::string& pass_name,
                                         GraphPass* (*create_fn)(), PassAttr attr)
{
    ut_stub_fe::GetRecords().push_back(ut_stub_fe::RegRecord{pass_type, pass_name, create_fn, attr});
}

FusionPassRegistry& FusionPassRegistry::GetInstance()
{
    static FusionPassRegistry instance;
    return instance;
}

std::map<std::string, PassDesc> FusionPassRegistry::GetPassDesc(const GraphFusionPassType& pass_type)
{
    std::map<std::string, PassDesc> result;
    for (const auto& record : ut_stub_fe::GetRecords()) {
        if (record.type == pass_type) {
            PassDesc desc{};
            desc.attr = record.attr;
            desc.create_fn = record.create_fn;
            result[record.name] = desc;
        }
    }
    return result;
}

} // namespace fe

// 强符号定义桩头的 UT 版本注入钩子（StubQueryGeCompilerVersionHook，独立命名避免与其它模块 UT
// 的 aclsysGetVersionNum stub 在 -Wl,--allow-multiple-definition 下互相劫持）：
// 环境变量控制版本号/查询失败，供门控分层用例（exec 子进程）注入场景
//   LEGACY_STUB_UT_GE_VER      返回的 ge-compiler 版本号，默认 90300000（全部门槛满足）
//   LEGACY_STUB_UT_QUERY_FAIL  置 1 时模拟查询失败（返回非 0），桩按不满足处理、不登记
extern "C" int32_t StubQueryGeCompilerVersionHook(char* pkgName, int32_t* versionNum)
{
    (void)pkgName;
    if (versionNum == nullptr) {
        return -1;
    }
    *versionNum = 0;
    const char* queryFail = std::getenv("LEGACY_STUB_UT_QUERY_FAIL");
    if (queryFail != nullptr && queryFail[0] == '1') {
        return -1;
    }
    const char* version = std::getenv("LEGACY_STUB_UT_GE_VER");
    *versionNum = (version != nullptr) ? static_cast<int32_t>(std::atoi(version)) : 90300000;
    return 0;
}

// 注意：此处不定义桩头弱声明的 OriginDataType 探测符号（stub_GetOriginDataType 等 asm 别名）。
// UT 链接了真实 metadef/GE 库，真实 TensorDesc::GetOriginDataType/SetOriginDataType 可用、
// 探测恒为真；若在此定义空函数体，-Wl,--allow-multiple-definition 下会顶掉真实实现，
// 全二进制范围毒化其它模块 UT（首个 UT 链接实测：FixpipeFusionTest 读到垃圾返回值）
