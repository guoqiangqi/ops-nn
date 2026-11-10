/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software distributed under the License is
 * distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and limitations under the License.
 */

// AICore STL SDC 检测 - 独立可执行（纯 dlopen，不链接任何 CANN 库）
//
// 用法: stl_standalone <device_id> [group]
//   group 省略或 "all" : 完整检测（AmlAicoreStlDetect 整体入口，Mix+Aic+Aiv）
//   group = 逗号分隔的组合，取值 {mix, aic, aiv}：
//     aic        仅跑 AIC 组（aic_cube_covery / mxfp4 / mxfp8）
//     aiv        仅跑 AIV 组（aiv_ub / nddma / simt_atomG / atomS / simt_instr_overload）
//     mix        仅跑 MIX 组（mix_all_method_sync / load3d / nd2nz）
//     aic,aiv    跳过 mix 组
//   退出码: 0=PASS, 非0=失败码（与 diagnose/aclnn 语义一致）
//
// 分组原理(逆向): libaml_aicore_stl.so 导出
//   AmlAicoreStl::AmlAicoreStlDetectMix(void* ctx) / DetectAic / DetectAiv,
//   参数为 aclrtContext; 主入口 AmlAicoreStlDetect(device_id) 内部流程为
//   AclInitialize -> aclrtSetDevice -> aclrtCreateContext -> 依次调用三组 -> 清理,
//   本程序在分组模式下等价复刻该流程并只调指定组。

#include <dlfcn.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

typedef int (*AclInitFn)();
typedef int (*AclrtSetDeviceFn)(int32_t);
typedef int (*AclrtCreateContextFn)(void **, int32_t);
typedef int (*AclrtDestroyContextFn)(void *);
typedef int (*AclrtResetDeviceFn)(int32_t);
typedef int (*GroupDetectFn)(void *ctx);
typedef int (*FullDetectFn)(int32_t deviceId);

static const char *kGroupName[3] = {"mix", "aic", "aiv"};
static const char *kGroupSym[3] = {
    "_ZN12AmlAicoreStl21AmlAicoreStlDetectMixEPv",
    "_ZN12AmlAicoreStl21AmlAicoreStlDetectAicEPv",
    "_ZN12AmlAicoreStl21AmlAicoreStlDetectAivEPv",
};

static void *LoadLib(const char *name)
{
    void *h = dlopen(name, RTLD_NOW | RTLD_GLOBAL);
    if (h == nullptr) {
        fprintf(stderr, "dlopen %s failed: %s\n", name, dlerror());
    }
    return h;
}

static void *Sym(void *h, const char *name)
{
    void *f = dlsym(h, name);
    if (f == nullptr) {
        fprintf(stderr, "dlsym %s failed: %s\n", name, dlerror());
    }
    return f;
}

// 分组模式: 复刻主入口流程, 只执行指定组
static int RunGroups(void *aml, int32_t deviceId, const char *groupArg)
{
    int selected[3] = {0, 0, 0};
    char buf[64];
    snprintf(buf, sizeof(buf), "%s", groupArg);
    for (char *tok = strtok(buf, ","); tok != nullptr; tok = strtok(nullptr, ",")) {
        if (strcmp(tok, "mix") == 0) {
            selected[0] = 1;
        } else if (strcmp(tok, "aic") == 0) {
            selected[1] = 1;
        } else if (strcmp(tok, "aiv") == 0) {
            selected[2] = 1;
        } else {
            fprintf(stderr, "unknown group '%s' (valid: mix|aic|aiv)\n", tok);
            return 4;
        }
    }
    if (selected[0] + selected[1] + selected[2] == 0) {
        fprintf(stderr, "no group selected\n");
        return 4;
    }

    void *ml = LoadLib("libascend_ml.so");
    void *acl = LoadLib("libacl_rt.so");
    if (ml == nullptr || acl == nullptr) {
        return 2;
    }
    auto fnAclInit = (AclInitFn)Sym(ml, "AclInitialize");
    auto fnAclFinal = (AclInitFn)Sym(ml, "AclFinalize");
    auto fnSetDev = (AclrtSetDeviceFn)Sym(acl, "aclrtSetDevice");
    auto fnCreateCtx = (AclrtCreateContextFn)Sym(acl, "aclrtCreateContext");
    auto fnDestroyCtx = (AclrtDestroyContextFn)Sym(acl, "aclrtDestroyContext");
    auto fnResetDev = (AclrtResetDeviceFn)Sym(acl, "aclrtResetDevice");
    if (fnAclInit == nullptr || fnAclFinal == nullptr || fnSetDev == nullptr ||
        fnCreateCtx == nullptr || fnDestroyCtx == nullptr || fnResetDev == nullptr) {
        return 3;
    }

    int ret = fnAclInit();
    if (ret != 0) {
        fprintf(stderr, "AclInitialize failed %d\n", ret);
        return ret;
    }
    ret = fnSetDev(deviceId);
    if (ret != 0) {
        fprintf(stderr, "aclrtSetDevice failed %d\n", ret);
        fnAclFinal();
        return ret;
    }
    void *ctx = nullptr;
    ret = fnCreateCtx(&ctx, deviceId);
    if (ret != 0 || ctx == nullptr) {
        fprintf(stderr, "aclrtCreateContext failed %d\n", ret);
        fnResetDev(deviceId);
        fnAclFinal();
        return ret == 0 ? 5 : ret;
    }

    int worst = 0;
    for (int i = 0; i < 3; i++) {
        if (!selected[i]) {
            continue;
        }
        auto g = (GroupDetectFn)Sym(aml, kGroupSym[i]);
        if (g == nullptr) {
            worst = (worst == 0) ? 3 : worst;
            continue;
        }
        fprintf(stderr, "running stl group [%s] ...\n", kGroupName[i]);
        int r = g(ctx);
        printf("stl group [%s] ret=%d\n", kGroupName[i], r);
        if (r != 0 && worst == 0) {
            worst = r;
        }
    }

    fnDestroyCtx(ctx);
    fnResetDev(deviceId);
    fnAclFinal();
    return worst;
}

int main(int argc, char *argv[])
{
    int32_t deviceId = (argc > 1) ? atoi(argv[1]) : 0;
    const char *groupArg = (argc > 2) ? argv[2] : "all";

    const char *soPath = getenv("STL_SO");
    if (soPath == nullptr) {
        soPath = "tools/aml/lib64/aicore_stl/libaml_aicore_stl.so";
    }
    void *aml = dlopen(soPath, RTLD_NOW);
    if (aml == nullptr) {
        fprintf(stderr, "dlopen failed: %s\n", dlerror());
        return 2;
    }

    if (strcmp(groupArg, "all") == 0) {
        auto fn = (FullDetectFn)Sym(aml, "AmlAicoreStlDetect");
        if (fn == nullptr) {
            return 3;
        }
        fprintf(stderr, "calling AmlAicoreStlDetect(device=%d, all groups) ...\n", deviceId);
        int ret = fn(deviceId);
        printf("AmlAicoreStlDetect(device=%d, all) ret=%d\n", deviceId, ret);
        return ret;
    }
    return RunGroups(aml, deviceId, groupArg);
}
