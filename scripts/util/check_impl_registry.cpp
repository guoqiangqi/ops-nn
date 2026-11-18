/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "base/registry/op_impl_space_registry_v2.h"
#include "base/registry/opp_package_utils.h"
#include "graph/ascend_string.h"

int main(int argc, char** argv)
{
    const char* lib = getenv("IMPL_LIB");
    if (lib == nullptr) {
        printf("[check] IMPL_LIB not set\n");
        return 2;
    }
    gert::OpImplSpaceRegistryV2 reg;
    std::vector<ge::AscendString> paths{ge::AscendString(lib)};
    gert::OppSoDesc desc(paths, ge::AscendString("checkpkg"));
    auto st = reg.AddSoToRegistry(desc);
    printf("[check] AddSoToRegistry rc=%d\n", static_cast<int>(st));
    if (st != ge::GRAPH_SUCCESS) {
        printf("[check][ERROR] failed to load implementation library: %s\n", lib);
        return 3;
    }

    for (int i = 1; i < argc; ++i) {
        auto* f = reg.GetOpImpl(argv[i]);
        if (f == nullptr) {
            printf("%-40s NOT_REGISTERED\n", argv[i]);
            continue;
        }
        printf("%-40s infer_shape=%-3d infer_shape_range=%-3d infer_datatype=%-3d tiling=%-3d\n", argv[i],
               f->infer_shape != nullptr, f->infer_shape_range != nullptr, f->infer_datatype != nullptr,
               f->tiling != nullptr);
    }
    return 0;
}
