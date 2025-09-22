/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2023-2024. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef OPS_NN_DEV_TESTS_UT_COMMON_OP_IMPL_REGISTRY_H
#define OPS_NN_DEV_TESTS_UT_COMMON_OP_IMPL_REGISTRY_H

#include "base/registry/op_impl_space_registry_v2.h"

// gert::OpImplRegistry::GetInstance().GetOpImpl("WeightQuantBatchMatmulV2")->infer_shape
// 适配GE接口变化，对测试用例代码尽可能屏蔽差异

namespace Ops {
namespace NN {
class OpImplRegistry {
public:
    ~OpImplRegistry() = default;

    static OpImplRegistry& GetInstance()
    {
        static OpImplRegistry instance;
        return instance;
    }

    const gert::OpImplKernelRegistry::OpImplFunctions* GetOpImpl(const std::string& opType)
    {
        auto registry = gert::DefaultOpImplSpaceRegistryV2::GetInstance().GetSpaceRegistry();
        if (registry == nullptr) {
            return nullptr;
        }
        return registry->GetOpImpl(opType.c_str());
    }

private:
    OpImplRegistry() = default;
};
} // namespace NN
} // namespace Ops

namespace gert {
    using OpImplRegistry = Ops::NN::OpImplRegistry;
}

#endif  // OPS_NN_DEV_TESTS_UT_COMMON_OP_IMPL_REGISTRY_H