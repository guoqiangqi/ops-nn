/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef NN_MATMUL_QUANT_TO_FIXPIPE_LEGACY_API_H
#define NN_MATMUL_QUANT_TO_FIXPIPE_LEGACY_API_H

#include <memory>
#include <vector>
#include "graph/gnode.h"

// GE exports these accessors in the supported runtime, but its public SDK omits
// their headers. Keep declarations matching GE here, as for ReportFuse. Only
// exported functions are called; no GE object is instantiated or accessed by
// layout. Weak references keep loading safe on older runtimes. Taking over the
// legacy pass requires all of these functions (see LegacyApiAvailable).
namespace ge {
class GeTensorDesc {
public:
    void SetOriginDataType(DataType type) __attribute__((weak));
    DataType GetOriginDataType() const __attribute__((weak));
};
class GeTensor {
public:
    GeTensorDesc& MutableTensorDesc() __attribute__((weak));
    const GeTensorDesc& GetTensorDesc() const __attribute__((weak));
};
class OpDesc {
public:
    std::shared_ptr<GeTensorDesc> MutableOutputDesc(uint32_t index) const __attribute__((weak));
};
class Node {
public:
    std::shared_ptr<OpDesc> GetOpDesc() const __attribute__((weak));
};
class NodeAdapter {
public:
    static std::shared_ptr<Node> GNode2Node(const GNode& node) __attribute__((weak));
};
class OpDescUtils {
public:
    static std::vector<std::shared_ptr<GeTensor>> MutableWeights(std::shared_ptr<Node> node) __attribute__((weak));
};
class TensorAdapter {
public:
    static Tensor GeTensor2Tensor(const std::shared_ptr<const GeTensor>& tensor) __attribute__((weak));
    static const GeTensor* AsBareGeTensorPtr(const Tensor& tensor) __attribute__((weak));
};
} // namespace ge
namespace fe {
class GraphPassUtil {
public:
    static void SetOutputDescAttr(const uint32_t& originIndex, const uint32_t& fusionIndex,
                                  const std::shared_ptr<ge::Node>& originNode,
                                  const std::shared_ptr<ge::Node>& fusionNode) __attribute__((weak));
};
} // namespace fe
// GCC assumes a pointer-to-member formed with &Class::Method is non-null even
// for weak methods. Probe the same exported symbols as ordinary weak references;
// these aliases are never called and do not depend on object layout.
namespace ops {
namespace fixpipe_legacy {
extern void NodeGetOpDescSymbol() __asm__("_ZNK2ge4Node9GetOpDescEv") __attribute__((weak));
extern void MutableOutputDescSymbol() __asm__("_ZNK2ge6OpDesc17MutableOutputDescEj") __attribute__((weak));
extern void MutableTensorDescSymbol() __asm__("_ZN2ge8GeTensor17MutableTensorDescEv") __attribute__((weak));
extern void SetOriginDtypeSymbol() __asm__("_ZN2ge12GeTensorDesc17SetOriginDataTypeENS_8DataTypeE")
    __attribute__((weak));
} // namespace fixpipe_legacy
} // namespace ops
#endif
