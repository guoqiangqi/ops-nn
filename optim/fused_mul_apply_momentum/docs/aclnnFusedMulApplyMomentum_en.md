# aclnnFusedMulApplyMomentum

Supported on Ascend 950PR/950DT products. Updates var and accum using the FusedMulApplyMomentum formula and writes both results back to the caller's tensor views.

## Product support

| Product | Availability of this interface |
|---|---|
| Ascend 950PR/950DT | Supported |
| Atlas A3 | This directory does not provide this ACLNN interface |
| Atlas A2 | This directory does not provide this ACLNN interface |
| Atlas 200I/500 A2 inference | This directory does not provide this ACLNN interface |
| Atlas inference series | This directory does not provide this ACLNN interface |
| Atlas training series | This directory does not provide this ACLNN interface |

This table describes the new ACLNN interface. See the README for availability of the same-named operator in the CANN software stack on other products.

## Interface

```cpp
aclnnStatus aclnnFusedMulApplyMomentumGetWorkspaceSize(
    aclTensor* varRef, aclTensor* accumRef, const aclTensor* lr,
    const aclTensor* x1, const aclTensor* momentum, const aclTensor* x2,
    bool useNesterov, bool useLocking, uint64_t* workspaceSize,
    aclOpExecutor** executor);

aclnnStatus aclnnFusedMulApplyMomentum(
    void* workspace, uint64_t workspaceSize,
    aclOpExecutor* executor, aclrtStream stream);
```

Call the first function to obtain the workspace size and executor, allocate the workspace, then call the second function. Keep the input data and workspace valid until execution on the stream completes.

## Parameters and constraints

| Parameter | Direction | Description |
|---|---|---|
| varRef | Input/output | Parameter updated in its original view. |
| accumRef | Input/output | Momentum buffer; same logical shape and dtype as varRef. |
| lr | Input | Single-element learning-rate tensor. |
| x1 | Input | Gradient component; same logical shape and dtype as varRef. |
| momentum | Input | Single-element momentum coefficient tensor. |
| x2 | Input | Single-element gradient scaling tensor. |
| useNesterov | Input | false selects standard momentum; true selects Nesterov. |
| useLocking | Input | Retained for compatibility; provides no additional synchronization across streams or calls. |
| workspaceSize / executor | Output | Workspace size and executor returned by the first function. |

- All six tensor pointers are required. All dtypes must be FLOAT16 or all FLOAT; format is ND. The interface does not cast input dtypes.
- varRef, accumRef and x1 must have identical logical shapes. Only the three single-element parameters broadcast. A single-element tensor can be zero-dimensional or any shape whose element count is one.
- Noncontiguous views, including transposes, stepped slices and nonzero offsets, are supported. Strides must be nonnegative and all accessed elements must lie within the declared storage.
- Writable views are guaranteed only for conventional transposes, stepped slices and offset layouts that pass the conservative non-overlap check. Nonstandard interleaved strides are not guaranteed: shape=(3,2), stride=(2,3) can return 161002 even though its accessed element addresses are distinct.
- Neither writable view may overlap itself. The storage-span intervals of varRef and accumRef must be disjoint. Interleaved writable views whose span intervals intersect are outside the supported scope.
- Only elements inside the two writable views are updated; other parent-storage elements remain unchanged. lr, x1, momentum and x2 are not updated.
- Valid empty main tensors produce empty outputs. Empty inputs do not bypass required-pointer, dtype, shape or single-element parameter checks.
- No additional 2^31-element or 4-GiB rejection threshold is introduced. Executable size depends on available device memory and framework representation limits.
- Precision follows the original kernel: FP16 intermediate tensor results are rounded at FP16 boundaries; output dtype matches input dtype.

## Error returns

- 161001: a required tensor, workspaceSize or executor pointer is null.
- 161002: unsupported dtype/format, incompatible main shapes, a non-single-element scalar parameter, or invalid view bounds/overlap.
- Other execution errors use the actual runtime return code.

The direct kernel interface continues to receive contiguous tensors. This ACLNN interface prepares noncontiguous inputs and writes results back to the views; device-side performance measurements must include these operations.

## Invocation example

This complete example uses noncontiguous writable and read-only views, runs standard and Nesterov momentum, and checks the whole parent storage. Both bool arguments are required and must be provided explicitly. See the [standalone source](../examples/test_aclnn_fused_mul_apply_momentum.cpp).

```cpp
/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "acl/acl.h"
#include "aclnn/acl_meta.h"
#include "aclnn_fused_mul_apply_momentum.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

void Check(int status, const char* stage)
{
    if (status != 0)
        throw std::runtime_error(std::string(stage) + ": " + std::to_string(status));
}

struct Buffer {
    void* device = nullptr;
    aclTensor* tensor = nullptr;
    aclDataType dtype;
    int bytes;
    std::vector<int64_t> indices;
    std::vector<uint8_t> initial;
    Buffer(aclDataType type, bool scalar, int layout, bool empty = false) : dtype(type)
    {
        bytes = type == ACL_FLOAT ? 4 : 2;
        std::vector<int64_t> shape = scalar ? std::vector<int64_t>{1} : std::vector<int64_t>{2, 3};
        std::vector<int64_t> stride = scalar ? std::vector<int64_t>{1} : std::vector<int64_t>{3, 1};
        int64_t offset = 0;
        if (layout == 1 && !scalar)
            stride = {1, 2};
        if (layout == 2 && !scalar)
            stride = {6, 2};
        if (layout == 3)
            offset = 5;
        if (layout == 4 && scalar) {
            shape = {1, 1};
            stride = {13, 3};
            offset = 5;
        }
        if (empty)
            shape[0] = 0;
        int64_t storage = 64;
        initial.resize(storage * bytes);
        for (int64_t i = 0; i < storage; ++i)
            Set(initial, i, -31);
        if (!empty) {
            if (scalar)
                indices.push_back(offset);
            else
                for (int64_t i = 0; i < 2; ++i)
                    for (int64_t j = 0; j < 3; ++j)
                        indices.push_back(offset + i * stride[0] + j * stride[1]);
        }
        Check(aclrtMalloc(&device, initial.size(), ACL_MEM_MALLOC_HUGE_FIRST), "malloc");
        tensor = aclCreateTensor(shape.data(), shape.size(), type, stride.data(), offset, ACL_FORMAT_ND, &storage, 1,
                                 device);
        if (!tensor)
            throw std::runtime_error("aclCreateTensor");
    }
    void Set(std::vector<uint8_t>& data, int64_t index, float value) const
    {
        if (dtype == ACL_FLOAT)
            std::memcpy(data.data() + index * bytes, &value, bytes);
        else {
            uint16_t v = aclFloatToFloat16(value);
            std::memcpy(data.data() + index * bytes, &v, bytes);
        }
    }
    void Fill(float value)
    {
        for (auto index : indices)
            Set(initial, index, value);
        Check(aclrtMemcpy(device, initial.size(), initial.data(), initial.size(), ACL_MEMCPY_HOST_TO_DEVICE), "H2D");
    }
    void Verify(float value, bool writable)
    {
        auto expected = initial;
        if (writable)
            for (auto index : indices)
                Set(expected, index, value);
        std::vector<uint8_t> actual(initial.size());
        Check(aclrtMemcpy(actual.data(), actual.size(), device, actual.size(), ACL_MEMCPY_DEVICE_TO_HOST), "D2H");
        if (actual != expected)
            throw std::runtime_error("full parent-storage mismatch");
    }
    ~Buffer()
    {
        if (tensor)
            aclDestroyTensor(tensor);
        if (device)
            aclrtFree(device);
    }
};

void Run(aclDataType dtype, bool nesterov, const std::string& scenario, aclrtStream stream)
{
    std::array<int, 6> layouts{};
    bool empty = scenario == "empty";
    if (scenario == "all_views")
        layouts = {1, 2, 4, 3, 4, 4};
    for (int i = 0; i < 6; ++i) {
        if (scenario == "offset_" + std::to_string(i))
            layouts[i] = 3;
        if (scenario == "transpose_" + std::to_string(i))
            layouts[i] = 1;
        if (scenario == "step_" + std::to_string(i))
            layouts[i] = 2;
    }
    Buffer var(dtype, false, layouts[0], empty), accum(dtype, false, layouts[1], empty);
    Buffer lr(dtype, true, layouts[2]), x1(dtype, false, layouts[3], empty);
    Buffer momentum(dtype, true, layouts[4]), x2(dtype, true, layouts[5]);
    var.Fill(2);
    accum.Fill(2);
    lr.Fill(0.5);
    x1.Fill(2);
    momentum.Fill(0.5);
    x2.Fill(2);
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    Check(aclnnFusedMulApplyMomentumGetWorkspaceSize(var.tensor, accum.tensor, lr.tensor, x1.tensor, momentum.tensor,
                                                     x2.tensor, nesterov, false, &workspaceSize, &executor),
          "workspace");
    void* workspace = nullptr;
    if (workspaceSize)
        Check(aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST), "workspace malloc");
    Check(aclnnFusedMulApplyMomentum(workspace, workspaceSize, executor, stream), "execute");
    Check(aclrtSynchronizeStream(stream), "synchronize");
    var.Verify(nesterov ? -1.25 : -0.5, true);
    accum.Verify(5, true);
    lr.Verify(0.5, false);
    x1.Verify(2, false);
    momentum.Verify(0.5, false);
    x2.Verify(2, false);
    if (workspace)
        aclrtFree(workspace);
    std::cout << "PASS dtype=" << dtype << " nesterov=" << nesterov << " case=" << scenario
              << " workspace=" << workspaceSize << " whole_parent_storage_checked=1\n";
}

int main()
{
    aclrtStream stream = nullptr;
    try {
        Check(aclInit(nullptr), "aclInit");
        Check(aclrtSetDevice(0), "aclrtSetDevice");
        Check(aclrtCreateStream(&stream), "aclrtCreateStream");
        Run(ACL_FLOAT, false, "all_views", stream);
        Run(ACL_FLOAT, true, "all_views", stream);
    } catch (const std::exception& error) {
        std::cerr << error.what() << std::endl;
        if (stream != nullptr)
            aclrtDestroyStream(stream);
        aclrtResetDevice(0);
        aclFinalize();
        return 1;
    }
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();
    return 0;
}
```
