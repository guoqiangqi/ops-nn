# aclnnFusedMulApplyMomentum

适用于 Ascend 950PR/950DT 系列产品。按 FusedMulApplyMomentum 公式更新 var 和 accum，结果写回调用者提供的两个参数 Tensor。

## 产品支持情况

| 产品 | 本接口支持情况 |
|---|---|
| Ascend 950PR/950DT系列产品 | 支持 |
| Atlas A3系列产品 | 本目录不提供此ACLNN接口 |
| Atlas A2系列产品 | 本目录不提供此ACLNN接口 |
| Atlas 200I/500 A2推理产品 | 本目录不提供此ACLNN接口 |
| Atlas推理系列产品 | 本目录不提供此ACLNN接口 |
| Atlas训练系列产品 | 本目录不提供此ACLNN接口 |

本表描述新增ACLNN接口；其它平台在CANN软件栈中的同名算子能力见README，不能据此表推定旧接口能力。

## 接口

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

先调用第一段接口获取 workspace 大小和 executor，再分配 workspace 并调用第二段执行。输入数据和 workspace 在 stream 执行完成前须保持有效。

## 参数与约束

| 参数 | 方向 | 说明 |
|---|---|---|
| varRef | 输入/输出 | 待更新参数；返回后在原视图中保存更新值。 |
| accumRef | 输入/输出 | 动量；shape 和 dtype 与 varRef 相同。 |
| lr | 输入 | 单元素学习率 Tensor。 |
| x1 | 输入 | 梯度分量；shape 和 dtype 与 varRef 相同。 |
| momentum | 输入 | 单元素动量系数 Tensor。 |
| x2 | 输入 | 单元素梯度缩放 Tensor。 |
| useNesterov | 输入 | false 为标准动量，true 为 Nesterov。 |
| useLocking | 输入 | 兼容保留，不提供额外跨 stream 或跨调用互斥。 |
| workspaceSize / executor | 输出 | 第一段接口返回工作区大小及执行器。 |

- 六个 Tensor 指针均必选；数据类型均为 FLOAT16 或均为 FLOAT，格式为 ND。不进行接口层 dtype 转换。
- varRef、accumRef、x1 的逻辑 shape 必须相同；仅三个单元素参数参与标量广播。单元素 Tensor 可为0维，也可为元素数为1的其他 shape。
- 支持转置、步进切片和非零 offset 等非连续视图；stride 必须非负，所有被访问元素须位于所声明的 storage 内。
- 可写视图仅保证通过保守非重叠检查的常规转置、步进切片及偏移布局。非标准交错stride视图暂不保证支持，例如shape=(3,2)、stride=(2,3)即使元素地址互不相同，也可能返回161002。
- varRef、accumRef 视图均不得自身重叠；两个可写视图覆盖的存储跨度区间须互不相交。跨度交错但有公共区间的可写视图不在支持范围内。
- 只更新两个输出视图内的元素，其父 storage 的其它位置保持不变。lr、x1、momentum、x2不被更新。
- 支持合法的空主 Tensor，两个输出同为空；空主 Tensor 不会绕过 dtype、shape、标量及必选参数检查。
- 不新增2³¹元素或4GiB的接口拒绝阈值。实际可执行大小受可用设备内存和框架表示能力约束。
- 精度与原 Kernel 保持一致：FP16路径中间结果按FP16边界舍入；输出 dtype 与输入一致。

## 错误返回

- 161001：必选 Tensor 指针、workspaceSize 或 executor 指针为空。
- 161002：不支持的 dtype/format、输入shape不匹配、标量不是单元素，或不符合上述视图存储/重叠约束。
- 其它执行错误以实际运行时返回码为准。

与直接 Kernel 调用的区别：Kernel入口仍接收连续Tensor；本接口承担非连续视图的输入准备与输出回写，性能统计需要包含这些设备侧操作。

## 调用示例

以下示例创建非连续的var、accum和只读输入，分别执行标准动量与Nesterov更新，并检查整个父storage：输出视图正确更新，其余位置不变。两个bool参数均为必传参数，调用时应显式提供。独立源文件见[完整示例](../examples/test_aclnn_fused_mul_apply_momentum.cpp)。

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
