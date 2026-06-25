# 融合规则 UT 编写指南

本文档介绍如何为融合规则编写单元测试。

---

## 1. UT 文件结构

### 1.1 目录位置
```
{op_name}/tests/ut/op_graph/
├── CMakeLists.txt                    # 构建配置
├── test_{op_name}_fusion_pass.cpp    # 测试代码
└── test_{op_name}_fusion_pass.csv    # 可选：参数化 case 数据
```

### 1.2 基本框架

```c++
#include <iostream>
#include <fstream>
#include <vector>
#include <gtest/gtest.h>
#include "platform/platform_infos_def.h"
#include "ut_op_util.h"
#include "platform/platform_info.h"
#include "ge/es_graph_builder.h"
#include "es_nn_ops.h"
#include "../../../op_graph/fusion_pass/xxx_fusion_pass.h"
#include "register/register_custom_pass.h"

using namespace ut_util;
using namespace std;
using namespace ge;
using namespace fe;
using namespace fusion;
using namespace ops;

class XxxFusionPassTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        fe::PlatformInfo platformInfo;
        fe::OptionalInfo optiCompilationInfo;
        platformInfo.soc_info.ai_core_cnt = 64;
        platformInfo.str_info.short_soc_version = "Ascend910_93";
        optiCompilationInfo.soc_version = "Ascend910_93";
        fe::PlatformInfoManager::Instance().platform_info_map_["Ascend910_93"] = platformInfo;
        fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);
    }

    void SetUp() override
    {
        fe::PlatformInfo platformInfo;
        fe::OptionalInfo optiCompilationInfo;
        platformInfo.soc_info.ai_core_cnt = 64;
        platformInfo.str_info.short_soc_version = "Ascend910_93";
        optiCompilationInfo.soc_version = "Ascend910_93";
        fe::PlatformInfoManager::Instance().platform_info_map_["Ascend910_93"] = platformInfo;
        fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);
    }
};
```

---

## 2. 测试用例类型

### 2.1 验证 Pattern 创建

测试 Pattern 是否能正确创建：

```c++
TEST_F(XxxFusionPassTest, pattern_test)
{
    ops::XxxFusionPass pass;
    std::vector<PatternUniqPtr> patterns = pass.Patterns();
    EXPECT_GT(patterns.size(), 0);  // 至少有一个 pattern
}
```

### 2.2 验证不匹配场景

测试不符合条件的情况是否正确返回 `GRAPH_NOT_CHANGED`：

```c++
TEST_F(XxxFusionPassTest, unsupported_dtype_fail)
{
    // 构建不满足条件的图（如不支持的数据类型）
    std::vector<int64_t> dims_x{64, 32, 32, 32};
    Shape shape_x(dims_x);

    auto graph_builder = es::EsGraphBuilder("test");
    auto x = graph_builder.CreateInput(0, "x", DT_INT32, FORMAT_NCHW, shape_x.GetDims());
    auto output = es::SomeOp(x, ...);

    // 设置输入节点信息
    TensorDesc x_desc;
    x.GetProducer()->GetOutputDesc(0, x_desc);
    x_desc.SetDataType(DT_INT32);
    x_desc.SetShape(shape_x);
    x_desc.SetFormat(FORMAT_NCHW);
    x.GetProducer()->UpdateOutputDesc(0, x_desc);

    // 构建图并运行 pass
    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({output});
    CustomPassContext pass_context;
    ops::XxxFusionPass pass;
    Status status = pass.Run(graph, pass_context);
    
    // 期望：图未被修改
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
}
```

### 2.3 验证平台限制

```c++
TEST_F(XxxFusionPassTest, unsupported_platform_fail)
{
    // 设置不支持的平台
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.str_info.short_soc_version = "Ascend910B";  // 不支持的平台
    optiCompilationInfo.soc_version = "Ascend910B";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend910B"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

    // 构建图...
    // 运行 pass...
    
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
}
```

### 2.4 验证成功融合

```c++
TEST_F(XxxFusionPassTest, fusion_success)
{
    std::vector<int64_t> dims_x{64, 32, 32, 32};
    Shape shape_x(dims_x);

    auto graph_builder = es::EsGraphBuilder("test");
    auto x = graph_builder.CreateInput(0, "x", DT_FLOAT, FORMAT_NCHW, shape_x.GetDims());
    auto output = es::TargetOp(x, ...);

    // 设置输入节点信息
    TensorDesc x_desc;
    x.GetProducer()->GetOutputDesc(0, x_desc);
    x_desc.SetDataType(DT_FLOAT);
    x_desc.SetShape(shape_x);
    x_desc.SetFormat(FORMAT_NCHW);
    x.GetProducer()->UpdateOutputDesc(0, x_desc);

    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({output});
    CustomPassContext pass_context;
    ops::XxxFusionPass pass;
    Status status = pass.Run(graph, pass_context);
    
    // 期望：成功或未改变（取决于具体情况）
    EXPECT_TRUE(status == SUCCESS || status == GRAPH_NOT_CHANGED);
}
```

---

## 3. 验证融合结果

### 3.1 检查节点类型

```c++
// 检查是否存在目标类型的节点
bool found = false;
for (auto node : graph->GetAllNodes()) {
    AscendString type;
    node.GetType(type);
    if (type == "TargetOpType") {
        found = true;
        break;
    }
}
EXPECT_TRUE(found);
```

### 3.2 检查节点数量

```c++
int count = 0;
for (auto node : graph->GetAllNodes()) {
    AscendString type;
    node.GetType(type);
    if (type == "SomeOpType") {
        count++;
    }
}
EXPECT_EQ(count, expected_count);
```

### 3.3 检查输出 Shape

```c++
for (auto node : graph->GetAllNodes()) {
    AscendString type;
    node.GetType(type);
    if (type == "TargetOpType") {
        TensorDesc output_desc;
        node.GetOutputDesc(0, output_desc);
        Shape output_shape = output_desc.GetShape();
        // 验证 shape
        EXPECT_EQ(output_shape.GetDims(), expected_dims);
    }
}
```

### 3.4 检查输入重映射和 attr 转换

源/目标算子不同、输入顺序不同或 optional input 较多时，UT 不应只检查 pass 返回值。
至少要检查源节点是否被替换、目标节点是否存在、目标输入 desc 是否来自正确源输入、输出 desc 和关键 attr 是否正确。

```c++
EXPECT_EQ(CountNodes(graph, "SourceOpType"), expectFusion ? 0 : 1);
EXPECT_EQ(CountNodes(graph, "TargetOpType"), expectFusion ? 1 : 0);

if (expectFusion) {
    GNode targetNode = FindNode(graph, "TargetOpType");

    TensorDesc desc;
    targetNode.GetInputDesc(targetScaleIndex, desc);
    EXPECT_EQ(desc.GetDataType(), expectedScaleDtype);

    int64_t groupSize = 0;
    targetNode.GetAttr("group_size", groupSize);
    EXPECT_EQ(groupSize, expectedGroupSize);
}
```

---

## 4. 关键注意事项

### 4.1 必须设置输入节点信息

```c++
// ❌ 错误：未设置输入节点信息
auto x = graph_builder.CreateInput(0, "x", DT_FLOAT, FORMAT_NCHW, shape_x.GetDims());

// ✅ 正确：设置输入节点信息
auto x = graph_builder.CreateInput(0, "x", DT_FLOAT, FORMAT_NCHW, shape_x.GetDims());
TensorDesc x_desc;
x.GetProducer()->GetOutputDesc(0, x_desc);
x_desc.SetDataType(DT_FLOAT);
x_desc.SetShape(shape_x);
x_desc.SetFormat(FORMAT_NCHW);
x.GetProducer()->UpdateOutputDesc(0, x_desc);
```

### 4.2 平台信息必须正确设置

```c++
// 在 SetUpTestCase 和 SetUp 中都要设置
fe::PlatformInfo platformInfo;
fe::OptionalInfo optiCompilationInfo;
platformInfo.soc_info.ai_core_cnt = 64;
platformInfo.str_info.short_soc_version = "Ascend910_93";
optiCompilationInfo.soc_version = "Ascend910_93";
fe::PlatformInfoManager::Instance().platform_info_map_["Ascend910_93"] = platformInfo;
fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);
```

### 4.3 测试不同平台

```c++
TEST_F(XxxFusionPassTest, fusion_950_success)
{
    // 临时设置 Ascend950 平台
    fe::PlatformInfo platformInfo;
    platformInfo.str_info.short_soc_version = "Ascend950";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend950"] = platformInfo;
    
    // 测试代码...
}
```

### 4.4 可选输入构图

UT 构造源图时也要使用“完整输入数组 + 缺失 optional input 置 `nullptr`”的模式。
是否存在 optional input 可以放入测试参数或 CSV。

```c++
auto graphBuilder = es::EsGraphBuilder(kPassName);
auto inputs = graphBuilder.CreateInputs<totalInputNum>();

if (!param.hasBias) {
    inputs[biasIndex] = nullptr;
}
if (!param.hasScale) {
    inputs[scaleIndex] = nullptr;
}

auto y = es::SourceOp(inputs[xIndex], inputs[weightIndex], inputs[biasIndex],
    inputs[scaleIndex], attrs...);
```

注意：
- ES API 调用仍按 IR 固定输入顺序传参。
- `nullptr` 表示该位置输入不存在，不要把后续 optional input 前移。
- 如果融合涉及输入重映射，UT 要显式校验目标节点每个关键输入的 dtype/shape/format。

### 4.5 CSV 参数化 UT

case 维度较多时，推荐用 CSV 驱动测试，尤其适合 dtype、shape 维度、optional input 开关、
期望状态、期望是否融合、期望 attr 值等组合。

推荐 CMake 写法：

```cmake
set(XXX_FUSION_PASS_CSV
    ${CMAKE_CURRENT_SOURCE_DIR}/test_xxx_fusion_pass.csv)
configure_file(
    ${XXX_FUSION_PASS_CSV}
    ${CMAKE_BINARY_DIR}/tests/ut/op_graph/test_xxx_fusion_pass.csv
    COPYONLY)
if(TARGET ${OP_GRAPH_MODULE_NAME}_cases_obj)
    target_compile_definitions(${OP_GRAPH_MODULE_NAME}_cases_obj PRIVATE
        XXX_FUSION_PASS_CSV_PATH="${XXX_FUSION_PASS_CSV}")
endif()
```

UT 中优先使用公共字符串解析工具，例如 `Trim`、`SplitStr2Vec`、`ParseDtype`、`ParseBool`
和 `ParseIntOrDefault`，减少重复解析代码。

---

## 5. 完整测试用例模板

```c++
TEST_F(XxxFusionPassTest, fusion_nchw_float_success)
{
    // 1. 定义 shape
    std::vector<int64_t> dims_x{64, 32, 32, 32};
    Shape shape_x(dims_x);

    // 2. 构建图
    auto graph_builder = es::EsGraphBuilder("test");
    auto x = graph_builder.CreateInput(0, "x", DT_FLOAT, FORMAT_NCHW, shape_x.GetDims());
    auto output = es::TargetOp(x, {2, 2}, {2, 2}, {1, 1});

    // 3. 设置输入节点信息
    TensorDesc x_desc;
    x.GetProducer()->GetOutputDesc(0, x_desc);
    x_desc.SetDataType(DT_FLOAT);
    x_desc.SetShape(shape_x);
    x_desc.SetFormat(FORMAT_NCHW);
    x.GetProducer()->UpdateOutputDesc(0, x_desc);

    // 4. 构建图并运行 pass
    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({output});
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_before");
    
    CustomPassContext pass_context;
    ops::XxxFusionPass pass;
    Status status = pass.Run(graph, pass_context);
    
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_after");

    // 5. 验证结果
    EXPECT_TRUE(status == SUCCESS || status == GRAPH_NOT_CHANGED);

    // 6. 可选：进一步验证节点类型
    bool found_target = false;
    for (auto node : graph->GetAllNodes()) {
        AscendString type;
        node.GetType(type);
        if (type == "TargetOpType") {
            found_target = true;
        }
    }
    EXPECT_TRUE(found_target);
}
```

---

## 6. CMakeLists.txt

```cmake
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
#/
file(GLOB CURRENT_DIRS RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/*)
if(UT_TEST_ALL OR OP_GRAPH_UT)
    message("zxx ${OP_GRAPH_MODULE_NAME}")
    add_modules_ut_sources(HOSTNAME ${OP_GRAPH_MODULE_NAME} MODE PRIVATE DIR ${CMAKE_CURRENT_SOURCE_DIR})
endif()
```

---

## 7. 运行测试

```bash
cd /mnt/workspace/gitCode/cann/ops-nn
bash build.sh --opgraph -u --ops=算子名
```

---

## 8. 常见测试场景清单

| 测试场景 | 说明 |
|---------|------|
| pattern_test | 验证 Pattern 能正确创建 |
| unsupported_dtype_fail | 验证不支持的数据类型返回 NOT_CHANGED |
| unsupported_format_fail | 验证不支持的 Format 返回 NOT_CHANGED |
| unsupported_platform_fail | 验证不支持的平台返回 NOT_CHANGED |
| fusion_success | 验证正常融合场景 |
| different_shape | 验证不同 Shape 的场景 |
| different_platform | 验证不同平台的场景 |
