# 融合规则常见错误与解决方案

本文档记录融合规则重构过程中常见的问题、错误和解决方案。

---

## 1. ES API 可用性问题

### 问题描述
目标算子（如 MaxPoolWithArgmaxV1/V2）没有对应的 ES API，无法使用 `es::MaxPoolWithArgmaxV1()` 构建 Pattern。

### 如何检查 ES API 是否存在

**在 CANN 安装包中搜索**（唯一可靠方式）：

```bash
# 通过环境变量定位
echo $ASCEND_HOME_PATH
# 例如: /home/developer/Ascend/cann-9.0.0

# ES API 根目录包含三个子目录：es_nn/、es_math/、es_cv/
# 搜索特定算子
ls $ASCEND_HOME_PATH/aarch64-linux/include/es/es_nn/ | grep -i {OpType}
ls $ASCEND_HOME_PATH/aarch64-linux/include/es/es_math/ | grep -i {OpType}
```

**注意**：不要去 `build` 目录查找编译产物，构建顺序不可靠。

### 解决方案

#### 方案A：使用相似的现有 API 构建 Pattern（推荐）

当目标算子与现有 API 算子结构相似时，可以使用现有 API 构建 Pattern，在 MeetRequirements 中增加类型判断：

```c++
std::vector<PatternUniqPtr> Patterns() override {
    auto graph_builder = es::EsGraphBuilder("pattern");
    auto x = graph_builder.CreateInput(0);
    // 使用相似的算子（如 V3）构建 Pattern
    auto output = es::MaxPoolWithArgmaxV3(x, {1, 1}, {1, 1}, {0, 0});
    auto graph = graph_builder.BuildAndReset({output.y, output.argmax});
    auto pattern = std::make_unique<Pattern>(std::move(*graph));
    pattern->CaptureTensor({*output.y.GetProducer(), 0});
    return {std::move(pattern)};
}

bool MeetRequirements(const std::unique_ptr<MatchResult>& match_result) override {
    NodeIo node_io;
    match_result->GetCapturedTensor(0, node_io);
    
    AscendString type;
    node_io.node.GetType(type);
    std::string type_str = type.GetString();
    
    // 过滤掉不需要处理的类型
    if (type_str == "MaxPoolWithArgmaxV3") {
        return false;  // 已经是 V3，不需要替换
    }
    
    // 只处理 V1 和 V2
    if (type_str != "MaxPoolWithArgmaxV1" && type_str != "MaxPoolWithArgmaxV2") {
        return false;
    }
    
    return true;
}
```

#### 方案B：使用 CompliantNodeBuilder 手动构建

```c++
#include "compliant_node_builder.h"

// 在构建 Pattern 时
auto node = es::CompliantNodeBuilder(graph)
    .OpType("MaxPoolWithArgmaxV1")
    .Name("node_name")
    .IrDefInputs({
        {"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
    })
    .IrDefOutputs({
        {"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""},
        {"argmax", es::CompliantNodeBuilder::kEsIrOutputRequired, ""},
    })
    .IrDefAttrs({
        {"ksize", es::CompliantNodeBuilder::kEsAttrRequired, "ListInt", es::CreateFrom(std::vector<int64_t>{1,1,1,1})},
        {"strides", es::CompliantNodeBuilder::kEsAttrRequired, "ListInt", es::CreateFrom(std::vector<int64_t>{1,1,1,1})},
        {"pads", es::CompliantNodeBuilder::kEsAttrRequired, "ListInt", es::CreateFrom(std::vector<int64_t>{0,0,0,0})},
    })
    .Build();
```

---

## 2. Pattern 构建错误

### 错误：Pattern 只包含输入节点

**错误代码：**
```c++
// ❌ 错误：只有输入，没有算子
auto graph_builder = es::EsGraphBuilder("pattern");
auto x = graph_builder.CreateInput(0);
auto graph = graph_builder.BuildAndReset({x});  // 无法匹配任何有意义的结构
```

**正确做法：**
```c++
// ✅ 正确：包含完整的算子结构
auto graph_builder = es::EsGraphBuilder("pattern");
auto x = graph_builder.CreateInput(0);
auto output = es::SomeOp(x, ...);  // 必须包含算子
auto graph = graph_builder.BuildAndReset({output});
```

### 原因说明
Pattern 是"模板"，框架会在目标图中寻找与 Pattern 结构相同的子图。Pattern 必须定义完整的算子结构。

---

## 3. 工具函数未定义

### 错误信息
```
error: 'GetInputsInfo' was not declared in this scope
error: 'InferShape' was not declared in this scope
```

### 解决方案
这些是工具函数，需要自行实现。请参考 `fusion_pass_utils.md` 文档中的实现代码。

---

## 4. Replacement 返回 nullptr 导致错误

### 错误现象
测试返回神秘错误码 `1343242304`（十六进制 `0x50104040`）。

### 错误原因
在 Replacement 中返回 nullptr 会导致框架内部错误。

### ❌ 错误做法
```c++
GraphUniqPtr Replacement(...) {
    if (some_condition) {
        return nullptr;  // 会导致内部错误码
    }
    ...
}
```

### ✅ 正确做法
不要在 Replacement 中返回 nullptr。如果需要表示"不需要替换"，应该在 MeetRequirements 中返回 false。

```c++
bool MeetRequirements(...) {
    if (should_not_replace) {
        return false;  // 框架会返回 GRAPH_NOT_CHANGED
    }
    return true;
}

GraphUniqPtr Replacement(...) {
    // 假设到达这里就一定会替换
    // 一定返回有效指针
    ...
    return replace_graph;
}
```

---

## 5. InferShape 未调用

### 错误现象
替换后的节点丢失 Shape 和 DataType 信息，后续图优化或执行出错。

### 解决方案
在 Replacement 构建完成后必须调用 InferShape：

```c++
GraphUniqPtr Replacement(...) {
    // ... 构建 replacement ...
    
    GraphUniqPtr replace_graph = replace_graph_builder.BuildAndReset({outputs});
    
    // ⚠️ 必须调用
    if (InferShape(replace_graph, subgraph_inputs) != SUCCESS) {
        OPS_LOG_E(PASS_NAME.c_str(), "Infershape failed.");
        return nullptr;
    }
    
    return replace_graph;
}
```

---

## 6. 编译错误：符号未找到

### 错误信息
```
undefined reference to `ops::YourFusionPass::Patterns()`
```

### 解决方案
在头文件中的类声明前添加 visibility 属性：

```c++
// xxx_fusion_pass.h
class __attribute__((visibility("default"))) YourFusionPass : public PatternFusionPass {
    // ...
};
```

---

## 7. CaptureTensor 索引错误

### 错误现象
`GetCapturedTensor` 返回的节点与预期不符。

### 原因
CaptureTensor 的索引顺序与调用顺序一致，从 0 开始。

### 解决方案
使用常量定义索引，避免混淆：

```c++
// 定义常量
static const int64_t kCaptureOutputNode = 0;
static const int64_t kCaptureInputNode = 1;

// Pattern 中按顺序捕获
pattern->CaptureTensor({*output.GetProducer(), 0});   // index = 0
pattern->CaptureTensor({*input.GetProducer(), 0});    // index = 1

// 使用时用常量
NodeIo output_node;
match_result->GetCapturedTensor(kCaptureOutputNode, output_node);
```

---

## 8. CreateInput 参数不完整

### 错误现象
构建的输入节点信息为默认值（Format=ND, DataType=Float32）。

### 原因
在 Replacement 中使用了简化的 CreateInput 接口。

### ❌ 错误做法
```c++
auto x = replace_graph_builder.CreateInput(0);  // 只有索引，其他都是默认值
```

### ✅ 正确做法
```c++
auto x = replace_graph_builder.CreateInput(
    0,                      // 索引
    "x",                    // 名称
    input_dtypes[0],        // DataType
    input_formats[0],       // Format
    input_shapes[0].GetDims()  // Shape
);
```

---

## 9. Format 信息丢失

### 问题
InferShape 只能推导 Shape 和 DataType，无法推导 Format。

### 解决方案
手动更新节点的 Format 信息：

```c++
// 参考 add_layer_norm 中的 UpdateAddLayerNormFormat 函数
void UpdateNodeFormat(const Format& target_format, GNode& node) {
    for (int64_t i = 0; i < node.GetInputsSize(); i++) {
        TensorDesc input_desc;
        node.GetInputDesc(i, input_desc);
        input_desc.SetFormat(target_format);
        node.UpdateInputDesc(i, input_desc);
    }
}
```

---

## 10. 测试用例失败

### 常见失败原因

1. **平台版本未设置**
   ```c++
   // 在测试开始前设置平台
   fe::PlatformInfo platformInfo;
   platformInfo.str_info.short_soc_version = "Ascend910_93";
   fe::PlatformInfoManager::Instance().platform_info_map_["Ascend910_93"] = platformInfo;
   ```

2. **输入节点信息未设置**
   ```c++
   TensorDesc x_desc;
   x.GetProducer()->GetOutputDesc(0, x_desc);
   x_desc.SetDataType(DT_FLOAT);
   x_desc.SetShape(Shape({64, 32, 32, 32}));
   x_desc.SetFormat(FORMAT_NCHW);
   x.GetProducer()->UpdateOutputDesc(0, x_desc);
   ```

3. **期望值错误**
   ```c++
   // 当 Pattern 匹配到相同算子时，Replacement 可能不执行
   // 此时状态应该是 GRAPH_NOT_CHANGED 或 SUCCESS
   EXPECT_TRUE(status == SUCCESS || status == GRAPH_NOT_CHANGED);
   ```

---

## 11. 可选输入和输入重映射错误

### 错误：Pattern 没覆盖实际输入数量

**现象：** 源图中 optional input 数量不同的 case 无法匹配，pass 返回 `GRAPH_NOT_CHANGED`。

**原因：** 只构造了完整输入的 pattern，没有为缺失 optional input 的输入数量构造 pattern。

**解决：** 对 N 个 optional input 构造 N + 1 个 pattern，用 `nullptr` 调整可匹配输入数量。

### 错误：压缩 ES API 实参顺序

**现象：** Pattern 或 replacement 构图成功，但输入语义错位。

**错误做法：**
```c++
// bias 不存在时把 scale 前移，导致 IR 语义错位
auto y = es::SourceOp(x, weight, scale, offset, attrs...);
```

**正确做法：**
```c++
// 保持 IR 固定输入位置，缺失输入传 nullptr
auto y = es::SourceOp(x, weight, nullptr, scale, offset, attrs...);
```

### 错误：混用边界输入 index 和 IR 输入 index

**现象：** 源算子替换为目标算子后，目标节点输入 dtype/shape/format 不符合预期。

**原因：** `CreateInput(index++)` 的连续边界输入编号，被误当成目标算子的 IR 输入位置。

**解决：** 显式维护源/目标 IR 输入映射表：

```c++
const std::map<int, int> inputIndexMap {
    {sourceXIndex, targetXIndex},
    {sourceScaleIndex, targetScaleIndex},
    {sourceBiasIndex, targetBiasIndex},
};

int boundaryInputIndex = 0;
for (auto [sourceIndex, targetIndex] : inputIndexMap) {
    if (sourceNode.GetInputDesc(sourceIndex, targetInputDesc[targetIndex]) == GRAPH_SUCCESS) {
        targetInput[targetIndex] = graphBuilder.CreateInput(boundaryInputIndex++);
    }
}
```

### 错误：源/目标算子默认 attr 没转换

**现象：** 融合成功，但目标算子 attr 与预期不一致。

**解决：** 对源/目标默认值不同的 attr 在 `Replacement()` 中显式转换，并用 UT 覆盖。

```c++
int64_t groupSize = 0;
sourceNode.GetAttr("group_size", groupSize);
if (groupSize == -1) {
    groupSize = 0;
}
```

参考：`knowledge/example/ops-nn/quant_batch_matmul_v4_to_v3/`

---

## 快速排查清单

| 问题 | 检查项 |
|-----|-------|
| 编译错误 | 检查头文件 visibility 属性 |
| 链接错误 | 检查是否实现了所有纯虚函数 |
| 运行时错误码 | 检查 Replacement 是否返回 nullptr |
| Shape 丢失 | 检查是否调用了 InferShape |
| Format 错误 | 检查是否手动设置了 Format |
| Pattern 不匹配 | 检查 Pattern 是否包含完整算子结构 |
| optional input 不匹配 | 检查是否为缺失 optional input 数量构造 pattern |
| 输入映射错误 | 检查是否混用了边界输入 index 和 IR 输入 index |
| attr 结果错误 | 检查源/目标算子默认值是否需要转换 |
| UT 失败 | 检查平台信息和输入节点信息是否设置 |
