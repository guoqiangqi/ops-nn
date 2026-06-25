# 融合规则工具函数

本文档介绍融合规则重构过程中常用的工具函数，这些函数需要在代码中自行实现。

---

## 1. GetInputsInfo

### 功能
从 SubgraphInput 列表中提取每个输入的 Shape、DataType、Format 信息，用于构建 Replacement 时设置输入节点信息。

### 函数签名
```c++
static void GetInputsInfo(
    const std::vector<SubgraphInput>& subgraphInputs,
    std::vector<Shape>& inputShapes,
    std::vector<DataType>& inputDtypes,
    std::vector<Format>& inputFormats);
```

### 完整实现
```c++
static void GetInputsInfo(
    const std::vector<SubgraphInput>& subgraphInputs,
    std::vector<Shape>& inputShapes,
    std::vector<DataType>& inputDtypes,
    std::vector<Format>& inputFormats)
{
    for (const auto& subgraphInput : subgraphInputs) {
        auto matchNode = subgraphInput.GetAllInputs().at(0);
        TensorDesc tensorDesc;
        matchNode.node.GetInputDesc(matchNode.index, tensorDesc);
        inputShapes.emplace_back(tensorDesc.GetShape());
        inputDtypes.emplace_back(tensorDesc.GetDataType());
        inputFormats.emplace_back(tensorDesc.GetFormat());
    }
}
```

### 使用示例
```c++
GraphUniqPtr Replacement(const std::unique_ptr<MatchResult>& matchResult) override {
    std::vector<SubgraphInput> subgraphInputs;
    matchResult->ToSubgraphBoundary()->GetAllInputs(subgraphInputs);

    std::vector<Shape> inputShapes;
    std::vector<DataType> inputDtypes;
    std::vector<Format> inputFormats;
    GetInputsInfo(subgraphInputs, inputShapes, inputDtypes, inputFormats);

    // 使用提取的信息创建输入节点
    auto replaceGraphBuilder = es::EsGraphBuilder("replacement");
    auto rX = replaceGraphBuilder.CreateInput(
        0, "x", inputDtypes[0], inputFormats[0], inputShapes[0].GetDims());
    // ...
}
```

---

## 2. InferShape

### 功能
对 Replacement 图执行 Shape 和 DataType 推导。**必须在 Replacement 构建完成后调用**，否则替换后的节点会丢失 Shape/DataType 信息。

### 函数签名
```c++
static Status InferShape(
    const GraphUniqPtr& replaceGraph,
    const std::vector<SubgraphInput>& subgraphInputs);
```

### 完整实现
```c++
static Status InferShape(
    const GraphUniqPtr& replaceGraph,
    const std::vector<SubgraphInput>& subgraphInputs)
{
    OPS_LOG_D(kPassName.c_str(), "Begin infershape for replacements.");
    std::vector<Shape> inputShapes;
    for (const auto& subgraphInput : subgraphInputs) {
        auto matchNode = subgraphInput.GetAllInputs().at(0);
        TensorDesc tensorDesc;
        matchNode.node.GetInputDesc(matchNode.index, tensorDesc);
        inputShapes.emplace_back(tensorDesc.GetShape());
    }
    return GeUtils::InferShape(*replaceGraph, inputShapes);
}
```

### 使用示例
```c++
GraphUniqPtr Replacement(const std::unique_ptr<MatchResult>& matchResult) override {
    // ... 构建 replacement graph ...
    
    GraphUniqPtr replaceGraph = replaceGraphBuilder.BuildAndReset({outputs});
    
    // ⚠️ 必须调用 InferShape！
    if (InferShape(replaceGraph, subgraphInputs) != SUCCESS) {
        OPS_LOG_E(kPassName.c_str(), "Infershape for replacement failed.");
        return nullptr;
    }
    
    return replaceGraph;
}
```

### ⚠️ 重要提示
- 如果不调用 InferShape，替换后的节点会丢失 Shape 和 DataType 信息
- InferShape 无法推导 Format 信息，需要手动设置（见下文）

### 输入 desc 保留与重映射

源算子替换为目标算子的融合经常存在源/目标算子输入个数不同、顺序不同的问题。此时推荐维护固定
IR index 映射表，不要用边界输入顺序表达语义。

```c++
const std::map<int, int> inputIndexMap {
    {sourceXIndex, targetXIndex},
    {sourceWeightIndex, targetWeightIndex},
    {sourceScaleIndex, targetScaleIndex},
    {sourceBiasIndex, targetBiasIndex},
};

int boundaryInputIndex = 0;
TensorDesc targetInputDesc[targetInputNum];
es::EsTensorHolder targetInput[targetInputNum];

for (auto [sourceIndex, targetIndex] : inputIndexMap) {
    if (sourceNode.GetInputDesc(sourceIndex, targetInputDesc[targetIndex]) == GRAPH_SUCCESS) {
        targetInput[targetIndex] = replaceGraphBuilder.CreateInput(boundaryInputIndex++);
    }
}

auto y = es::TargetOp(targetInput[targetXIndex], targetInput[targetWeightIndex],
    targetInput[targetScaleIndex], targetInput[targetBiasIndex], attrs...);
GNode targetNode = *y.GetProducer();

for (auto [sourceIndex, targetIndex] : inputIndexMap) {
    if (sourceNode.GetInputDesc(sourceIndex, targetInputDesc[targetIndex]) == GRAPH_SUCCESS) {
        targetNode.UpdateInputDesc(targetIndex, targetInputDesc[targetIndex]);
    }
}

TensorDesc outputDesc;
sourceNode.GetOutputDesc(0, outputDesc);
targetNode.UpdateOutputDesc(0, outputDesc);
```

注意：
- `CreateInput(boundaryInputIndex++)` 是 replacement graph 的连续边界输入编号。
- `targetInput[targetIndex]` 是目标算子的固定 IR 输入位置，二者不要混用。
- optional input 是否存在用 `GetInputDesc(sourceIndex, desc) == GRAPH_SUCCESS` 判断。

### attr 默认值转换

源/目标算子 attr 默认值不一致时，在 `Replacement()` 中显式转换，并在 UT 中覆盖默认值 case。

```c++
int64_t groupSize = 0;
sourceNode.GetAttr("group_size", groupSize);
if (groupSize == -1) {
    groupSize = 0;
}
```

---

## 3. IsScaler（可选工具函数）

### 功能
判断 Shape 是否为标量（0维）。

### 实现
```c++
static bool IsScaler(const Shape& shape)
{
    return shape.GetDims().size() == 0;
}
```

---

## 4. IsDynamicShape（可选工具函数）

### 功能
判断 Shape 是否为动态形状。

### 实现
```c++
static bool IsDynamicShape(const Shape& shape)
{
    return shape.GetShapeSize() == -1;
}
```

---

## 5. IsTargetPlatform

### 功能
检查当前平台是否为目标平台（Ascend910_93、Ascend950等）。

### 实现
```c++
bool IsTargetPlatform()
{
    PlatformInfo platformInfo;
    OptionalInfo optionalInfo;
    OP_LOGE_IF(
        PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platformInfo, optionalInfo) != SUCCESS,
        false, kPassName.c_str(), "Get platform_info failed.");
    
    const std::string soc = platformInfo.str_info.short_soc_version;
    
    // 根据需要修改支持的版本列表，注意，如果旧版本融合规则识别到Ascend910_95，需要在新版本转换为Ascend950，
    bool isSupported = (soc == "Ascend910_93") || 
                       (soc == "Ascend950");
    if (!isSupported) {
        OPS_LOG_D(kPassName.c_str(), "Platform %s is not supported.", soc.c_str());
        return false;
    }
    return true;
}
```

### 常见平台版本
| 版本标识 | 说明 |
|----------|------|
| Ascend910_93 | 910B 系列 |
| Ascend950 | 950 系列 |

---

## 6. 代码模板

### 完整的工具函数集合模板
```c++
namespace ops {

static const std::string kPassName = "YourFusionPass";

static void GetInputsInfo(
    const std::vector<SubgraphInput>& subgraphInputs,
    std::vector<Shape>& inputShapes,
    std::vector<DataType>& inputDtypes,
    std::vector<Format>& inputFormats)
{
    for (const auto& subgraphInput : subgraphInputs) {
        auto matchNode = subgraphInput.GetAllInputs().at(0);
        TensorDesc tensorDesc;
        matchNode.node.GetInputDesc(matchNode.index, tensorDesc);
        inputShapes.emplace_back(tensorDesc.GetShape());
        inputDtypes.emplace_back(tensorDesc.GetDataType());
        inputFormats.emplace_back(tensorDesc.GetFormat());
    }
}

static Status InferShape(
    const GraphUniqPtr& replaceGraph,
    const std::vector<SubgraphInput>& subgraphInputs)
{
    std::vector<Shape> inputShapes;
    for (const auto& subgraphInput : subgraphInputs) {
        auto matchNode = subgraphInput.GetAllInputs().at(0);
        TensorDesc tensorDesc;
        matchNode.node.GetInputDesc(matchNode.index, tensorDesc);
        inputShapes.emplace_back(tensorDesc.GetShape());
    }
    return GeUtils::InferShape(*replaceGraph, inputShapes);
}

bool IsTargetPlatform()
{
    PlatformInfo platformInfo;
    OptionalInfo optionalInfo;
    OP_LOGE_IF(
        PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platformInfo, optionalInfo) != SUCCESS,
        false, kPassName.c_str(), "Get platform_info failed.");
    
    const std::string soc = platformInfo.str_info.short_soc_version;
    bool isSupported = (soc == "Ascend910_93") || (soc == "Ascend950");
    
    if (!isSupported) {
        OPS_LOG_D(kPassName.c_str(), "Platform %s is not supported.", soc.c_str());
        return false;
    }
    return true;
}

} // namespace ops
```

---

## 7. 需要的头文件

```c++
#include "es_nn_ops.h"           // 或 es_math_ops.h
#include "platform/platform_info.h"
#include "ge/ge_utils.h"
#include "common/inc/error_util.h"
```
