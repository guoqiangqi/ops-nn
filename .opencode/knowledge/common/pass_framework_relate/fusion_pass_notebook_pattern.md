# 自定义融合规则pass框架重构指南

## 概述

本指南介绍如何开发一个融合pass来实现自定义改图功能，
总体上，开发者通过继承GE提供的类并重写其方法来实现自定义融合pass，
接着调用注册宏将pass注册到指定阶段。

- 对于正常的融合规则重构，需要继承`PatternFusionPass`类实现自定义融合pass类，并通过`REG_FUSION_PASS`注册宏将pass注册到指定阶段。

下面，首先对一般场景下涉及的核心数据结构`PatternFusionPass`作出介绍，
其次介绍开发过程中需要重写的3个函数:`Patterns`、`MeetRequirements`与`Replacement`，
最后介绍了如何将pass注册到指定阶段。

## 1. PatternFusionPass

PatternFusionPass声明如下所示:

```c++
class PatternFusionPass : public FusionBasePass {
 public:
  Status Run(GraphPtr &graph, CustomPassContext &pass_context) override;
 protected:
  virtual std::vector<PatternUniqPtr> Patterns() = 0;
  virtual bool MeetRequirements(const std::unique_ptr<MatchResult> &match_result);
  virtual GraphUniqPtr Replacement(const std::unique_ptr<MatchResult> &match_result) = 0;
};
```

`Run`函数调用`Patterns`获取模板的拓扑pattern，将pattern在目标graph中逐一匹配，
调用`MeetRequirements`对匹配到的pattern作出是否需要被替换的判断，
最后通过`Replacement`获取目标结构，将满足替换条件的pattern进行替换。

## 2. 需要重写的3个函数：Patterns、MeetRequirements与Replacement

开发者通过继承`PatternFusionPass`并重写`Patterns`、`MeetRequirements`与`Replacement`方法实现自定义融合pass的开发：

| 函数             | 说明                                                         | 是否必须重写         |
| :--------------- | :----------------------------------------------------------- | :------------------- |
| Patterns    | 定义在目标图中匹配的模板拓扑。返回一个或多个图结构指针。     | 是                   |
| MeetRequirements | 对Patterns匹配到的图结构按条件进行过滤。输入匹配结果，返回布尔值。 | 否，默认直接返回true |
| Replacement      | 定义替换结构。输入匹配结果，返回图指针。                     | 是                   |

---

### Patterns

`Patterns`定义在目标图中匹配的一个或多个模板拓扑，
使用`EsGraphBuilder`构建一张DAG图来表达pattern，如下所示：

```c++
std::vector<PatternUniqPtr> Patterns() override {
  std::vector<PatternUniqPtr> patterns;
  // 使用EsGraphBuilder构建pattern
  auto graph_builder = es::EsGraphBuilder("pattern");
  // 此处定义pattern
  // ...
  // 初始化Pattern对象
  auto graph = graph_builder.BuildAndReset({xxx});
  auto pattern = std::make_unique<Pattern>(std::move(*graph));
  patterns.emplace_back(std::move(pattern));
  // 可以继续向patterns中添加多个pattern
  // ...
  return patterns;
}
```

`EsGraphBuilder`为图构建器类，用于构建计算图。
该类提供了创建输入、变量、标量、向量等图元素的函数，以及设置图属性和构建的功能。
下表列出了`EsGraphBuilder`中用于创建图元素的部分常用函数：

| 成员函数       | 说明                                                         |
| :------------- | :----------------------------------------------------------- |
| CreateInput    | 创建图输入节点，可以创建具有指定名称和类型的图输入节点。     |
| CreateConst    | 创建Const算子，支持数据类型int64_t 、int32_t 、uint64_t 、uint32_t 、float。 |
| CreateVector   | 创建向量常量，支持数据类型int64_t 、int32_t 、uint64_t 、uint32_t 、float。 |
| CreateScalar   | 创建标量常量，支持数据类型int64_t 、int32_t 、uint64_t 、uint32_t 、float。 |
| CreateVariable | 创建变量，需要显示指定变量名。                               |
| ...            | ...                                                          |


推荐开发者使用Eager Style API进行pattern的定义，其提供了定义输入、常量与算子等接口，
以下是使用Eager Style API定义一个ReLu单算子pattern的示例：

```c++
std::vector<PatternUniqPtr> patterns;
auto graph_builder = es::EsGraphBuilder("pattern");
auto data = graph_builder.CreateInput(0);
auto relu = es::Relu(data);
auto graph = graph_builder.BuildAndReset({relu});
auto pattern = std::make_unique<Pattern>(std::move(*graph));
patterns.emplace_back(std::move(pattern));
```

> **注意！**
> 
> - 用于匹配的pattern需要满足**自包含**(除了边界的输出算子，边界内所有算子的数据输出消费者都要在边界内)，
> 非自包含的pattern不会被匹配。
> 
> - 自定义pass基于**当前图**匹配，对子图的修改需要在子图中再次调用pass。

### 可选输入 Pattern

源算子含 optional input 时，Pattern 通常不需要枚举所有可选输入组合。框架匹配主要看最终非 `nullptr`
输入数量是否与实际图输入数量一致，不感知具体哪一个 optional input 被置空。

推荐做法：

1. 使用 `CreateInputs<总输入数>()` 一次性创建完整 IR 输入数组。
2. required input 保持非空。
3. 按“缺失 optional input 的数量”构造 N + 1 个 pattern，N 为 optional input 总数。
4. 缺失几个 optional input，就在 optional input 区间放几个 `nullptr`。
5. 调用 ES API 时仍按固定 IR 参数顺序传参，不要压缩实参顺序。

```c++
constexpr int requiredInputNum = 2;
constexpr int optionalInputNum = 8;
constexpr int totalInputNum = requiredInputNum + optionalInputNum;

for (int nullOptionalNum = 0; nullOptionalNum <= optionalInputNum; ++nullOptionalNum) {
    auto graphBuilder = es::EsGraphBuilder(kPassName);
    auto inputs = graphBuilder.CreateInputs<totalInputNum>();

    for (int i = requiredInputNum; i < requiredInputNum + nullOptionalNum; ++i) {
        inputs[i] = nullptr;
    }

    auto y = es::SourceOp(inputs[0], inputs[1], inputs[2], inputs[3], attrs...);
    auto graph = graphBuilder.BuildAndReset({y});
    auto pattern = std::make_unique<Pattern>(std::move(*graph));
    pattern->CaptureTensor({*y.GetProducer(), 0});
    patterns.emplace_back(std::move(pattern));
}
```

参考：`knowledge/example/ops-nn/quant_batch_matmul_v4_to_v3/`


---

### MeetRequirements

对于`Patterns`获取到的匹配结果，在`MeetRequirements`中进行筛选。
由上文`Run`函数的实现中可以看到，每个`MatchResult`类型的匹配结果作为`MeetRequirements`的入参，
通过`MatchResult`开发者可以获取匹配结果的信息进行筛选，
最后返回的布尔值作为是否替换该匹配结果的依据，如下所示：

```c++
bool MeetRequirements(const std::unique_ptr<MatchResult> &match_result) override {
  // 可以使用传入的match_result对匹配结果进行筛选
  // 满足条件返回true
  if (IsSatisfy(match_result)) {
    return true;
  }
  // 不满足条件返回false
  return false;
}
```

<a id="target0"></a>
`MatchResult`是匹配结果类，包含匹配结果的节点、连边等信息。
开发者可以使用`MatchResult`成员函数获取匹配结果的相关信息以进行筛选，
以下是使用`GetCapturedTensor`校验ReLu输出是否为动态shape的示例：

  ```c++
  NodeIo relu_output;
  if(match_result->GetCapturedTensor(0,relu_output) != GRAPH_SUCCESS){
    return false;
  }
  TensorDesc relu_out_tensor_desc;
  relu_output.node.GetOutputDesc(relu_output.index, relu_out_tensor_desc);
  if (relu_out_tensor_desc.GetShape().GetShapeSize() != -1){
    return false;
  }
  return true;
  ```

---

### Replacement

`Replacement`中定义目标结构，替换与`Patterns`中匹配且`MeetRequirements`为true的部分。
与`Patterns`一样，使用`EsGraphBuilder`定义结构，此处不再赘述：

```c++
GraphUniqPtr Replacement(const std::unique_ptr<MatchResult> &match_result) override {
  auto replacement_graph_builder = es::EsGraphBuilder("replacement");
  // 此处定义替换结构
  // ...
  return replacement_graph_builder.BuildAndReset({r_a});
}
```

### 算子替换与输入重映射 Replacement

当源算子和目标算子的输入顺序、输入数量不一致时，不要依赖 `SubgraphInput` 顺序猜测语义。
推荐显式维护“源 IR 输入 index -> 目标 IR 输入 index”的映射表，并用源节点的 `GetInputDesc`
判断该输入在实际图中是否存在。

关键点：

- replacement graph 的 `CreateInput(index++)` 使用连续边界输入序号。
- 目标 ES API 的实参使用目标 IR 固定位置。
- 构造目标节点后，用 `UpdateInputDesc(目标IR index, 源TensorDesc)` 恢复 dtype/shape/format。
- 输出 desc 和关键 attr 要从源节点复制或按版本语义转换。

```c++
const std::map<int, int> inputIndexMap {
    {sourceXIndex, targetXIndex},
    {sourceWeightIndex, targetWeightIndex},
    {sourceBiasIndex, targetBiasIndex},
};

int boundaryInputIndex = 0;
TensorDesc targetInputDesc[targetInputNum];
es::EsTensorHolder targetInput[targetInputNum];

for (auto [sourceIndex, targetIndex] : inputIndexMap) {
    if (sourceNode.GetInputDesc(sourceIndex, targetInputDesc[targetIndex]) == GRAPH_SUCCESS) {
        targetInput[targetIndex] = graphBuilder.CreateInput(boundaryInputIndex++);
    }
}

auto y = es::TargetOp(targetInput[targetXIndex], targetInput[targetWeightIndex],
    targetInput[targetBiasIndex], attrs...);
GNode targetNode = *y.GetProducer();

for (auto [sourceIndex, targetIndex] : inputIndexMap) {
    if (sourceNode.GetInputDesc(sourceIndex, targetInputDesc[targetIndex]) == GRAPH_SUCCESS) {
        targetNode.UpdateInputDesc(targetIndex, targetInputDesc[targetIndex]);
    }
}
```

> **注意！**
> 如果pass注册阶段在InferShape后，需要在`Replacement`中自行调用`GeUtils::InferShape`，
> 此外如果要使用`GeUtils::CheckNodeSupportOnAicore`判断目标结构是否支持，该函数的调用需要在InferShape之后。

---

## 3. 注册自定义融合pass

完成对融合pass的定义后，需要使用注册宏`REG_FUSION_PASS`将其注册到对应阶段，
如下是将名为`CustomFusionPass`的自定义pass注册到`kBeforeInferShape`阶段：

```c++
REG_FUSION_PASS(CustomFusionPass).Stage(CustomPassStage::kBeforeInferShape);
```

`CustomPassStage`是一个枚举类，可选值为：

| 枚举值                  | pass执行阶段                                           |
| :---------------------- | :----------------------------------------------------- |
| kBeforeInferShape       | InferShape前，注册在这个阶段的pass不需要自行infershape |
| kAfterInferShape        | InferShape后                                           |
| kAfterBuiltinFusionPass | 执行完内置融合pass后                                   |
| kCompatibleInherited    | 兼容旧框架继承阶段，迁移旧规则时可参考原规则执行阶段   |
| kInvalid                | 不生效                                                 |

---
