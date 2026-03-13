# 基于Pattern匹配实现Pass - 学习笔记

## 一、概述

基于Pattern匹配实现Pass是一种更高效的融合Pass开发方式，通过图结构匹配与替换接口实现Pass的构建。整个融合行为分为三个步骤：

1. **匹配**：通过Pattern定义子图结构，进行子图结构的匹配查找
2. **决策**：根据匹配结果，结合更具体的条件，判断该匹配是否满足融合要求
3. **替换**：在确认可融合后，执行图结构的替换操作，完成优化

## 二、核心概念

### 1. Pattern（模式）
Pattern用于描述子图结构特征的模板或规则，通过图匹配算法在Graph中查找符合特定规则的子图。

### 2. PatternMatcher（匹配器）
执行匹配算法的核心对象，接收一个Pattern，按照Pattern中定义的子图结构去Graph中查找符合定义的子图。

### 3. GraphRewriter（重写器）
执行改图的核心对象，接收匹配到的子图边界及目标Replacement图，将原子图节点替换为Replacement中的节点结构，完成图的重构。

## 三、两种开发场景

### 场景1：通用子图融合（1:1或复杂拓扑替换）

适用于需匹配完整子图结构并整体替换为另一子图的场景。

#### 基类：PatternFusionPass

```cpp
class PatternFusionPass : public FusionBasePass {
 public:
  Status Run(GraphPtr &graph, CustomPassContext &pass_context) override;
 protected:
  virtual std::vector<PatternUniqPtr> Patterns() = 0;
  virtual bool MeetRequirements(const std::unique_ptr<MatchResult> &match_result);
  virtual GraphUniqPtr Replacement(const std::unique_ptr<MatchResult> &match_result) = 0;
};
```

#### 需要重写的函数

| 函数 | 说明 | 是否必须重写 |
|------|------|-------------|
| Patterns | 定义在目标图中匹配的模板拓扑；返回一个或多个图结构指针 | 是 |
| MeetRequirements | 对Patterns匹配到的图结构按条件进行过滤；输入匹配结果，返回布尔值 | 否，默认返回true |
| Replacement | 定义替换结构；输入匹配结果，返回图指针 | 是 |

#### Patterns函数实现

使用EsGraphBuilder构建Pattern：

```cpp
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

使用ES API定义Pattern示例（ReLu单算子）：

```cpp
std::vector<PatternUniqPtr> patterns;
auto graph_builder = es::EsGraphBuilder("pattern");
auto data = graph_builder.CreateInput(0);
auto relu = es::Relu(data);
auto graph = graph_builder.BuildAndReset({relu});
auto pattern = std::make_unique<Pattern>(std::move(*graph));
patterns.emplace_back(std::move(pattern));
```

#### Capture捕获Tensor

使用CaptureTensor捕获Pattern中的Tensor，以便在MatchResult中获取：

```cpp
Pattern &CaptureTensor(const NodeIo &node_io);

struct NodeIo {
  GNode node;
  int64_t index;
};
```

示例：

```cpp
auto graph_builder = es::EsGraphBuilder("pattern");
auto data = graph_builder.CreateInput(0);
auto relu = es::Relu(data);
auto graph = graph_builder.BuildAndReset({relu});
auto pattern = std::make_unique<Pattern>(std::move(*graph));
pattern->CaptureTensor({*relu.GetProducer(), 0})
patterns.emplace_back(std::move(pattern));
```

#### PatternMatcherConfig配置

构造自定义Pass可以传入PatternMatcherConfig，以使能Const值匹配能力与IR属性及其值匹配能力。

```cpp
explicit PatternFusionPass(std::unique_ptr<PatternMatcherConfig> match_config);
```

使用PatternMatcherConfigBuilder构造配置：

- **EnableConstValueMatch**：开启Const值匹配，在匹配过程中将对Pattern中定义的Const/Constant进行值的匹配
- **EnableIrAttrMatch**：开启IR属性及其值匹配，Pass将在Pattern匹配过程中对Pattern中节点上携带的IR属性的数量和值进行匹配

示例：

```cpp
explicit CustomFusionPass() : PatternFusionPass(PatternMatcherConfigBuilder().EnableConstValueMatch().Build()) {}
```

#### MeetRequirements函数实现

对匹配结果进行筛选：

```cpp
bool MeetRequirements(const std::unique_ptr<MatchResult> &match_result) override {
  if (IsSatisfy(match_result)) {
    return true;
  }
  return false;
}
```

使用MatchResult获取信息示例（校验ReLu输出是否为动态shape）：

```cpp
NodeIo relu_output;
if(match_result->GetCapturedTensor(0, relu_output) != GRAPH_SUCCESS){
  return false;
}
TensorDesc relu_out_tensor_desc;
relu_output.node.GetOutputDesc(relu_output.index, relu_out_tensor_desc);
if (relu_out_tensor_desc.GetShape().GetShapeSize() != -1){
  return false;
}
return true;
```

#### Replacement函数实现

定义目标结构：

```cpp
GraphUniqPtr Replacement(const std::unique_ptr<MatchResult> &match_result) override {
  auto replacement_graph_builder = es::EsGraphBuilder("replacement");
  // 此处定义替换结构
  // ...
  return replacement_graph_builder.BuildAndReset({r_a});
}
```

**注意**：如果Pass注册阶段在InferShape后，需要在Replacement中自行调用GeUtils::InferShape。如果要使用GeUtils::CheckNodeSupportOnAicore判断目标结构是否支持，该函数的调用需要在InferShape之后。

#### 注册自定义融合Pass

使用REG_FUSION_PASS注册宏：

```cpp
REG_FUSION_PASS(CustomFusionPass).Stage(CustomPassStage::kBeforeInferShape);
```

### 场景2：单节点替换（单节点替换为N个节点）

#### 基类：DecomposePass

```cpp
class CustomOne2NPass : public DecomposePass {
 public:
  CustomOne2NPass(const std::vector<AscendString> &op_types) : DecomposePass(op_types) {}
```

与通用子图融合场景类似，需要重写MeetRequirements与Replacement，但入参类型不再是MatchResult而是GNode：

```cpp
bool MeetRequirements(const GNode &matched_node) override {
    ...
}
GraphUniqPtr Replacement(const GNode &matched_node) override {
    ...
}
```

#### 注册自定义融合Pass

使用REG_DECOMPOSE_PASS注册宏：

```cpp
REG_DECOMPOSE_PASS(CustomOne2NPass, {"Conv2D"}).Stage(CustomPassStage::kAfterInferShape);
```

## 四、开发示例（MatMul+Add融合为GEMM）

### 修改前后的图结构

```
// 修改前：
//       a  b
//       \ /                a    b    c
//      MatMul     c   ==>   \   |   /
//         \      /            GEMM
//            Add
```

### 1. 包含头文件

```cpp
#include <iostream>
#include "ge/fusion/pass/pattern_fusion_pass.h"
#include "es_all_ops.h"
```

### 2. 实现自定义Pass

```cpp
class FuseMatMulAndAddPass : public PatternFusionPass {
 protected:
  // 重写Patterns
  std::vector<PatternUniqPtr> Patterns() override {
    std::cout << "Define pattern for FuseMatMulAndAddPass" << std::endl;
    std::vector<PatternUniqPtr> patterns;
    auto graph_builder0 = es::EsGraphBuilder("pattern0");
    auto [a0, b0, c0] = graph_builder0.CreateInputs<3>();
    auto matmul0 = es::MatMul(a0, b0);
    auto add0 = es::Add(matmul0, c0);
    auto graph0 = graph_builder0.BuildAndReset({add0});
    auto pattern0 = std::make_unique<Pattern>(std::move(*graph0));
    patterns.emplace_back(std::move(pattern0));
    return patterns;
  }
  
  // 重写Replacement
  GraphUniqPtr Replacement(const std::unique_ptr<MatchResult> &match_result) override {
    std::cout << "Define replacement for FuseMatMulAndAddPass" << std::endl;
    auto replace_graph_builder = es::EsGraphBuilder("replacement");
    auto [r_a, r_b, r_c] = replace_graph_builder.CreateInputs<3>();
    auto alpha_const = replace_graph_builder.CreateScalar(1);
    auto beta_const = replace_graph_builder->CreateScalar(1);
    auto gemm = es::GEMM(r_a, r_b, r_c, alpha_const, beta_const);
    return replace_graph_builder.BuildAndReset({gemm});
  }
};
```

### 3. 注册自定义融合Pass

```cpp
REG_FUSION_PASS(FuseMatMulAndAddPass).Stage(CustomPassStage::kBeforeInferShape);
```

## 五、使用自定义Pass

### 1. 编译动态库

将改图函数编译成仅以".so"结尾的动态库文件。

### 2. 部署动态库

执行make install命令，将动态库文件安装到：
```
${INSTALL_DIR}/opp/vendors/*xxx*/custom_fusion_passes/
```

- `${INSTALL_DIR}`：CANN软件安装路径，默认为 `/usr/local/Ascend/cann`
- `*xxx*`：有且仅有一层自定义目录
- `custom_fusion_passes`：该目录下不能有子目录

### 3. 编译模型

支持以下入口编译模型：
- 使用ATC工具进行模型转换
- 编译Graph为离线模型
- 编译并运行Graph

## 六、结果验证

### 设置环境变量

设置 `DUMP_GE_GRAPH` 环境变量以dump图文件。

### 查看图文件

程序执行完毕后，会在当前路径生成 `ge_onnx*.pbtxt` 等图文件，使用Netron等可视化软件查看。

### 不同阶段的图文件

**在InferShape之前执行：**
- `ge_onnx_xxxx_PreRunBegin.pbtxt`：融合前的图
- `ge_onnx_xxxx_RunCustomPassBeforeInfershape.pbtxt`：融合后的图

## 七、注意事项

1. **Pattern自包含性**：用于匹配的Pattern需要满足自包含（除了边界的输出算子，边界内所有算子的数据输出消费者都要在边界内），非自包含的Pattern不会被匹配
2. **InferShape调用**：如果Pass注册阶段在InferShape后，需要在Replacement中自行调用GeUtils::InferShape
3. **AICore支持检查**：如果要使用GeUtils::CheckNodeSupportOnAicore判断目标结构是否支持，该函数的调用需要在InferShape之后

## 八、参考资源

- 官方文档: https://www.hiascend.com/document/detail/zh/canncommercial/850/graph/graphdevg/atlasag_25_0093.html
- 样例源码: https://gitcode.com/cann/ge/blob/master/examples/fusion_pass/1_fuse_matmul_add_pass/README.md
- 融合Pass样例: https://gitcode.com/cann/ge/tree/8.5.0/examples/fusion_pass
