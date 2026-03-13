# AddLayerNormFusionPass 代码文档

## 概述

`AddLayerNormFusionPass` 是一个图融合优化 Pass，用于将特定的算子模式融合为 `AddLayerNorm` 算子，以提升计算性能。

### 融合模式

该 Pass 支持两种场景的融合：

**场景一**：
```
    Add
     |
    Add
     |
   Cast
     |
LayerNorm
     |
   Cast
```
融合为：
```
AddLayerNorm(with bias)
```

**场景二**：
```
    Add
     |
    Add
     |
   Cast
     |
LayerNorm
     |
   Cast
     |
   op
```
融合为：
```
AddLayerNorm(with bias)
        |
      cast
        |
       op
```

**注意**：该 Pass 仅支持 `Ascend910_93` 和 `Ascend950` 平台。

---

## 类结构

### AddLayerNormFusionPass 类

```cpp
class AddLayerNormFusionPass : public PatternFusionPass
```

继承自 `PatternFusionPass`，重写了三个核心虚函数：
- `Patterns()` - 定义融合模式
- `MeetRequirements()` - 验证融合条件
- `Replacement()` - 执行图替换

---

## 函数详解

### 1. Patterns()

```cpp
std::vector<PatternUniqPtr> AddLayerNormFusionPass::Patterns()
```

**功能**：返回所有需要匹配的图模式。

**实现**：
```cpp
std::vector<PatternUniqPtr> pattern_graphs;
pattern_graphs.emplace_back(MakePatternForLayernorm(false));    // 场景一 + LayerNorm
pattern_graphs.emplace_back(MakePatternForLayernorm(true));     // 场景二 + LayerNorm
pattern_graphs.emplace_back(MakePatternForLayernormV3(false));  // 场景一 + LayerNormV3
pattern_graphs.emplace_back(MakePatternForLayernormV3(true));   // 场景二 + LayerNormV3
return pattern_graphs;
```

**返回值**：包含 4 个模式，分别对应：
- LayerNorm + 场景一
- LayerNorm + 场景二
- LayerNormV3 + 场景一
- LayerNormV3 + 场景二

---

### 2. MeetRequirements()

```cpp
bool AddLayerNormFusionPass::MeetRequirements(const std::unique_ptr<MatchResult>& match_result)
```

**功能**：检查匹配到的模式是否满足融合条件。

**参数**：
- `match_result` - 模式匹配结果

**检查流程**：
1. **平台检查**：`IsTargetPlatform()` - 确认平台为 Ascend910_93 或 Ascend950
2. **属性检查**：`IsBeginNormAxisRight()` - 确认 begin_norm_axis 为 -1 或最后一维
3. **输入检查**：`IsAllInputShapeAndDtypeValid()` - 检查所有输入的 shape 和 dtype
4. **控制边检查**：`IsCast1HasControlEdge()` - 确保 Cast1 节点没有控制边

**返回值**：
- `true` - 满足所有融合条件
- `false` - 不满足融合条件

---

### 3. Replacement()

```cpp
GraphUniqPtr AddLayerNormFusionPass::Replacement(const std::unique_ptr<MatchResult>& match_result)
```

**功能**：构建替换图，将融合模式替换为 AddLayerNorm 算子。

**参数**：
- `match_result` - 模式匹配结果

**执行流程**：

#### 步骤 1：获取子图输入信息
```cpp
std::vector<SubgraphInput> subgraph_inputs;
match_result->ToSubgraphBoundary()->GetAllInputs(subgraph_inputs);

std::vector<Shape> input_shapes;
std::vector<DataType> input_dtpyes;
std::vector<Format> input_formats;
GetInputsInfo(subgraph_inputs, input_shapes, input_dtpyes, input_formats);
```

获取 5 个输入：
- `x1` - 第一个输入张量
- `x2` - 第二个输入张量
- `gamma` - LayerNorm 的缩放参数
- `beta` - LayerNorm 的偏移参数
- `bias` - 偏置参数

#### 步骤 2：创建替换图构建器
```cpp
auto replace_graph_builder = es::EsAddGraphBuilder("replacement");
```

#### 步骤 3：创建输入节点
```cpp
auto r_x1 = replace_graph_builder.CreateInput(0, "x1", input_dtpyes[0], input_formats[0], input_shapes[0].GetDims());
auto r_x2 = replace_graph_builder.CreateInput(1, "x2", input_dtypes[1], input_formats[1], input_shapes[1].GetDims());
auto r_gamma = replace_graph_builder.CreateInput(2, "gamma", input_dtypes[2], input_formats[2], input_shapes[2].GetDims());
auto r_beta = replace_graph_builder.CreateInput(3, "beta", input_dtypes[3], input_formats[3], input_shapes[3].GetDims());
auto r_bias = replace_graph_builder.CreateInput(4, "bias", input_dtypes[4], input_formats[4], input_shapes[4].GetDims());
```

#### 步骤 4：获取 LayerNorm 的 epsilon 属性
```cpp
NodeIo layer_norm_node;
match_result->GetCapturedTensor(kLayerNormCaptureIdx, layer_norm_node);
float32_t attr_epsilion;
layer_norm_node.node.GetAttr("epsilon", attr_epsilion);
```

#### 步骤 5：创建 AddLayerNorm 节点
```cpp
auto addlayernorm = es::AddLayerNorm(r_x1, r_x2, r_gamma, r_beta, r_bias, attr_epsilion, true);
```

#### 步骤 6：更新格式信息
```cpp
GNode addlayernorm_node = *addlayernorm.y.GetProducer();
auto layernorm_node_format = input_formats[2];
UpdateAddLayerNormFormat(layernorm_node_format, addlayernorm_node);
```

#### 步骤 7：构建输出
```cpp
std::vector<es::EsTensorHolder> replace_outputs = {addlayernorm.y, addlayernorm.mean, addlayernorm.rstd};

// 如果是场景二，需要额外输出 cast 节点
if (output_num == KMatchResultOutputsNumInSituation2) {
    replace_outputs.emplace_back(es::Cast(addlayernorm.x, DT_FLOAT));
}
```

#### 步骤 8：构建替换图并推断形状
```cpp
GraphUniqPtr replaceGraph = replace_graph_builder.BuildAndReset(replace_outputs);
InferShape(replaceGraph, subgraph_inputs);
```

**返回值**：替换后的图

---

## 辅助函数详解

### 4. MakePatternForLayernorm()

```cpp
PatternUniqPtr MakePatternForLayernorm(bool make_cast1_as_output)
```

**功能**：创建 LayerNorm 的融合模式。

**参数**：
- `make_cast1_as_output` - 是否将 Cast1 作为输出（场景二为 true）

**模式构建**：
```cpp
auto [x1, x2, gamma, beta, bias] = graph_builder.CreateInputs<5>();
auto add1 = x2 + bias;           // x2 + bias
auto add2 = x1 + add1;           // x1 + (x2 + bias)
auto cast1 = es::Cast(add2, DT_FLOAT);           // cast to float32
auto [y, mean, variance] = es::LayerNorm(cast1, gamma, beta);
y = es::Cast(y, DT_FLOAT16);     // cast to float16
```

**捕获节点**：
- `kLayerNormCaptureIdx (0)` - LayerNorm 节点
- `kAdd1CaptureIdx (1)` - Add1 节点
- `kAdd2CaptureIdx (2)` - Add2 节点
- `kCast1CaptureIdx (3)` - Cast1 节点

---

### 5. MakePatternForLayernormV3()

```cpp
PatternUniqPtr MakePatternForLayernormV3(bool make_cast1_as_output)
```

**功能**：创建 LayerNormV3 的融合模式。

**参数**：
- `make_cast1_as_output` - 是否将 Cast1 作为输出

**与 MakePatternForLayernorm 的区别**：
- 使用 `es::LayerNormV3` 替代 `es::LayerNorm`
- LayerNormV3 返回 `[y, mean, rstd]` 而不是 `[y, mean, variance]`

---

### 6. IsTargetPlatform()

```cpp
bool IsTargetPlatform()
```

**功能**：检查当前平台是否支持该融合 Pass。

**支持的平台**：
- `Ascend910_93`
- `Ascend950`

**实现**：
```cpp
PlatformInfo platform_info;
PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platform_info, optional_info);
const std::string soc = platform_info.str_info.short_soc_version;
return (soc == "Ascend910_93") || (soc == "Ascend950");
```

---

### 7. IsBeginNormAxisRight()

```cpp
bool IsBeginNormAxisRight(const std::unique_ptr<MatchResult>& match_result)
```

**功能**：检查 LayerNorm 的 begin_norm_axis 属性是否正确。

**检查条件**：
- `begin_norm_axis == -1` 或
- `begin_norm_axis == x1_last_dim`（最后一维）

**返回值**：
- `true` - begin_norm_axis 正确
- `false` - begin_norm_axis 不正确

---

### 8. IsAdd1InputValid()

```cpp
bool IsAdd1InputValid(const GNode& add1_node, const AscendString& add1_node_name)
```

**功能**：检查 Add1 节点的输入是否有效。

**检查项**：

1. **Shape 检查**：
   - 两个输入的 shape 不能相同（不支持逐元素相加）
   - 两个输入不能是标量
   - 两个输入不能是动态 shape
   - 两个输入的最后一维必须相同

2. **数据类型检查**：
   - 两个输入的数据类型必须相同
   - 数据类型必须是 `DT_FLOAT16` 或 `DT_BF16`

**返回值**：
- `true` - 输入有效
- `false` - 输入无效

---

### 9. IsLayerNormInputValid()

```cpp
bool IsLayerNormInputValid(
    const GNode& add1_node,
    const GNode& layer_norm_node,
    const AscendString& layer_norm_node_name)
```

**功能**：检查 LayerNorm 节点的输入是否有效。

**检查项**：

1. **Gamma/Beta Shape 检查**：
   - gamma 和 beta 的 shape 必须是一维的
   - gamma 和 beta 的 shape 必须相同
   - gamma/beta 不能是动态 shape
   - gamma/beta 的维度必须与 add1 输入的最后一维相同

2. **Gamma/Beta 数据类型检查**：
   - gamma 和 beta 的数据类型必须相同
   - 数据类型必须是 `DT_FLOAT`

**返回值**：
- `true` - 输入有效
- `false` - 输入无效

---

### 10. IsAllInputShapeAndDtypeValid()

```cpp
bool IsAllInputShapeAndDtypeValid(const std::unique_ptr<MatchResult>& match_result)
```

**功能**：检查所有节点的输入 shape 和 dtype 是否有效。

**检查流程**：
1. 检查 Add1 节点的输入：`IsAdd1InputValid()`
2. 检查 Add2 节点的输入：`IsAdd2InputValid()`
3. 检查 LayerNorm 节点的输入：`IsLayerNormInputValid()`

**返回值**：
- `true` - 所有输入有效
- `false` - 存在无效输入

---

## 调用流程

### Pass 执行流程

```
1. Patterns()
   ├── MakePatternForLayernorm(false)    // 场景一 + LayerNorm
   ├── MakePatternForLayernorm(true)     // 场景二 + LayerNorm
   ├── MakePatternForLayernormV3(false)  // 场景一 + LayerNormV3
   └── MakePatternForLayernormV3(true)   // 场景二 + LayerNormV3

2. MeetRequirements(match_result)
   ├── IsTargetPlatform()
   ├── IsBeginNormAxisRight(match_result)
   │   └── 获取 LayerNorm 节点的 begin_norm_axis 属性
   ├── IsAllInputShapeAndDtypeValid(match_result)
   │   ├── IsAdd1InputValid()
   │   ├── IsAdd2InputValid()
   │   └── IsLayerNormInputValid()
   └── IsCast1HasControlEdge()

3. Replacement(match_result)
   ├── 获取子图输入信息
   ├── 创建替换图构建器
   ├── 创建输入节点 (x1, x2, gamma, beta, bias)
   ├── 获取 LayerNorm 的 epsilon 属性
   ├── 创建 AddLayerNorm 节点
   ├── 更新格式信息
   ├── 构建输出
   │   ├── addlayernorm.y
   │   ├── addlayernorm.mean
   │   ├── addlayernorm.rstd
   │   └── (场景二) es::Cast(addlayernorm.x, DT_FLOAT)
   ├── 构建替换图
   └── 推断形状
```

### 数据流图

**原始模式**：
```
x1 ──┐
     ├─ Add2 ── Cast1 ──┬─ LayerNorm ── Cast2 ── y
x2 ──┘                  │            │
bias ── Add1 ───────────┘            ├─ mean
gamma ───────────────────────────────┤
beta ────────────────────────────────┴─ variance/rstd
```

**融合后**：
```
x1 ──┐
     │
x2 ──┤
     ├─ AddLayerNorm ── y
bias ─┤              ├─ mean
     │              └─ rstd
gamma ──┤
        │
beta ───┘
```

---

## 关键常量

```cpp
const std::string kPassName = "AddLayerNormFusionPass";
const int64_t KMatchResultOutputsNumInSituation2 = 4;  // 场景二的输出个数
const int64_t kLayerNormCaptureIdx = 0l;               // LayerNorm 节点捕获索引
const int64_t kAdd1CaptureIdx = 1l;                    // Add1 节点捕获索引
const int64_t kAdd2CaptureIdx = 2l;                    // Add2 节点捕获索引
const int64_t kCast1CaptureIdx = 3l;                   // Cast1 节点捕获索引
```

---

## Pass 注册

```cpp
REG_FUSION_PASS(AddLayerNormFusionPass).Stage(CustomPassStage::kAfterInferShape);
```

该 Pass 在 `kAfterInferShape` 阶段执行，即在形状推断之后执行。

---

## 依赖的外部函数

以下函数来自 `add_layer_norm_utils.h`：

1. **IsAdd2InputValid()** - 检查 Add2 节点的输入是否有效
2. **IsCast1HasControlEdge()** - 检查 Cast1 节点是否有控制边
3. **GetInputsInfo()** - 获取输入信息
4. **UpdateAddLayerNormFormat()** - 更新 AddLayerNorm 的格式信息
5. **InferShape()** - 推断形状

---

## 总结

`AddLayerNormFusionPass` 是一个性能优化 Pass，通过将 `Add -> Add -> Cast -> LayerNorm -> Cast` 的模式融合为单一的 `AddLayerNorm` 算子，减少了算子调用开销，提升了计算效率。

该 Pass 的关键特点：
1. 支持两种场景（有无额外输出）
2. 支持 LayerNorm 和 LayerNormV3 两种算子
3. 仅支持 Ascend910_93 和 Ascend950 平台
4. 对输入的 shape 和 dtype 有严格限制
5. 在形状推断阶段执行
