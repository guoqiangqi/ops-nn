# AddLayerNorm Fusion Pass API Conversion Guide

## Overview

This document details the conversion from CANN built-in fusion pass (`add_layer_norm_fusion_pass.cc`) to custom operator fusion pass (`add_layer_norm_fusion_pass.cpp`), highlighting API mappings and implementation approaches.

---

## 1. Architecture Overview

### Old Implementation (CANN Built-in)
- **Location**: `canndev/ops/built-in/fusion_pass/graph_fusion/ai_core/add_layer_norm_fusion_pass.cc`
- **Framework**: CANN Graph Engine (GE) Fusion Pattern Framework
- **Paradigm**: Manual graph manipulation with FusionPattern and FusionTurbo
- **Registration**: `REG_PASS("AddLayerNormFusionPass", BUILT_IN_GRAPH_PASS, ...)`

### New Implementation (Custom Operator)
- **Location**: `ops-nn/norm/add_layer_norm/op_graph/fusion_pass/add_layer_norm_fusion_pass.cpp`
- **Framework**: ES (EasyScript) Graph Builder + Pattern Matching
- **Paradigm**: Declarative pattern building with EsGraphBuilder
- **Registration**: `REG_FUSION_PASS(AddLayerNormFusionPass).Stage(CustomPassStage::kAfterInferShape)`

---

## 2. API Conversion Mapping

### 2.1 Pattern Definition

| Old API | New API | Description |
|---------|---------|-------------|
| `FusionPattern* pattern = new FusionPattern("name")` | `auto graph_builder = es::EsGraphBuilder("name")` | Create pattern builder |
| `pattern->AddOpDesc(PATTERN_NAME, {OP_TYPES})` | `auto tensor = es::OpType(inputs...)` | Define operation in pattern |
| `pattern->SetInputs(PATTERN_NAME, {INPUT_PATTERNS})` | `auto result = input1 + input2` | Define connections via operator overloads |
| `pattern->SetOutput(PATTERN_NAME)` | `graph_builder.BuildAndReset({outputs})` | Set pattern outputs |
| `patterns.push_back(pattern)` | `pattern_graphs.emplace_back(pattern)` | Add pattern to list |

**Example Conversion**:

```cpp
// Old Pattern Definition
FusionPattern* pattern = new FusionPattern("AddLayerNormFusionPass");
pattern->AddOpDesc(PATTERN_ADD, {ADD})
    .AddOpDesc(PATTERN_LAYERNORM, {LAYERNORM, LAYERNORMV3, LAYERNORMV4})
    .SetInputs(PATTERN_LAYERNORM, {PATTERN_ADD})
    .SetOutput(PATTERN_LAYERNORM);
patterns.push_back(pattern);

// New Pattern Definition
auto graph_builder = es::EsGraphBuilder("PatternForLayernorm");
auto [x1, x2, gamma, beta, bias] = graph_builder.CreateInputs<5>();
auto add1 = x2 + bias;
auto add2 = x1 + add1;
auto cast1 = es::Cast(add2, DT_FLOAT);
auto [y, mean, variance] = es::LayerNorm(cast1, gamma, beta);
y = es::Cast(y, DT_FLOAT16);
);
auto pattern = std::make_unique<Pattern>(std::move(*graph));
```

### 2.2 Pattern Capture

| Old API | New API | Description |
|---------|---------|-------------|
| `GetNodeFromMapping(PATTERN_NAME, mapping)` | `match_result->GetCapturedTensor(capture_idx, node_io)` | Get captured node from match |
| `mapping` (Mapping object) | `match_result` (MatchResult object) | Match result container |

**Example Conversion**:

```cpp
// Old
ge::NodePtr layer_norm_node = GetNodeFromMapping(PATTERN_LAYERNORM, mapping);

// New
NodeIo layer_norm_node;
match_result->GetCapturedTensor(kLayerNormCaptureIdx, layer_norm_node);
```

### 2.3 Node and Tensor Descriptor Access

| Old API | New API | Description |
|---------|---------|-------------|
| `node->GetOpDesc()->GetInputDesc(idx)` | `node.GetInputDesc(idx, desc)` | Get input tensor descriptor |
| `node->GetOpDesc()->GetOutputDesc(idx)` | `node.GetOutputDesc(idx, desc)` | Get output tensor descriptor |
| `desc.GetShape()` | `desc.GetShape()` | Get shape (same) |
| `desc.GetDataType()` | `desc.GetDataType()` | Get data type (same) |
| `desc.SetDataType(dtype)` | `desc.SetDataType(dtype)` | Set data type (same) |
| `desc.Clone()` | `desc.Clone()` | Clone descriptor (same) |

### 2.4 Attribute Access

| Old API | New API | Description |
|---------|---------|-------------|
| `Operator op = ge::OpDescUtils::CreateOperatorFromNode(node)` | (Not needed) | Create operator wrapper |
| `op.GetAttr("attr_name", value)` | `node.GetAttr("attr_name", value)` | Get attribute value |
| `ge::AttrUtils::SetFloat(node->GetOpDesc(), "attr", value)` | `node.SetAttr("attr", value)` | Set attribute value |
| `ge::AttrUtils::SetBool(node->GetOpDesc(), "attr", value)` | `node.SetAttr("attr", value)` | Set boolean attribute |

**Example Conversion**:

```cpp
// Old
Operator op_layer_norm = ge::OpDescUtils::CreateOperatorFromNode(layer_norm_node);
float epsilon;
op_layer_norm.GetAttr("epsilon", epsilon);
ge::AttrUtils::SetFloat(add_layer_norm_node->GetOpDesc(), "epsilon", epsilon);

// New
float32_t attr_epsilon;
layer_norm_node.node.GetAttr("epsilon", attr_epsilon);
addlayernorm_node.SetAttr("epsilon", attr_epsilon);
```

### 2.5 Graph Manipulation

| Old API | New API | Description |
|---------|---------|-------------|
| `FusionTurbo turbo_instance(graph)` | (Implicit in replacement graph) | Create graph manipulation helper |
| `turbo_instance.AddNodeOnly(name, type)` | `es::OpType(inputs...)` | Create new node |
| `ge::GraphUtils::AddEdge(src_anchor, dst_anchor)` | (Automatic in EsGraphBuilder) | Add edge between nodes |
| `ge::GraphUtils::RemoveEdge(src_anchor, dst_anchor)` | (Automatic in replacement) | Remove edge between nodes |
| `graph.RemoveNode(node)` | (Automatic in replacement) | Remove node from graph |
| `turbo_instance.MultiInOne(new_node, inRelas, outRelas, old_nodes, true)` | (Automatic in replacement) | Fuse multiple nodes into one |

### 2.6 Shape and Type Utilities

| Old API | New API | Description |
|---------|---------|-------------|
| `FusionTurbo::GetPeerOutNode(node, idx)` | (Get via input anchors) | Get output peer node |
| `FusionTurbo::GetPeerInNodes(node, idx)` | (Get via output anchors) | Get input peer nodes |
| `shape.GetDimNum()` | `shape.GetDimNum()` | Get dimension count |
| `shape.GetDim(idx)` | `shape.GetDim(idx)` | Get dimension value |
| `shape.GetDims()` | `shape.GetDims()` | Get all dimensions |
| `shape.IsUnknownShape()` | `IsDynamicShape(shape)` | Check if shape is dynamic |
| `shape.GetShapeSize()` | (Calculate manually) | Get total shape size |

### 2.7 Platform and Environment

| Old API | New API | Description |
|---------|---------|-------------|
| `PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion()` | Same | Get platform information |
| `platform_info.str_info.short_soc_version` | Same | Get short SOC version |
| `IsRegBase()` | Same | Check if RegBase architecture |
| `IsSupportBf16()` | Same | Check BF16 support |
| `ge::GetContext().GetOption("key", value)` | Same | Get context option |

### 2.8 Logging and Error Handling

| Old API | New API | Description |
|---------|---------|-------------|
| `OP_LOGI(op_type, "format", args...)` | `OPS_LOG_D(pass_name, "format", args...)` | Info log |
| `OP_LOGW(op_type, "format", args...)` | `OPS_LOG_D(pass_name, "format", args...)` | Warning log |
| `OP_LOGE(op_type, "format", args...)` | `OPS_LOG_E(pass_name, "format", args...)` | Error log |
| `FUSION_PASS_CHECK(condition, log_action, return_value)` | `OP_LOGE_IF(condition, return_value, pass_name, "msg")` | Conditional check with log |
| `VECTOR_FUSION_INNER_ERR_REPORT(op_type, "msg")` | (Inline in OP_LOGE_IF) | Report inner error |

### 2.9 Data Type Constants

| Old API | New API | Description |
|---------|---------|-------------|
| `DT_FLOAT` | `DT_FLOAT` | Float32 type |
| `DT_FLOAT16` | `DT_FLOAT16` | Float16 type |
| `DT_BF16` | `DT_BF16` | BFloat16 type |
| `ge::FORMAT_ND` | `FORMAT_ND` | ND format |

---

## 3. Key Implementation Differences

### 3.1 Pattern Registration

**Old Approach**:
- Manual pattern definition using `FusionPattern` class
- Chain method calls to build pattern
- Return `vector<FusionPattern*>` from `DefinePatterns()`

**New Approach**:
- Declarative pattern building using `EsGraphBuilder`
- Use operator overloads for natural expression
- Capture nodes with `CaptureTensor()` for later access
- Return `vector<PatternUniqPtr>` from `Patterns()`

### 3.2 Match Processing

**Old Approach**:
- Manual node extraction from `Mapping` object
- Manual edge manipulation (AddEdge/RemoveEdge)
- Manual descriptor updates
- Complex control flow for different scenarios

**New Approach**:
- Structured match result with `MatchResult`
- Declarative replacement graph building
- Automatic edge handling in `Replacement()`
- Cleaner separation of concerns

### 3.3 Validation Logic

**Old Approach**:
- Validation scattered throughout `FusionInner()`
- Multiple check functions returning bool
- Early returns with error codes

**New Approach**:
- Centralized validation in `MeetRequirements()`
- Helper functions for specific checks
- Return bool for pass/fail

### 3.4 Graph Replacement

**Old Approach**:
- Manual node creation and connection
- Manual edge re-routing
- Manual node deletion
- Complex `Relations` mapping

**New Approach**:
- Build replacement subgraph with `EsGraphBuilder`
- Automatic input/output boundary handling
- Automatic shape inference with `InferShape()`
- Return `GraphUniqPtr` from `Replacement()`

---

## 4. Conversion Steps

### Step 1: Pattern Definition Conversion

1. Identify pattern structure in old code
2. Create `EsGraphBuilder` with pattern name
3. Define inputs using `CreateInputs<N>()`
4. Build pattern using ES operators (`+`, `es::Cast`, `es::LayerNorm`, etc.)
5. Set outputs using `BuildAndReset()`
6. Capture nodes using `CaptureTensor()`

### Step 2: Validation Logic Conversion

1. Extract validation conditions from old `FusionInner()`
2. Create helper functions for specific validations
3. Implement `MeetRequirements()` method
4. Use new APIs for node/shape/type checking

### Step 3: Replacement Logic Conversion

1. Identify replacement graph structure
2. Create replacement `EsGraphBuilder`
3. Build replacement subgraph
4. Copy attributes from original nodes
5. Call `InferShape()` on replacement graph
6. Return replacement graph

### Step 4: Registration Update

1. Change from `REG_PASS` to `REG_FUSION_PASS`
2. Set appropriate stage (e.g., `kAfterInferShape`)
3. Update namespace if needed

---

## 5. Common Patterns

### 5.1 Accessing Captured Nodes

```cpp
// Old
ge::NodePtr add_node = GetNodeFromMapping(PATTERN_ADD, mapping);
auto& input_desc = add_node->GetOpDesc()->GetInputDesc(0);

// New
NodeIo add_node;
match_result->GetCapturedTensor(kAddCaptureIdx, add_node);
TensorDesc input_desc;
add_node.node.GetInputDesc(0, input_desc);
```

### 5.2 Checking Data Types

```cpp
// Old
auto dtype = node->GetOpDesc()->GetInputDesc(0).GetDataType();
if (dtype == DT_FLOAT16) { ... }

// New
TensorDesc desc;
node.GetInputDesc(0, desc);
if (desc.GetDataType() == DT_FLOAT16) { ... }
```

### 5.3 Checking Shapes

```cpp
// Old
auto shape = node->GetOpDesc()->GetInputDesc(0).GetShape();
if (shape.GetDimNum() != 1) { ... }
if (shape.GetDim(0) != expected) { ... }

// New
TensorDesc desc;
node.GetInputDesc(0, desc);
Shape shape = desc.GetShape();
if (shape.GetDimNum() != 1) { ... }
if (shape.GetDim(0) != expected) { ... }
```

### 5.4 Getting Attributes

```cpp
// Old
Operator op = ge::OpDescUtils::CreateOperatorFromNode(node);
float epsilon;
op.GetAttr("epsilon", epsilon);

// New
float32_t epsilon;
node.GetAttr("epsilon", epsilon);
```

### 5.5 Building Replacement Graph

```cpp
// Old
FusionTurbo turbo_instance(graph);
auto new_node = turbo_instance.AddNodeOnly(name, type);
// Manual edge connections...

// New
auto replace_builder = es::EsGraphBuilder("replacement");
auto input = replace_builder.CreateInput(0, "name", dtype, format, dims);
auto output = es::OpType(input, ...);
GraphUniqPtr graph = replace_builder.BuildAndReset({output});
```

---

## 6. Important Notes

### 6.1 Platform Support
- Old: Supports Ascend910_93 and RegBase
- New: Supports Ascend910_93, Ascend950, and RegBase

### 6.2 Pattern Variants
- Old: Multiple patterns defined in `DefinePatterns()`
- New: Separate pattern functions for each variant (LayerNorm, LayerNormV3, with/without cast output)

### 6.3 Error Handling
- Old: Uses `FUSION_PASS_CHECK` macro with complex error reporting
- New: Uses `OP_LOGE_IF` for simpler conditional error logging

### 6.4 Memory Management
- Old: Manual `new`/`delete` with `FUSION_PASS_MAKE_SHARED`
- New: Smart pointers (`std::unique_ptr`, `std::shared_ptr`) with RAII

### 6.5 Control Flow
- Old: Complex nested conditions in `FusionInner()`
- New: Separated into `MeetRequirements()` and `Replacement()` for clarity

---

## 7. Summary

The conversion from CANN built-in fusion pass to custom operator fusion pass involves:

1. **Paradigm Shift**: From manual graph manipulation to declarative pattern building
2. **API Simplification**: New ES APIs provide more intuitive syntax
3. **Better Separation**: Validation and replacement logic are clearly separated
4. **Automatic Handling**: Edge management and shape inference are largely automatic
5. **Modern C++**: Use of smart pointers and RAII for safer memory management

The new implementation is more maintainable, easier to understand, and follows modern C++ best practices while providing equivalent functionality.
