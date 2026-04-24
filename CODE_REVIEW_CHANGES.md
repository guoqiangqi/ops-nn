# 代码检视修改记录

## 检视信息
- **检视日期**: 2026-04-24
- **检视分支**: qbmmv4_opgraph_base
- **检视方法**: 假设检验驱动
- **检视规范**: C++安全编码规范 (cpp-secure.md)

## 检视文件清单
- `matmul/quant_batch_matmul_v4/op_graph/fusion_pass/quant_batch_matmul_v4_transpose_fusion_pass.cpp` (主文件)
- `matmul/quant_batch_matmul_v4/tests/ut/op_graph/test_quant_batch_matmul_v4_transpose_fusion_pass.cpp` (测试文件)
- `matmul/quant_batch_matmul_v4/op_graph/gather_proto.h` (proto定义)
- `matmul/quant_batch_matmul_v4/op_graph/reshape_proto.h` (proto定义)
- `common/stub/op_graph/math_proto_stub.cpp` (stub实现)

---

## 🔴 高风险问题修复 (已修复)

### 问题1: 指针未判空直接解引用

**违反规范**: 规范 3.5 - "指针操作,使用前必须要判空" `[适用: All]`

**文件**: `quant_batch_matmul_v4_transpose_fusion_pass.cpp`

**修复位置1**: ConstructQuantBmmv4Boundary函数 第255行
```cpp
// 修复前:
auto x2Pair = quantBmmv4Node.GetInDataNodesAndPortIndexs(kX2Index);
SubgraphInput input1;
input1.AddInput(NodeIo{*x2Pair.first, 0});  // ❌ 未判空

// 修复后:
auto x2Pair = quantBmmv4Node.GetInDataNodesAndPortIndexs(kX2Index);
if (x2Pair.first == nullptr) {
    return nullptr;
}
SubgraphInput input1;
input1.AddInput(NodeIo{*x2Pair.first, 0});
```

**修复位置2**: ConstructQuantBmmv4Boundary函数 第271行
```cpp
// 修复前:
auto x2ScalePair = quantBmmv4Node.GetInDataNodesAndPortIndexs(kX2ScaleIndex);
SubgraphInput input3;
input3.AddInput(NodeIo{*x2ScalePair.first, 0});  // ❌ 未判空

// 修复后:
auto x2ScalePair = quantBmmv4Node.GetInDataNodesAndPortIndexs(kX2ScaleIndex);
if (x2ScalePair.first == nullptr) {
    return nullptr;
}
SubgraphInput input3;
input3.AddInput(NodeIo{*x2ScalePair.first, 0});
```

---

### 问题2: 无符号整数回绕风险

**违反规范**: 规范 2.2 - "无符号整数运算不回绕" `[适用: All]`

**文件**: `quant_batch_matmul_v4_transpose_fusion_pass.cpp`

**修复位置**: BuildQuantBmmv4Replacement函数 第284行
```cpp
// 修复前:
static GraphUniqPtr BuildQuantBmmv4Replacement(...) {
    // Get input TensorDesc info
    std::vector<Shape> inputShapes;
    ...
    auto& x2Scale = inputTensors[inputs.size() - 1];  // ❌ 若inputs.size()==0,会回绕为SIZE_MAX
}

// 修复后:
static GraphUniqPtr BuildQuantBmmv4Replacement(...) {
    if (inputs.empty()) {
        return nullptr;
    }
    // Get input TensorDesc info
    std::vector<Shape> inputShapes;
    ...
}
```

---

### 问题3: vector访问未校验空

**违反规范**: 规范 3.3 - "数组索引校验" `[适用: All]`

**文件**: `quant_batch_matmul_v4_transpose_fusion_pass.cpp`

**修复位置**: BuildQuantBmmv4Replacement函数 第291行
```cpp
// 修复前:
for (const auto& subgraphInput : inputs) {
    auto nodeIo = subgraphInput.GetAllInputs().at(0);  // ❌ 若GetAllInputs()返回空vector,at(0)抛异常
    ...
}

// 修复后:
for (const auto& subgraphInput : inputs) {
    auto allInputs = subgraphInput.GetAllInputs();
    if (allInputs.empty()) {
        continue;
    }
    auto nodeIo = allInputs.at(0);
    ...
}
```

---

## 🟡 中风险问题修复 (已修复)

### 问题4: 智能指针判空缺失

**违反规范**: 规范 3.5 - "指针操作,使用前必须要判空" `[适用: All]`

**文件**: `test_quant_batch_matmul_v4_transpose_fusion_pass.cpp`

**修复位置**: 多个测试用例中的 graph 指针判空
```cpp
// 修复前:
std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset({quant_bmmv4});
graph->DumpToFile(...);  // ❌ graph未判空

// 修复后:
std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset({quant_bmmv4});
if (graph == nullptr) {
    FAIL() << "BuildAndReset returned nullptr";
    return;
}
graph->DumpToFile(...);
```

**修复位置清单**:
- 测试用例1: quant_batch_matmul_v4_transpose_fusion_pattern1_ok (第80行)
- 测试用例2: quant_bmm_v4_with_x2_transpose_inherited (第166行)
- 测试用例3: quant_bmm_v4_with_x2_transpose_scale_reshape (第238行)

---

## ✅ 通过检视的代码段

以下代码段经过假设检验验证,符合安全编码规范:

1. **GetUpstreamTensorDesc函数** (55-62行): 指针判空完整 ✅
2. **CheckNodeDtype函数** (65-98行): 指针操作有判空保护 ✅  
3. **CheckNodeShape函数** (101-124行): 数组访问有边界保护 ✅
4. **FindQuantBmmv4TargetNodes函数** (202-242行): 指针判空完整 ✅

---

## 修改统计

### quant_batch_matmul_v4_transpose_fusion_pass.cpp
- 新增判空检查: 3处
- 新增vector空检查: 1处
- 新增inputs空检查: 1处
- 总修改行数: 约15行

### test_quant_batch_matmul_v4_transpose_fusion_pass.cpp
- 新增智能指针判空检查: 3处
- 总修改行数: 约12行

---

## 检视总结

本次检视发现并修复了4类安全问题:
1. **指针判空缺失** (高风险): 在ConstructQuantBmmv4Boundary函数中,指针在获取后未判空就直接使用,违反规范3.5
2. **无符号整数回绕** (高风险): 在BuildQuantBmmv4Replacement函数中,`inputs.size() - 1`可能在inputs为空时回绕,违反规范2.2
3. **数组访问越界** (高风险): vector访问前未校验是否为空,违反规范3.3
4. **智能指针判空缺失** (中风险): 测试代码中graph指针未判空就直接使用

所有问题均已修复,修复后的代码符合C++安全编码规范要求。

---

## 附录: 规范条款引用

- **规范 2.2**: 确保无符号整数运算不回绕 `[适用: All]`
- **规范 3.3**: 外部数据作为数组索引时必须确保在数组大小范围内 `[适用: All]`
- **规范 3.5**: 指针操作,使用前必须要判空 `[适用: All]`

详见: `/home/developer/.opencode/skills/ascendc-code-review/references/cpp-secure.md`