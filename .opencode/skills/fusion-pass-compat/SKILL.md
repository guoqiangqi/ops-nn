---
name: fusion-pass-compat
description: |-
  为 GE 自定义融合 pass 生成版本兼容处理代码。当开发者编写使用新版 API 的融合 pass 并需要兼容旧版 GE 运行时、处理 compiler 包与运行时版本不一致时触发。
  触发词：融合pass兼容、fusion pass compat、pass版本兼容、兼容旧版本、弱符号、lazy binding、
  GE_COMPILER_VERSION_NUM、aclsysGetVersionNum、整体静默、降级执行
---

# 融合 Pass 版本兼容处理

## 概述

算子包与 GE 包独立升级，兼容周期为一年。pass 使用了 X 版本新增的接口时，需处理编译时兼容（头文件版本）和运行时兼容（动态库版本）两个维度。

## 版本映射

| 版本 | GE_COMPILER_VERSION_NUM | 发布时间 |
|------|------------------------|----------|
| 8.5.0 | 80500000 | 2025-12 |
| 9.0.0 | 90000000 | 2026-02 |
| 9.1.0 | 90100000 | 2026-05/06 |

**编译宏头文件**：`#include "version/ge-compiler_version.h"`

**运行时版本查询**：
```cpp
#include "acl/acl_rt.h"
int32_t version = 0;
aclsysGetVersionNum("ge_compiler", &version);
```

## 决策流程

```dot
digraph compat_decision {
  rankdir=TB;
  node [shape=diamond];
  
  start [label="pass 使用了什么类型的新接口？"];
  
  node [shape=box];
  d1 [label="D1: 新 Stage 枚举值\n(kAfterOriginGraphOptimize 9.0.0)\n(kCompatibleInherited 9.0.0)\n→ 整体静默"];
  d2 [label="D2: 新静态方法类\n(InferShapeUtil 9.1.0)\n(GraphFuseInspectorUtils 9.1.0)\n(SubgraphRewriter 新重载 9.1.0)\n→ 弱符号 + 整体静默/降级"];
  d3 [label="D3: V2 基类继承\n(DecomposePassV2 9.1.0)\n(PatternFusionPassV2 9.1.0)\n→ 编译宏 + lazy binding + 整体静默\n（不适用降级执行）"];
  d4 [label="D4: 已有类新增方法\n(GetOptionValue 9.0.0)\n(SetPassName/GetPassName 9.0.0)\n→ lazy binding + 整体静默/降级"];
  
  start -> d1;
  start -> d2;
  start -> d3;
  start -> d4;
}
```

## 工作流程

1. **分析 pass 代码**：识别 pass 使用的新接口，确定兼容场景（D1-D4）
2. **确定策略**：
   - D1/D3：仅适用整体静默，直接执行
   - **D2/D4**：整体静默和降级执行均可，**必须向用户展示两种策略的适用场景说明（见"策略选择指南"），询问用户选择后再执行**
3. **实施兼容处理**：根据用户选择的策略生成代码

## 策略选择指南

D2/D4 场景下，需向用户说明以下两种策略的适用场景，并使用 question 工具询问用户选择：

| 策略 | 适用场景 | 优点 | 缺点 |
|------|---------|------|------|
| **整体静默** | pass 有 legacy 版本兜底；新接口带来的增强非核心功能 | 实现简单，风险低 | 旧运行时无法享受新 pass 的融合优化 |
| **降级执行** | 无 legacy 版本；新旧接口功能差异可控（如 InferShape 有新旧两种实现） | 旧运行时也能执行融合 | 实现稍复杂，需维护两套逻辑分支 |

## 编译时兼容

pass 源代码使用了新接口，但用旧版 compiler 包编译时，会出现编译错误（符号未定义）。

**解决方式**：使用编译宏 `GE_COMPILER_VERSION_NUM` 保护使用新接口的代码。

```cpp
#include "version/ge-compiler_version.h"

// 使用新增 Stage 枚举值
#if GE_COMPILER_VERSION_NUM >= 90000000
REG_FUSION_PASS(MyPass).Stage(CustomPassStage::kAfterOriginGraphOptimize);
#else
REG_FUSION_PASS(MyPass).Stage(CustomPassStage::kAfterInferShape);
#endif

// 使用新增 Pass 基类
#if GE_COMPILER_VERSION_NUM >= 90100000
class MyPass : public DecomposePassV2 { ... };
#else
class MyPass : public DecomposePass { ... };
#endif

// 使用新增静态方法类
#if GE_COMPILER_VERSION_NUM >= 90100000
InferShapeUtil::InferShape(*graph, *match_result);
#endif
```

## 运行时兼容

### D1：仅使用新增 Stage 枚举值

pass 引用了 `kAfterOriginGraphOptimize`(9.0.0) 或 `kCompatibleInherited`(9.0.0)，但 pass 内部仅使用 8.5.0 已有 API。

此场景**仅适用整体静默策略**（stage 是 pass 的调度入口，无法降级到其他 stage 执行）。

**处理方式：编译宏保护枚举值 + 运行时判断注册到老 stage 并空跑**

```cpp
#include "version/ge-compiler_version.h"
#include "acl/acl_rt.h"

#if GE_COMPILER_VERSION_NUM >= 90000000
namespace {
CustomPassStage GetMyPassStage() {
  int32_t version = 0;
  aclsysGetVersionNum("ge_compiler", &version);
  if (version >= 90000000) {
    return CustomPassStage::kAfterOriginGraphOptimize;
  }
  return CustomPassStage::kBeforeInferShape;  // 降级到老 stage，空跑用
}
}

class MyPass : public PatternFusionPass {
  bool MeetRequirements(const std::unique_ptr<MatchResult> &match_result) override {
    int32_t version = 0;
    aclsysGetVersionNum("ge_compiler", &version);
    if (version < 90000000) {
      return false;  // 8.5.0 运行时：空跑
    }
    return CheckMatch(match_result);
  }
  // ...
};
REG_FUSION_PASS(MyPass).Stage(GetMyPassStage());
#endif
```

**运行时行为**：
- 8.5.0 编译：`#if` 不满足，pass 不注册、不生效
- 9.x 编译 + 9.x 运行时：注册到 `kAfterOriginGraphOptimize`，正常执行
- 9.x 编译 + 8.5.0 运行时：注册到 `kBeforeInferShape`（老 stage），`MeetRequirements` 返回 false，空跑

若开发者同时维护了 legacy pass（注册在旧 stage），legacy pass 不受影响，继续正常工作。

### D2：使用新增静态方法类

pass 调用了 `InferShapeUtil`、`GraphFuseInspectorUtils` 或 `SubgraphRewriter` 带 `CustomPassContext` 参数的新重载。

**问题**：这些符号在 8.5.0 GE 库中不存在，`dlopen(RTLD_NOW)` 立即解析所有符号时会失败，导致**整个 .so 加载失败**。

**处理方式：弱符号声明 + 运行时版本判断**（弱符号声明见附录）

> **交互要求**：此场景整体静默和降级执行均可。必须先向用户说明两种策略的适用场景（见"策略选择指南"），询问用户选择后再实施。

**策略一：整体静默**

新 pass 在旧运行时上空跑，开发者同时维护 legacy pass。

```cpp
#include "version/ge-compiler_version.h"
#include "acl/acl_rt.h"
#include "fusion_pass_compat_weak_symbols.h"  // 弱符号声明头文件（见附录）
// 不要 include infer_shape_util.h / graph_fuse_inspector_utils.h

class MyPassV2 : public PatternFusionPass {
  bool MeetRequirements(const std::unique_ptr<MatchResult> &match_result) override {
    int32_t version = 0;
    aclsysGetVersionNum("ge_compiler", &version);
    if (version < 90100000) {
      return false;  // 8.5.0 运行时：空跑，新符号不会被调用
    }
    return true;
  }
  GraphUniqPtr Replacement(const std::unique_ptr<MatchResult> &match_result) override {
    auto graph = BuildReplacement();
    InferShapeUtil::InferShape(*graph, *match_result);
    return graph;
  }
};
REG_FUSION_PASS(MyPassV2).Stage(CustomPassStage::kAfterInferShape);

// legacy pass：仅使用 8.5.0 接口，所有运行时均可正常工作
class MyPassLegacy : public PatternFusionPass {
  GraphUniqPtr Replacement(const std::unique_ptr<MatchResult> &match_result) override {
    return BuildReplacementBasic();  // 不依赖 InferShapeUtil
  }
};
REG_FUSION_PASS(MyPassLegacy).Stage(CustomPassStage::kAfterInferShape);
```

**策略二：降级执行**

单个 pass 内部根据运行时版本走不同分支。

```cpp
#include "version/ge-compiler_version.h"
#include "acl/acl_rt.h"
#include "fusion_pass_compat_weak_symbols.h"

class MyPass : public PatternFusionPass {
  GraphUniqPtr Replacement(const std::unique_ptr<MatchResult> &match_result) override {
    auto graph = BuildReplacement();
    int32_t version = 0;
    aclsysGetVersionNum("ge_compiler", &version);
    if (version >= 90100000) {
      InferShapeUtil::InferShape(*graph, *match_result);  // 9.1.0 增强推导
    }
    // 版本不足时使用 GeUtils::InferShape 等 8.5.0 接口做基础推导
    return graph;
  }
};
REG_FUSION_PASS(MyPass).Stage(CustomPassStage::kAfterInferShape);
```

**运行时行为**：
- 8.5.0 运行时：弱符号解析为 null，dlopen 成功 → 整体静默时 MeetRequirements 返回 false；降级执行时走旧接口分支
- 9.1.0 运行时：弱符号正常解析 → pass 正常执行

### D3：继承新增 V2 基类

pass 继承了 `DecomposePassV2`(9.1.0) 或 `PatternFusionPassV2`(9.1.0)。

**问题**：继承需要完整类定义（生成 vtable），无法前向声明，弱符号方案不适用。

**处理方式：编译宏 + lazy binding + 运行时版本判断**

**编译选项**：pass .so 需添加 lazy binding，使符号延迟到首次调用时才解析：

```cmake
target_link_options(my_pass PRIVATE "-Wl,-z,lazy")
```

**整体静默**

V2 基类的核心价值是为 `MeetRequirements`/`Replacement` 回调传入 `CustomPassContext` 参数。若继承 V1 基类做降级，GE 框架通过 vtable 分发到 V1 的 `Run()`，V1 的 lambda 不捕获 `pass_context`，导致即使在 9.1.0 运行时上也无法获取 context。因此 V2 基类场景**仅适用整体静默策略**，需同时维护 V1 legacy pass。

V2 pass 需注册到 GE 8.5.0 不执行的 stage（如 `kCompatibleInherited`），确保 `Run()` 完全不被调用，避免 V2 的 `Run()` 内部调用 8.5.0 GE 库函数时产生未知行为。

```cpp
#include "version/ge-compiler_version.h"
#include "acl/acl_rt.h"

#if GE_COMPILER_VERSION_NUM >= 90100000
namespace {
CustomPassStage GetMyPassV2Stage() {
  int32_t version = 0;
  aclsysGetVersionNum("ge_compiler", &version);
  if (version >= 90100000) {
    return CustomPassStage::kAfterInferShape;  // 实际期望的 stage
  }
  return CustomPassStage::kCompatibleInherited;  // 8.5.0 不执行此 stage，V2 Run() 不会被调用
}
}

class MyPassV2 : public DecomposePassV2 {
  bool MeetRequirements(const GNode &matched_node, CustomPassContext &pass_context) override {
    int32_t version = 0;
    aclsysGetVersionNum("ge_compiler", &version);
    if (version < 90100000) {
      return false;  // 安全兜底
    }
    return CheckNode(matched_node);
  }
  GraphUniqPtr Replacement(const GNode &matched_node, CustomPassContext &pass_context) override {
    return BuildReplacement(matched_node);
  }
};
REG_DECOMPOSE_PASS(MyPassV2, {"SomeOp"}).Stage(GetMyPassV2Stage());
#endif

// legacy pass：使用 V1 基类，注册到正常 stage，所有运行时均可正常工作
class MyPassLegacy : public DecomposePass {
  bool MeetRequirements(const GNode &matched_node) override {
    return CheckNode(matched_node);
  }
  GraphUniqPtr Replacement(const GNode &matched_node) override {
    return BuildReplacementBasic(matched_node);
  }
};
REG_DECOMPOSE_PASS(MyPassLegacy, {"SomeOp"}).Stage(CustomPassStage::kAfterInferShape);
```

**运行时行为**：
- 8.5.0 编译：`#if` 不满足，V2 pass 不注册；legacy pass 注册到 `kAfterInferShape` 并正常工作
- 9.1.0 编译 + 9.1.0 运行时：V2 pass 注册到 `kAfterInferShape`，正常执行；legacy pass 也注册但 V2 先匹配到节点后 legacy 无匹配
- 9.1.0 编译 + 8.5.0 运行时：V2 pass 注册到 `kCompatibleInherited`，GE 8.5.0 不执行此 stage → `Run()` 不会被调用；legacy pass 注册到 `kAfterInferShape`，正常工作

### D4：使用已有类的新增成员方法

pass 调用了 `CustomPassContext::GetOptionValue`(9.0.0)、`SetPassName`/`GetPassName`(9.0.0) 等已有类的新增方法。

**问题**：include 原头文件后产生强引用，无法声明弱符号。

**处理方式：同 D3，使用 lazy binding + 运行时版本判断**

**编译选项**：

```cmake
target_link_options(my_pass PRIVATE "-Wl,-z,lazy")
```

> **交互要求**：此场景整体静默和降级执行均可。必须先向用户说明两种策略的适用场景（见"策略选择指南"），询问用户选择后再实施。

**策略一：整体静默**

```cpp
#include "version/ge-compiler_version.h"
#include "acl/acl_rt.h"

bool MeetRequirements(const std::unique_ptr<MatchResult> &match_result) override {
  int32_t version = 0;
  aclsysGetVersionNum("ge_compiler", &version);
  if (version < 90000000) {
    return false;  // 8.5.0 运行时：空跑，新方法符号不会被调用
  }
  return true;
}

GraphUniqPtr Replacement(const std::unique_ptr<MatchResult> &match_result) override {
  AscendString value;
  pass_context.GetOptionValue("key", value);  // 9.0.0 新增方法
  return BuildReplacement(value);
}
```

**策略二：降级执行**

```cpp
#include "version/ge-compiler_version.h"
#include "acl/acl_rt.h"

GraphUniqPtr Replacement(const std::unique_ptr<MatchResult> &match_result) override {
  int32_t version = 0;
  aclsysGetVersionNum("ge_compiler", &version);
  if (version >= 90000000) {
    AscendString value;
    pass_context.GetOptionValue("key", value);
    return BuildReplacementEnhanced(value);
  }
  return BuildReplacementBasic();  // 降级：不依赖 GetOptionValue
}
```

## 完成后输出要求

完成兼容处理后，**必须**输出以下结构化总结：

```markdown
## 兼容处理总结

### Pass 信息
- **Pass 名称**：[pass 类名]
- **基类**：[PatternFusionPass / DecomposePass / PatternFusionPassV2 / DecomposePassV2]
- **注册 Stage**：[stage 名称]

### 识别到的新接口

| 接口 | 出生版本 | 兼容场景 |
|------|---------|---------|
| [接口名] | [9.0.0 / 9.1.0] | [D1 / D2 / D3 / D4] |

### 采用的策略

- **整体静默** / **降级执行**：[选择及原因]
- **Legacy Pass**：[是否维护，名称]

### 修改摘要

1. **编译时兼容**：[编译宏保护内容]
2. **运行时兼容**：[弱符号声明 / lazy binding / 运行时版本判断]
3. **Stage 调整**：[是否调整 stage，目标 stage]
4. **CMake 配置**：[是否需要添加 lazy binding]

### 运行时行为

| 编译版本 | 运行时版本 | 行为 |
|---------|-----------|------|
| 8.5.0 | 8.5.0 | [行为描述] |
| 9.x | 9.x | [行为描述] |
| 9.x | 8.5.0 | [行为描述] |
```

## 常见错误

### 1. 编译宏名称错误

**错误**：`COMPILER_VERSION_NUM >= 9010000`

**正确**：`GE_COMPILER_VERSION_NUM >= 90100000`

宏定义在 `version/ge-compiler_version.h`，名称带 `GE_` 前缀，值为 8 位数。

### 2. aclsysGetVersionNum 签名错误

**错误**：
```cpp
uint32_t version = 0;
aclsysGetVersionNum(&version);
```

**正确**：
```cpp
int32_t version = 0;
aclsysGetVersionNum("ge_compiler", &version);
```

需要传入包名 `"ge_compiler"`，返回值为 `int32_t`。

### 3. D3 场景尝试降级执行

**错误**：继承 V1 基类，在 `Replacement` 里根据版本走不同分支。

**问题**：V1 的 `Run()` lambda 不捕获 `pass_context`，即使在 9.1.0 运行时上也无法获取 context，V2 的核心价值无法实现。

**正确**：D3 仅适用整体静默 + legacy pass 策略。

### 4. 弱符号与原始头文件同时 include

**错误**：
```cpp
#include "fusion_pass_compat_weak_symbols.h"
#include "ge/fusion/infer_shape_util.h"  // 强定义覆盖弱声明
```

**正确**：使用弱符号头文件时，**不要** include 对应的原始头文件。

### 5. 忘记添加 lazy binding

D3、D4 场景需要添加 `-Wl,-z,lazy`，否则 `dlopen(RTLD_NOW)` 会立即解析符号失败。

## 详细参考

完整接口清单和兼容性策略说明见：`docs/fusion_pass_api_reference.md`

---

## 附录：弱符号声明参考

### 原理

`__attribute__((weak))` 告诉链接器：该符号引用是弱引用。`dlopen(RTLD_NOW)` 解析符号时，若弱引用符号在运行时 GE 库中不存在，不会报错，而是解析为 null。pass 侧通过运行时版本判断确保只在版本满足时调用，避免空指针访问。

### 适用范围

弱符号仅适用于**新增的静态方法类**（整个类在 8.5.0 之后新增，且方法均为 static）。

**可使用弱符号的接口**：

| 类 | 接口 | 出生版本 |
|---|---|---|
| InferShapeUtil | InferShape(const Graph &, const SubgraphBoundary &) | 9.1.0(2026-06) |
| | InferShape(const Graph &, const MatchResult &) | 9.1.0(2026-06) |
| | InferShape(const Graph &, const GNode &) | 9.1.0(2026-06) |
| GraphFuseInspectorUtils | CanFuse(const std::vector\<GNode\> &, AscendString &) | 9.1.0(2026-06) |
| | ReportFuse(const std::vector\<GNode\> &, const std::vector\<GNode\> &, CustomPassContext &) | 9.1.0(2026-06) |
| SubgraphRewriter | Replace(const SubgraphBoundary &, Graph &&, CustomPassContext &) | 9.1.0(2026-06) |
| | Replace(const SubgraphBoundary &, const Graph &, CustomPassContext &) | 9.1.0(2026-06) |

**不可使用弱符号的接口**：

| 类 | 接口 | 出生版本 | 原因 |
|---|---|---|---|
| DecomposePassV2 | 整个类 | 9.1.0(2026-05) | V2 基类继承，编译器需要完整类定义生成 vtable，无法前向声明 |
| PatternFusionPassV2 | 整个类 | 9.1.0(2026-05) | 同上 |
| CustomPassContext | SetPassName / GetPassName | 9.0.0(2026-02) | 已有类的新增成员函数，include 原头文件后产生强引用，无法覆盖为弱符号 |
| CustomPassContext | GetOptionValue | 9.0.0(2026-01) | 同上 |

### 弱符号声明代码

以下头文件提供 8.5.0 之后新增静态方法的弱符号声明。**注意：使用此头文件时，不要同时 include 对应的原始头文件**（如 `infer_shape_util.h`），否则强定义会覆盖弱声明。

```cpp
#ifndef FUSION_PASS_COMPAT_WEAK_SYMBOLS_H_
#define FUSION_PASS_COMPAT_WEAK_SYMBOLS_H_

#include "graph/graph.h"
#include "ge/fusion/subgraph_boundary.h"
#include "ge/fusion/match_result.h"
#include "ge_common/ge_api_types.h"
#include "register/register_custom_pass.h"

namespace ge {
namespace fusion {

// InferShapeUtil (9.1.0) - 用于 Replacement 阶段对 replacement graph 做 shape/dtype 推导
class InferShapeUtil {
 public:
  __attribute__((weak))
  static Status InferShape(const Graph &replacement_graph, const SubgraphBoundary &subgraph_boundary);
  __attribute__((weak))
  static Status InferShape(const Graph &replacement_graph, const MatchResult &match_result);
  __attribute__((weak))
  static Status InferShape(const Graph &replacement_graph, const GNode &matched_node);
};

// GraphFuseInspectorUtils (9.1.0) - 用于判断节点集合是否可融合及上报融合结果
class GraphFuseInspectorUtils {
 public:
  __attribute__((weak))
  static bool CanFuse(const std::vector<GNode> &nodes_before_fuse, AscendString &failed_reason);
  __attribute__((weak))
  static Status ReportFuse(const std::vector<GNode> &nodes_before_fuse,
                           const std::vector<GNode> &nodes_after_fuse,
                           CustomPassContext &ctx);
};

// SubgraphRewriter 新增重载 (9.1.0) - 带 CustomPassContext 的 Replace，自动执行融合检查与上报
// 注意：SubgraphRewriter 的 8.5.0 原始方法（不带 ctx 参数）不在此声明，请正常 include graph_rewriter.h
class SubgraphRewriter {
 public:
  __attribute__((weak))
  static Status Replace(const SubgraphBoundary &subgraph, Graph &&replacement, CustomPassContext &ctx);
  __attribute__((weak))
  static Status Replace(const SubgraphBoundary &subgraph, const Graph &replacement, CustomPassContext &ctx);
};

}  // namespace fusion
}  // namespace ge

#endif  // FUSION_PASS_COMPAT_WEAK_SYMBOLS_H_
```
