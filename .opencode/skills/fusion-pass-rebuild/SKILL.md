---
name: fusion-pass-rebuild
description: 融合规则重构技能。基于新的pass框架与es接口对融合规则进行重构并迁移。
language: zh-CN
---
# Ascend C融合规则重构技能

**注意：当前用到的所有知识都存放在`.opencode/knowledge`下，请务必仔细阅读认真使用**

**注意：代码仓之间存在细微差异，公共知识存储在common中，优先使用自己代码仓的知识解决相关问题**

## 一、背景

### 1.1 为什么要重构？

旧版融合规则，存在以下问题：
- 接口老旧，维护成本高
- 缺乏统一的构图 API，代码风格不一致
- 新框架（Pass框架 + ES 接口）提供了更简洁的构图方式

### 1.2 重构目标

| 目标 | 说明 |
|------|------|
| 接口适配 | 手动节点管理 → ES接口 |
| 功能可用 | 融合规则逻辑不变，UT 全部通过 |
| 兼容性 | 芯片版本隔离保留（Ascend910、Ascend910_93、Ascend950等） |

### 1.3 核心映射关系

| 旧框架 | 新框架 |
|--------|--------|
| `REG_PASS` | `REG_FUSION_PASS` |
| `DefinePatterns()` | `Patterns()` |
| 手动节点管理 | ES Graph Builder |
| 手动边替换 | CompliantNodeBuilder（无 ES 接口 时） |
| `.cc` 文件后缀 | `.cpp` 文件后缀 |

---

## 二、目录结构

### 2.1 技能仓目录（输入侧）

将待重构的旧版代码按以下结构组织：

```
{op_name}/
├── new_version/                    # 重构后（技能自动生成）
│   ├── op_graph/
│   │   └── fusion_pass/
│   │       ├── {op_name}_fusion_pass.cpp
│   │       └── {op_name}_fusion_pass.h
│   └── tests/ut/op_graph/
│       ├── CMakeLists.txt
│       └── test_{op_name}_fusion_pass.cpp
└── old_version/                    # 原始代码（输入）
    ├── op_graph/fusion_pass/
    │   ├── {op_name}_fusion_pass.cc
    │   └── {op_name}_fusion_pass.h
    └── tests/ut/op_graph/
        └── {op_name}_fusion_pass_test.cpp
```

### 2.2 算子仓目录（输出侧）
参考：
重构完成的代码写入 对应代码仓库：

```
{代码仓}/{category}/{op_name}/
├── op_graph/
│   ├── CMakeLists.txt              # 必须包含 add_graph_plugin_sources()
│   └── fusion_pass/
│       ├── {op_name}_fusion_pass.h   # 必须加 __attribute__((visibility("default")))
│       └── {op_name}_fusion_pass.cpp
└── tests/ut/op_graph/
    ├── CMakeLists.txt
    └── test_{op_name}_fusion_pass.cpp
```

### 2.3 关键文件规则

| 文件 | 必须 | 注意事项 |
|------|------|----------|
| `tests/ut/op_graph/CMakeLists.txt` | 分仓 | ops-nn仓可直接复制，ops-math无需该文件 |
| `{op_name}_fusion_pass.h` | 是 | 类声明前加 `__attribute__((visibility("default")))` |
| `{op_name}_fusion_pass.cpp` | 是 | 后缀 `.cc` → `.cpp` |

## 三. 参考示例与工具手册

开发前请仔细阅读`knowledge/reference.md`来理解当前都有哪些相关知识，并且学习对应仓的相关参考，要注意不同仓之间存在差异，例如：ops-math仓当前log使用的是`log/log.h`中的接口，但是ops-nn仓使用的是`common/inc/error_util.h`中的接口，如果融合规则重构需要迁移到math仓，一定要注意其中的差异，不要完全参考ops-nn的example。

示例选择建议：
- 简单单算子替换：优先参考 `knowledge/example/ops-nn/where/`
- 复杂多节点拓扑融合：优先参考 `knowledge/example/ops-nn/add_layer_norm/`
- 可选输入、算子替换、输入重映射、attr 默认值转换：优先参考 `knowledge/example/ops-nn/quant_batch_matmul_v4_to_v3/`

## 四、重构工作流（6 步法）

```
Step 1: 阅读并理解旧代码
    ├── 分析 DefinePatterns()、Fusion() 逻辑
    ├── 识别源算子 → 目标算子映射（如 MaxPool → MaxPoolV3）
    ├── 记录版本差异（V0/V1/V2 的属性差异）
    └── 注意平台隔离逻辑

 Step 2: 检查 ES API 可用性
     ├── 在 CANN 安装包中搜索：ls $ASCEND_HOME_PATH/aarch64-linux/include/es/es_nn/ | grep -i {OpType}
     ├── 有 ES API → 用 es::Xxx() 直接调用
     └── 无 ES API → 使用 CompliantNodeBuilder

Step 3: 创建头文件
    ├── 继承 PatternFusionPass
    ├── 添加 __attribute__((visibility("default")))
    └── 重写 Patterns()、MeetRequirements()、Replacement()

Step 4: 创建实现文件
    ├── Pattern(): EsGraphBuilder + CompliantNodeBuilder
    ├── MeetRequirements(): 平台 + dtype + 属性校验
    ├── Replacement(): 构建替换图 + InferShape
    └── 注册: REG_FUSION_PASS(...).Stage(按场景选择，如 kAfterInferShape / kCompatibleInherited)

Step 5: 迁移并适配 UT
    ├── 适配旧版测试场景到新框架
    ├── 创建 CMakeLists.txt 文件
    └── 确保测试覆盖所有模式

Step 6: 构建验证（以nn仓为例）
    ├── ```cd ops-nn && bash build.sh --opgraph -u --ops={目录名}```
    ├── 迭代修复错误
    └── 记录经验
```

### 4.1 Step 1 详解：阅读并理解旧代码

**必须分析的内容**：

1. **DefinePatterns()** — 定义了哪些 pattern？每个 pattern 匹配哪些算子类型？
2. **Fusion()** — 核心替换逻辑是什么？属性如何转换？
3. **属性差异** — 源算子和目标算子的属性名、类型、默认值有何不同？
4. **用例类型校验** — 支持哪些 dtype、format、attributes？
5. **芯片版本隔离保留** — 对芯片版本有什么要求，哪些版本需要被隔离，在什么条件下隔离？
6. **边界情况** — 有哪些特殊处理逻辑？

**常见陷阱**：
- 旧代码 `DefinePatterns()` 可能遗漏某些版本（如 V0 未定义 pattern 但 `Fusion()` 处理了 V0）
- 属性名在不同版本间可能不同（如 `padding` vs `padding_mode` vs `pads`）

### 4.2 Step 2 详解：ES API 检查

ES API 存放在 CANN 安装包中，通过环境变量 `$ASCEND_HOME_PATH` 定位。

```bash
# ES API 根目录（包含 es_nn/、es_math/、es_cv/ 三个子目录）
ls $ASCEND_HOME_PATH/aarch64-linux/include/es/

# 搜索特定算子是否有 ES API
ls $ASCEND_HOME_PATH/aarch64-linux/include/es/es_nn/ | grep -i {OpType}
ls $ASCEND_HOME_PATH/aarch64-linux/include/es/es_math/ | grep -i {OpType}
```

**三个子目录**：

| 目录 | 聚合头文件 | 包含的算子 |
|------|-----------|-----------|
| `es_nn/` | `es_nn_ops.h` | nn 仓算子（Where、LayerNorm、AddLayerNorm 等） |
| `es_math/` | `es_math_ops.h` | math 仓算子（Cast、Add、Abs 等） |
| `es_cv/` | `es_cv_ops.h` | cv 仓算子 |

**判断流程**：找到 ES API → 直接用 `es::OpType(...)` 调用；未找到 → 使用 `CompliantNodeBuilder` 手动构建。

**注意**：不要去 `build` 目录查找编译产物中的 ES API，构建顺序可能导致不可靠。**只查 CANN 安装包**。

### 4.3 Step 3-4 详解：三个核心函数

#### Patterns()

定义匹配模板，返回一个或多个 pattern：

```c++
std::vector<PatternUniqPtr> Patterns() override {
    std::vector<PatternUniqPtr> patterns;
    
    auto graphBuilder = es::EsGraphBuilder("pattern_name");
    auto x = graphBuilder.CreateInput(0);
    auto output = es::TargetOp(x, attrs...);
    auto graph = graphBuilder.BuildAndReset({output});
    
    auto pattern = std::make_unique<Pattern>(std::move(*graph));
    pattern->CaptureTensor({*output.GetProducer(), 0});  // 捕获节点
    patterns.emplace_back(std::move(pattern));
    
    return patterns;
}
```

**注意**：
- Pattern 必须包含完整算子结构，不能只有输入
- 多个版本可定义多个 pattern
- `CaptureTensor` 用于后续在 `MeetRequirements` / `Replacement` 中获取匹配节点

**可选输入 Pattern 构造**：

当源算子包含 optional input 时，优先使用 `CreateInputs<总输入数>()` 一次性创建完整输入数组。Pattern 侧主要覆盖“实际输入个数”，缺失几个 optional input，就在 optional input 区间置几个 `nullptr`。框架匹配时只识别最终非 `nullptr` 输入的个数是否与实际输入数匹配，不感知具体是哪一个 optional input 被置为 `nullptr`，因此通常不需要枚举所有 optional input 组合。

```c++
constexpr int requiredInputNum = 2;
constexpr int optionalInputNum = 8;
constexpr int totalInputNum = requiredInputNum + optionalInputNum;
constexpr int captureTensorIndex = 0;

std::vector<PatternUniqPtr> patterns;
for (int nullOptionalNum = 0; nullOptionalNum <= optionalInputNum; ++nullOptionalNum) {
    auto graphBuilder = es::EsGraphBuilder(kPassName);
    auto inputs = graphBuilder.CreateInputs<totalInputNum>();

    for (int i = requiredInputNum; i < requiredInputNum + nullOptionalNum; ++i) {
        inputs[i] = nullptr;
    }

    auto y = es::SourceOp(inputs[0], inputs[1], inputs[2], inputs[3], attrs...);
    auto graph = graphBuilder.BuildAndReset({y});
    auto pattern = std::make_unique<Pattern>(std::move(*graph));
    pattern->CaptureTensor({*y.GetProducer(), captureTensorIndex});
    patterns.emplace_back(std::move(pattern));
}
```

注意：
- 保持 required input 非空，只对 optional input 置 `nullptr`。
- Pattern 中 `nullptr` 用于调整可匹配的输入个数，通常从第一个 optional input 开始连续置空即可。
- ES API 调用仍按固定 IR 参数位置传入输入数组，不要压缩函数实参顺序。
- 如果 optional input 总数为 N，通常构造 N + 1 个 pattern，分别覆盖“缺失 0..N 个 optional input”的输入个数。
- 在 `Replacement()` 中判断实际图里的 optional input 是否存在时，可用 `GetInputDesc(inputIndex, desc) == GRAPH_SUCCESS`，并用固定的源/目标输入映射表维护源算子到目标算子的输入对应关系，例如 V4 算子替换为 V3 算子。

#### MeetRequirements()

过滤匹配结果，返回 true 表示需要替换：

```c++
bool MeetRequirements(const std::unique_ptr<MatchResult>& matchResult) override {
    // 1. 平台检查
    PlatformInfo platformInfo;
    OptionalInfo optionalInfo;
    OP_LOGE_IF(
        PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(
            platformInfo, optionalInfo) != SUCCESS,
        false, kPassName.c_str(), "Get platform_info failed.");
    
    const std::string soc = platformInfo.str_info.short_soc_version;
    if (!(soc == "Ascend910_93" || soc == "Ascend950")) {
        return false;
    }
    
    // 2. 数据类型检查
    // 3. 属性检查
    // ...
    
    return true;
}
```

**重要**：不要在 Replacement 中返回 nullptr，如果不需要替换，在 MeetRequirements 中返回 false。

#### Replacement()

可以通过在子类中实现Replacement()方法来定义替换结构：

```c++
GraphUniqPtr Replacement(const std::unique_ptr<MatchResult>& matchResult) override {
    // 1. 获取输入信息
    std::vector<SubgraphInput> subgraphInputs;
    matchResult->ToSubgraphBoundary()->GetAllInputs(subgraphInputs);
    
    std::vector<Shape> inputShapes;
    std::vector<DataType> inputDtypes;
    std::vector<Format> inputFormats;
    GetInputsInfo(subgraphInputs, inputShapes, inputDtypes, inputFormats);
    
    // 2. 构建替换图（必须传入完整信息）
    auto builder = es::EsGraphBuilder("replacement");
    auto rX = builder.CreateInput(
        0, "x", inputDtypes[0], inputFormats[0], inputShapes[0].GetDims());
    auto output = es::TargetOp(rX, attrs...);
    
    // 3. 构建并调用 InferShape（必须！）
    GraphUniqPtr replaceGraph = builder.BuildAndReset({output});
    if (InferShape(replaceGraph, subgraphInputs) != SUCCESS) {
        OPS_LOG_E(kPassName.c_str(), "InferShape failed.");
        return nullptr;
    }
    
    return replaceGraph;
}
```

**可以调用的工具函数**：
以下的工具函数为常用工具函数，如果有其他需求需要根据原始融合规则自行构造相关函数：
- `GetInputsInfo()` — 提取输入的 Shape、DataType、Format
- `InferShape()` — 对替换图执行 Shape/DataType 推导

### 4.4 Step 5 详解：UT 编写

**UT 测试类框架**：

```c++
class XxxFusionPassTest : public testing::Test {
protected:
    static void SetUpTestCase() {
        fe::PlatformInfo platformInfo;
        platformInfo.soc_info.ai_core_cnt = 64;
        platformInfo.str_info.short_soc_version = "Ascend910_93";
        fe::OptionalInfo optiInfo;
        optiInfo.soc_version = "Ascend910_93";
        fe::PlatformInfoManager::Instance().platform_info_map_["Ascend910_93"] = platformInfo;
        fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiInfo);
    }
};
```

**必须覆盖的测试场景**：

| 场景 | 说明 |
|------|------|
| `pattern_test` | 验证 Pattern 能正确创建 |
| `unsupported_dtype_fail` | 不支持的数据类型返回 NOT_CHANGED |
| `unsupported_platform_fail` | 不支持的平台返回 NOT_CHANGED |
| `fusion_success` | 正常融合场景 |
| `不同 Shape` | 验证不同输入维度 |
| `不同芯片版本` | 验证融合规则中出现的芯片版本，常见的有 Ascend910_93 和 Ascend950等 |

**可选输入 UT 构图**：

UT 构造源图时也要保持“完整输入数组 + 缺失 optional input 置空”的模式。推荐把 optional input 是否存在放入测试参数或 CSV，按参数设置 `nullptr`，这样可以直接覆盖不同可选输入组合。

```c++
auto graphBuilder = ge::es::EsGraphBuilder(kPassName);
auto inputs = graphBuilder.CreateInputs<totalInputNum>();

if (!param.hasBias) {
    inputs[biasIndex] = nullptr;
}
if (!param.hasScale) {
    inputs[scaleIndex] = nullptr;
}
if (!param.hasOffset) {
    inputs[offsetIndex] = nullptr;
}

auto y = ge::es::SourceOp(inputs[xIndex], inputs[weightIndex], inputs[biasIndex],
    inputs[scaleIndex], inputs[offsetIndex], attrs...);
auto graph = graphBuilder.BuildAndReset({y});
```

校验重点：
- 不存在的 optional input 应保持对应位置为 `nullptr`。
- 发生融合后，检查目标节点输入数量/输入 dtype/输出 dtype/关键 attr。
- 对存在输入重排的融合规则，显式检查源输入到目标输入的映射关系。

### 4.5 Step 6 详解：构建验证

```bash
# 构建并运行 UT
bash build.sh --opgraph -u --ops={目录名}

# 快速验证
bash build.sh --opgraph -u --ops=max_pool_v3 2>&1 | grep -i "error"
# 应无输出

bash build.sh --opgraph -u --ops=max_pool_v3 2>&1 | grep -i "running\|ok\|passed" | tail -100
```
## 五、常见报错信息速查

| 错误现象 | 原因 | 解决方案 |
|----------|------|----------|
| `--ops` 构建失败 "not exists" | 目录名不匹配 | 用 `ls {代码仓}/{分类}/` 确认实际目录名 |
| 编译错误 "undefined reference" | 缺 visibility 属性 | `.h` 加 `__attribute__((visibility("default")))` |
| 运行时错误码 `0x50104040` | Replacement 返回 nullptr | 在 MeetRequirements 返回 false，不在 Replacement 返回 nullptr |
| 替换后 Shape 丢失 | 未调用 InferShape | 在 Replacement 最后调用 `InferShape(replaceGraph, subgraphInputs)` |
| Format 信息错误 | InferShape 不推导 Format | 手动更新节点 Format |
| UT 失败 | 平台/输入信息未设置 | SetUp 中设置 PlatformInfo + 输入节点 TensorDesc |
| 旧 UT 平台 `Ascend910_95` | 新框架不支持 | 改为 `Ascend910_93` 或 `Ascend950`等 |


## 六. 代码风格强制规范（MUST）

**所有生成的 C++ 代码必须使用驼峰命名法（camelCase / PascalCase），严禁使用下划线命名法（snake_case）。**

详细规范请参见 `AGENT.md` 第 7 节「华为 C++ 编程风格规范」。

核心规则速查：

| 类别 | 规范 | 正确示例 | 错误示例 |
|------|------|---------|---------|
| 局部变量 | camelCase | `graphBuilder`, `inputDtype`, `shapeX` | `graph_builder`, `input_dtype`, `shape_x` |
| 常量 | camelCase / k前缀 | `passName`, `kCaptureTensorIdx` | `PASS_NAME`, `CAPTURE_TENSOR_IDX` |
| 函数 | PascalCase | `GetInputsInfo`, `InferShape` | `get_inputs_info`, `infer_shape` |
| 测试名 | camelCase | `whereFusionFloatSuccess` | `where_fusion_float_success` |
| **#include 路径** | **严禁修改（例外）** | `#include "es_nn_ops.h"` | 不可改为驼峰路径 |
| 文件名 | snake_case（例外） | `where_fusion_pass.cpp` | `WhereFusionPass.cpp` |
| **头文件(.h)内容** | **保持原始风格（例外）** | utils.h 中函数参数保持原样 | — |
| 宏/枚举 | 全大写/k前缀 | `REG_FUSION_PASS`, `kAfterInferShape` | - |

在 Step 3-5（创建头文件、实现文件、UT）的每一个步骤输出代码前，必须执行风格自检，确保无 snake_case 变量名。

## 七. 常见问题快速排查资料

| 问题 | 检查项 | 参考文档 |
|-----|-------|---------|
| 目标算子没有 ES API | 在 CANN 安装包中搜索 | `fusion_pass_common_errors.md` |
| Pattern 不匹配 | Pattern 必须包含完整算子结构 | `fusion_pass_notebook_pattern.md` |
| 工具函数未定义 | 自行实现 GetInputsInfo、InferShape | `fusion_pass_utils.md` |
| 返回神秘错误码 | Replacement 返回了 nullptr | `fusion_pass_common_errors.md` |
| Shape 丢失 | 未调用 InferShape | `fusion_pass_utils.md` |
| 编译错误 | 检查 visibility 属性 | `fusion_pass_common_errors.md` |
| UT 失败 | 检查平台信息和输入信息 | `fusion_pass_ut_guide.md` |

