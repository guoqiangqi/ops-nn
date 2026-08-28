# 代码概要

算子: matmul_biasadd | 功能: 将 MatMul/MatMulV2/BatchMatMul/BatchMatMulV2 + BiasAdd/Add 融合为带 has_bias=true 属性的单个 MatMul 类算子（bias 作为第三个输入） | 侧别: 其他（图融合 Pass 侧 / op_graph/fusion_pass）

> **侧别判定依据**: 代码位于 `op_graph/fusion_pass/` 目录；继承 `ge::fusion::PatternFusionPass`；使用 `EsGraphBuilder`/`CompliantNodeBuilder`/`REG_FUSION_PASS` 图操作 API；无 `__aicore__`/`AscendC::`（非 Kernel 侧），无 `gert::TilingContext`/`TilingData`（非 Tiling 侧）。本文件为 **图融合 Pass**，不属于 Kernel/Tiling 二分体系。

## 代码脉络

**入口**: `MatMulBiasAddFusionPass` 继承 `ge::fusion::PatternFusionPass`，框架调用 3 个 override 方法 → 被 `REG_FUSION_PASS(MatMulBiasAddFusionPass)` 注册到 GE 编译流水线（cpp:491） → 触发条件: 图中存在 MatMul 类算子 + BiasAdd/Add 后继节点，且 ge-compiler 版本 ≥ 90100000

**数据流**:
原图: `x1, x2 → MatMul → BiasAdd/Add(bias) → output` → Pattern 匹配捕获 matmul 节点(tensor 0) + add 节点(tensor 1) → 验证链校验 → 构造替换子图: `x1, x2, bias → MatMul(has_bias=true) → output`

**计算核心**: 无计算循环。核心为图结构变换 `Replacement()`（cpp:440-488），构造新 MatMul 节点（3 输入 + has_bias 属性）替换原 MatMul+BiasAdd/Add 两节点结构。

**分支覆盖**:
| 分支条件 | 位置(文件:行) | 触发场景 | 处理逻辑 | 涉及 API |
|---------|-------------|---------|---------|----------|
| ge-compiler 版本 < 90100000 | cpp:58-66 | 旧版本编译器不支持 | 跳过融合，返回 false | aclsysGetVersionNum |
| Add 算子的输入端口顺序 | cpp:166-182 | Add 的两个输入需区分 matmul 和 bias | 若 in0 不是 MatMul 类型则交换 idx (matmul=1,bias=0) | GetInDataNodesAndPortIndexs, IsMatMulType |
| Add 输入需 1D bias | cpp:129-164 | Add 要求一个输入为 1D 向量 | 检查 firstShape/secondShape 至少一个 size==1，且 biasDim==inputNdim | GetInputDesc, GetShape |
| BatchMatMul → BatchMatMulV2 升级 | cpp:341-350 | 匹配到旧 BatchMatMul | targetOpType 切换为 BatchMatMulV2 | GetType |
| Batch vs 非 Batch 属性名差异 | cpp:366-395 | transpose 属性名随算子类型变化 | Batch 用 adj_x1/adj_x2，非 Batch 用 transpose_x1/transpose_x2 | GetAttr, SetAttr |
| BiasAdd vs Add IR 定义差异 | cpp:235-257 | 模式构建时按算子类型构造 IR | BiasAdd: inputs={x,bias}; Add: inputs={x1,x2} | CompliantNodeBuilder |

**关键变量流转**:
| 变量 | 来源 | 用途 | 流转路径 |
|------|------|------|----------|
| matchedMatmulNode | MatchResult::GetCapturedTensor(0) | 被融合的 matmul 节点 | Patterns→MeetRequirements→Replacement |
| matchedAddNode | MatchResult::GetCapturedTensor(1) | 被融合的 add/biasadd 节点 | Patterns→MeetRequirements→Replacement |
| matmulInputIdx/biasInputIdx | ResolveFusionPorts 计算 | 区分 Add 两输入中哪个是 matmul 哪个是 bias | MeetRequirements→Replacement |
| targetOpTypeStr | ResolveTargetOpType 从 matchedMatmulNode 提取 | 新节点算子类型（BatchMatMul 会升级为 V2） | Replacement |
| biasDataNode | 从 addOpNode 反查 bias 输入节点 | 提取 bias tensorDesc + 作为新 matmul 第 3 输入 | Replacement |
| has_bias=true | CopyMatMulAttrs 中硬编码 (cpp:394) | 标记新 matmul 节点启用 bias | SetAttr |

**核心 API**: EsGraphBuilder, CompliantNodeBuilder, AddEdgeAndUpdatePeerDesc, MatchResult::GetCapturedTensor, Pattern::CaptureTensor, GNode::GetAttr/SetAttr, GeUtils::InferShape, aclsysGetVersionNum, REG_FUSION_PASS

**输出**: 返回 `GraphUniqPtr` 替换子图 → 经 `GeUtils::InferShape` 推导形状后返回框架，由框架执行子图替换

## 融合 Pass 业务语义

**数学运算**: `Z = MatMul(X1, X2) + Bias` → `Z = MatMul(X1, X2, Bias)` (has_bias=true) | **输入输出**: 3 输入(x1, x2, bias) → 1 输出(y)，bias 为 1D 向量
**融合类型**: 算子级线性融合（两算子合并为一带 bias 的 matmul），消除中间 tensor 的 kernel launch 和 GM 读写

### 模式定义
| 模式名 | MatMul 类型 | Add 类型 | 输入顺序 | 数量 |
|--------|------------|---------|---------|------|
| pattern_*_matmul_biasadd | MatMul | BiasAdd | - | 1 |
| pattern_*_matmul_add_mmfirst | MatMul | Add | matmul 在前 | 1 |
| pattern_*_matmul_add_mmsecond | MatMul | Add | matmul 在后 | 1 |
| （×4 matmul 类型） | MatMul/MatMulV2/BatchMatMul/BatchMatMulV2 | - | - | 12 个模式 |

### 验证策略
| 校验条件 | 位置(文件:行) | 数学不变量 |
|---------|-------------|-----------|
| ge-compiler 版本 ≥ 90100000 | cpp:65 | 版本兼容性：新 IR 格式仅在 901+ 支持 |
| Add 至少一个输入为 1D | cpp:140 | bias 必须为 1D 向量（elementwise 广播约束） |
| biasDim == inputNdim | cpp:158 | bias 维度等于 matmul 输出最后一维 N |
| MatMul 输入数 == 2 | cpp:197 | 原始 matmul 不应已带 bias（避免重复融合） |
| MatMul 输出仅 1 个消费者 | cpp:203 | matmul 输出仅被 add/biasadd 消费（确保安全融合） |
| Add/BiasAdd 输出数 == 1 | cpp:208 | add 节点输出唯一（可被替换） |
| Bias 节点输出数 == 1 | cpp:213 | bias 仅被当前 add 消费（确保独占） |
| 非 Batch 时 otherShape 维度 == 2 | cpp:116 | MatMul 输出为 2D（K×N），bias 对齐 N |

### 属性迁移策略
| 属性 | 来源 | 迁移逻辑 | 位置 |
|------|------|---------|------|
| transpose_x1/adj_x1 | 原 matmul | 直接复制，失败则默认 false | cpp:374-383 |
| transpose_x2/adj_x2 | 原 matmul | 直接复制，失败则默认 false | cpp:378-383 |
| offset_x | 原 matmul | 仅 V2 类型复制 | cpp:386-389 |
| has_bias | 硬编码 true | 新节点强制设置 | cpp:393-394 |
| _op_impl_mode_enum 等 | 原 matmul | CopyOtherAttrs 统一迁移（含 fixed_shift_value, stream label, aicore_num 等 8 项） | utils.cpp:155-201 |

## 变量溯源

> `MatMulBiasAddFusionPass` 类无成员变量（头文件仅声明 3 个 override 方法）。以下为 .cpp 匿名命名空间常量溯源。

| 变量 | 声明(文件:行) | 初始化(文件:行) | 校验(文件:行) | 来源类型 |
|------|-------------|----------------|-------------|---------|
| kPassName | cpp:52 | cpp:52 (constexpr) | 无（仅用于日志标签） | 编译期常量 |
| k2D | cpp:53 | cpp:53 (constexpr) | 无（仅用于维度比较） | 编译期常量 |
| kOpTypeBiasAdd | cpp:54 | cpp:54 (constexpr) | 无 | 编译期常量 |
| kOpTypeAdd | cpp:55 | cpp:55 (constexpr) | 无 | 编译期常量 |
| kAttrHasBias | cpp:56 | cpp:56 (constexpr) | 无 | 编译期常量 |
| kTargetGeCompilerVersion | utils.h:51 | utils.h:51 (constexpr=90100000) | cpp:65 版本比较 | 编译期常量（来自 utils 头文件） |
| kX1InputIdx/kX2InputIdx/kBiasInputIdx | utils.h:34-36 | utils.h:34-36 (constexpr=0/1/2) | 无 | 编译期常量（来自 utils 头文件） |
| kBaseNodeNum | utils.h:38 | utils.h:38 (constexpr=2) | cpp:197 输入数比较 | 编译期常量（来自 utils 头文件） |

## 函数清单

> 完整函数列表，供检视子 Agent 快速定位目标代码。

### matmul_biasadd_fusion_pass.cpp（实现文件）
| 函数 | 签名 | 行范围 | 角色 |
|------|------|--------|------|
| IsTargetVersion | bool IsTargetVersion() | 58-66 | 辅助：版本检查 |
| IsMatMulType(GNode) | bool IsMatMulType(const GNode& node) | 68-76 | 辅助：判断 GNode 是否为 MatMul 类 |
| IsBatchMatMulType | bool IsBatchMatMulType(const GNode& node) | 78-85 | 辅助：判断是否为 BatchMatMul 类 |
| IsType | bool IsType(const GNodePtr& nodePtr, const char* type) | 87-94 | 辅助：通用类型判断 |
| IsMatMulType(GNodePtr) | bool IsMatMulType(const GNodePtr& nodePtr) | 96-100 | 辅助：GNodePtr 重载 |
| IsBatchOpType | bool IsBatchOpType(const AscendString& opTypeStr) | 102-105 | 辅助：按类型字符串判断 |
| HasOffsetWInput | bool HasOffsetWInput(const AscendString& opTypeStr) | 107-110 | 辅助：判断是否有 offset_w 输入 |
| ExtractBiasAndInputDim | bool ExtractBiasAndInputDim(const std::vector<int64_t>& biasShape, const std::vector<int64_t>& otherShape, bool isBatch, int64_t& biasDim, int64_t& inputNdim) | 112-127 | 辅助：提取 bias 维度和输入 N 维 |
| CheckAddDtype | bool CheckAddDtype(const GNode& matmulOpNode, const GNode& addOpNode) | 129-164 | 验证：Add 输入 dtype/shape 校验 |
| ResolveFusionPorts | bool ResolveFusionPorts(const GNode& addOpNode, int32_t& matmulInputIdx, int32_t& biasInputIdx) | 166-182 | 验证：解析 Add 输入端口角色 |
| ValidateFusionPreconditions | bool ValidateFusionPreconditions(const GNode& matmulOpNode, const GNode& addOpNode, const GNode& biasDataNode) | 184-219 | 验证：融合前置条件校验 |
| GetMatchedNodes | bool GetMatchedNodes(const std::unique_ptr<MatchResult>& matchResult, GNode& matmulNode, GNode& addNode) | 221-233 | 辅助：从 MatchResult 提取匹配节点 |
| CreateBiasAddOrAddNode | EsTensorHolder CreateBiasAddOrAddNode(EsGraphBuilder& builder, const char* opType, const EsTensorHolder& input0, const EsTensorHolder& input1) | 235-257 | 模式构建：创建 BiasAdd/Add 节点 |
| BuildBiasAddPattern | PatternUniqPtr BuildBiasAddPattern(const std::string& patternName, const char* matmulOpType, const char* addOpType, bool reversed) | 259-283 | 模式构建：构建单个融合模式 |
| BuildAllBiasAddPatterns | std::vector<PatternUniqPtr> BuildAllBiasAddPatterns(const std::string& prefix) | 285-307 | 模式构建：构建全部 12 个模式 |
| CreateReplaceInput | EsTensorHolder CreateReplaceInput(EsGraphBuilder& builder, int64_t idx, const char* name, const TensorDesc& srcDesc) | 309-323 | 替换辅助：创建替换子图输入 |
| InferShape | Status InferShape(const GraphUniqPtr& replaceGraph, const std::vector<SubgraphInput>& subgraphInputs) | 325-339 | 替换辅助：形状推导 |
| ResolveTargetOpType | bool ResolveTargetOpType(const GNode& matchedMatmulNode, AscendString& targetOpTypeStr) | 341-350 | 替换辅助：解析目标算子类型（BatchMatMul→V2） |
| GetMatchedTensorDescs | bool GetMatchedTensorDescs(const GNode& matchedMatmulNode, const GNode& biasDataNode, TensorDesc& x1Desc, TensorDesc& x2Desc, TensorDesc& biasDesc, TensorDesc& outputDesc) | 352-364 | 替换辅助：提取 TensorDesc |
| CopyMatMulAttrs | void CopyMatMulAttrs(const GNode& matchedMatmulNode, GNode& newMatmulNode, const AscendString& targetOpTypeStr) | 366-395 | 替换辅助：迁移属性 |
| Patterns | std::vector<PatternUniqPtr> MatMulBiasAddFusionPass::Patterns() | 399 | **入口**：模式定义 |
| MeetRequirements | bool MatMulBiasAddFusionPass::MeetRequirements(const std::unique_ptr<MatchResult>& matchResult) | 401-438 | **入口**：验证是否满足融合条件 |
| Replacement | GraphUniqPtr MatMulBiasAddFusionPass::Replacement(const std::unique_ptr<MatchResult>& matchResult) | 440-488 | **入口**：构造替换子图 |

### matmul_biasadd_fusion_pass.h（头文件）
| 函数 | 签名 | 行范围 | 角色 |
|------|------|--------|------|
| Patterns | std::vector<ge::fusion::PatternUniqPtr> Patterns() override | 20 | 入口声明 |
| MeetRequirements | bool MeetRequirements(const std::unique_ptr<ge::fusion::MatchResult>& matchResult) override | 22 | 入口声明 |
| Replacement | std::unique_ptr<ge::Graph> Replacement(const std::unique_ptr<ge::fusion::MatchResult>& matchResult) override | 24 | 入口声明 |

### test_matmul_biasadd_fusion_pass.cpp（UT 测试文件）
| 函数 | 签名 | 行范围 | 角色 |
|------|------|--------|------|
| SetPlatformInfo950 | void SetPlatformInfo950() | 33-47 | 测试 setup：设置 Ascend950 平台信息 |
| MakeTensorDesc | TensorDesc MakeTensorDesc(const std::vector<int64_t>& dims, DataType dtype, Format format) | 49-55 | 测试辅助：构造 TensorDesc |
| CountNodes | int CountNodes(const std::shared_ptr<Graph>& graph, const char* nodeType) | 57-68 | 测试辅助：统计图中指定类型节点数 |
| FindFirstNodeByOpType | bool FindFirstNodeByOpType(const std::shared_ptr<Graph>& graph, const char* opType, GNode& outNode) | 70-81 | 测试辅助：按类型查找首个节点 |
| BuildMatMulIrInputs | std::vector<CompliantNodeBuilder::IrInputDef> BuildMatMulIrInputs(const char* opType) | 83-98 | 测试辅助：构造 MatMul IR 输入定义 |
| BuildMatMulIrAttrs | std::vector<CompliantNodeBuilder::IrAttrDef> BuildMatMulIrAttrs(const char* opType) | 100-115 | 测试辅助：构造 MatMul IR 属性定义 |
| BuildMatMulBiasAddGraph | std::shared_ptr<Graph> BuildMatMulBiasAddGraph(...) | 117-194 | 测试辅助：构建 MatMul+BiasAdd/Add 测试图 |
| CheckHasBiasAttr | void CheckHasBiasAttr(const std::shared_ptr<Graph>& graph, const char* matmulOpType, bool expected) | 196-203 | 断言辅助：验证 has_bias 属性 |
| CheckInputCount | void CheckInputCount(const std::shared_ptr<Graph>& graph, const char* matmulOpType, size_t expected) | 205-210 | 断言辅助：验证输入数 |
| CheckBiasInputShape | void CheckBiasInputShape(const std::shared_ptr<Graph>& graph, const char* matmulOpType, const std::vector<int64_t>& expectedDims) | 212-224 | 断言辅助：验证 bias 输入 shape |
| 23 个 TEST_F | TEST_F(MatMulBiasAddFusionPassTest, ...) | 239-1090 | 测试用例（见下表） |

## API 调用索引

> 本代码不使用 AscendC 内核 API（无 DataCopy/EnQue 等）。以下为图操作框架 API。

### matmul_biasadd_fusion_pass.cpp
| API | 行号 | 上下文 |
|-----|------|--------|
| aclsysGetVersionNum | 61 | 获取 ge-compiler 版本号，用于版本门控 |
| GNode::GetType | 71,81,93 | 获取节点算子类型 |
| GNodePtr->GetType | 93 | GNodePtr 重载获取类型 |
| GNode::GetInputDesc | 133,135 | 获取 Add 输入 TensorDesc |
| TensorDesc::GetShape().GetDims | 138,139 | 获取输入 shape |
| GNode::GetInDataNodesAndPortIndexs | 175,421,422,453 | 获取输入数据节点和端口索引 |
| GNode::GetInputsSize | 197 | 获取 matmul 输入数量 |
| GNode::GetOutDataNodesAndPortIndexs | 202 | 获取 matmul 输出消费者列表 |
| GNode::GetOutputsSize | 208,213 | 获取输出数量 |
| MatchResult::GetCapturedTensor | 224,229 | 从匹配结果提取捕获的 tensor |
| EsGraphBuilder::GetCGraphBuilder()->GetGraph | 238 | 获取底层 Graph 指针 |
| CompliantNodeBuilder (OpType/Name/IrDefInputs/IrDefOutputs/Build) | 247-252 | 构建 BiasAdd/Add 节点 |
| AddEdgeAndUpdatePeerDesc | 253,254 | 添加数据边并更新对端 Desc |
| graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode | 255 | 从节点获取 TensorHolder |
| EsGraphBuilder(patternName) | 262 | 构造图构建器 |
| EsGraphBuilder::CreateInput | 263-265 | 创建图输入占位 |
| EsGraphBuilder::BuildAndReset | 278 | 构建并重置图 |
| Pattern(std::move(*graph)) | 279 | 构造 Pattern 对象 |
| Pattern::CaptureTensor | 280,281 | 捕获 matmul/add tensor |
| EsGraphBuilder::CreateInput (带 name/dtype/format/dims) | 311 | 创建带元信息的输入 |
| GNode::GetOutputDesc | 315 | 获取输出 TensorDesc |
| TensorDesc::SetDataType/SetFormat/SetShape/SetOriginShape/SetOriginFormat | 316-320 | 设置 TensorDesc 元信息 |
| GNode::UpdateOutputDesc | 321 | 更新输出 Desc |
| MatchResult::ToSubgraphBoundary()->GetAllInputs | 469 | 获取子图边界输入 |
| EsGraphBuilder::CreateInput (带 name/desc) | 472-474 | 创建替换子图输入 |
| CreateMatMulLikeNode | 476 | 创建新 MatMul 节点（3 输入+bias） |
| rMatMul.GetProducer | 477 | 获取新节点 GNode |
| GNode::GetAttr | 374,378,386 | 读取属性（transpose/offset_x） |
| GNode::SetAttr | 382,383,387,394 | 设置属性（transpose/offset_x/has_bias） |
| CopyOtherAttrs | 391 | 复制其他属性（来自 utils） |
| GNode::UpdateOutputDesc | 480 | 更新新 matmul 输出 Desc |
| GeUtils::InferShape | 338 | 子图形状推导 |
| REG_FUSION_PASS | 491 | 注册融合 Pass |
| CustomPassStage::kCompatibleInherited/kAfterInferShape | 492 | 按版本选择 Pass 阶段 |

### test_matmul_biasadd_fusion_pass.cpp（关键 API）
| API | 行号 | 上下文 |
|-----|------|--------|
| PlatformInfoManager::Instance().platform_info_map_ | 45 | 注入 Ascend950 平台信息 |
| PlatformInfoManager::Instance().SetOptionalCompilationInfo | 46 | 设置可选编译信息 |
| CustomPassContext::SetPassName | 245,260,... | 设置 Pass 名称 |
| MatMulBiasAddFusionPass::Run | 247,262,... | 执行融合 Pass |
| Graph::AddControlEdge | 828,830 | 添加控制边（测试 ctrl edge 场景） |
| GNode::GetOutControlNodes/GetInControlNodes | 845,846 | 获取控制边节点 |
| GNode::GetAllNodes | 60,72 | 遍历图中所有节点 |

## 常量清单

> 编译期常量及其值，供检视子 Agent 校验类型安全和溢出。

### matmul_biasadd_fusion_pass.cpp（本地常量）
| 常量 | 值 | 位置(行) | 用途 |
|------|-----|---------|------|
| kPassName | "MatMulBiasAddFusionPass" | 52 | 日志标签 |
| k2D | 2 | 53 | MatMul 输出维度期望值（非 Batch 时） |
| kOpTypeBiasAdd | "BiasAdd" | 54 | BiasAdd 算子类型字符串 |
| kOpTypeAdd | "Add" | 55 | Add 算子类型字符串 |
| kAttrHasBias | "has_bias" | 56 | has_bias 属性名 |

### matmul_fusion_utils_pass.h（共享常量，来自上游头文件）
| 常量 | 值 | 位置(行) | 用途 |
|------|-----|---------|------|
| kX1InputIdx | 0 | 34 | x1 输入索引 |
| kX2InputIdx | 1 | 35 | x2 输入索引 |
| kBiasInputIdx | 2 | 36 | bias 输入索引 |
| kOffsetWInputIdx | 3 | 37 | offset_w 输入索引 |
| kBaseNodeNum | 2 | 38 | matmul 基础输入数（无 bias 时） |
| kThreeInputNum | 3 | 39 | 3 输入数 |
| kFourInputNum | 4 | 40 | 4 输入数 |
| kCaptureTensorIdx | 0 | 41 | CaptureTensor 索引 |
| kOpTypeMatMul | "MatMul" | 42 | MatMul 算子类型 |
| kOpTypeMatMulV2 | "MatMulV2" | 43 | MatMulV2 算子类型 |
| kOpTypeBatchMatMul | "BatchMatMul" | 44 | BatchMatMul 算子类型 |
| kOpTypeBatchMatMulV2 | "BatchMatMulV2" | 45 | BatchMatMulV2 算子类型 |
| kAttrAdjX1 | "adj_x1" | 46 | Batch 转置属性 x1 |
| kAttrAdjX2 | "adj_x2" | 47 | Batch 转置属性 x2 |
| kAttrTransposeX1 | "transpose_x1" | 48 | 非 Batch 转置属性 x1 |
| kAttrTransposeX2 | "transpose_x2" | 49 | 非 Batch 转置属性 x2 |
| kAttrOffsetX | "offset_x" | 50 | offset_x 属性 |
| kTargetGeCompilerVersion | 90100000 | 51 | 目标 ge-compiler 最低版本 |

### test_matmul_biasadd_fusion_pass.cpp（本地常量）
| 常量 | 值 | 位置(行) | 用途 |
|------|-----|---------|------|
| kPassName | "MatMulBiasAddFusionPass" | 31 | 测试用 Pass 名称（与实现重复） |

## 跨文件防御摘要

> 以下发现来自 Step 4 的跨文件追踪，供后续检视子 Agent 直接利用。

| 关联文件 | 关键发现 | 位置(文件:行) | 影响范围 |
|---------|---------|-------------|---------|
| matmul_fusion_utils_pass.h | FUSION_PASS_CHECK 宏定义：condition 为 true 时执行 log_func 并 return_expr，含 static_assert 校验 bool 类型 | utils.h:23-30 | 所有 FUSION_PASS_CHECK 调用点的错误处理行为 |
| matmul_fusion_utils_pass.h | 所有共享常量定义（kX1InputIdx=0, kX2InputIdx=1, kBiasInputIdx=2, kBaseNodeNum=2, kTargetGeCompilerVersion=90100000 等） | utils.h:34-51 | 输入索引、节点数、版本门控的所有比较操作 |
| matmul_fusion_utils_pass.h | CreateMatMulLikeNode 声明：创建带 x1/x2/bias(optional)/offset_w(optional) IR 的 MatMul 节点 | utils.h:64-66 | cpp:267(模式构建), cpp:476(替换构建) 的节点创建 |
| matmul_fusion_utils_pass.h | CopyOtherAttrs 声明：复制 _op_impl_mode_enum, fixed_shift_value, stream label, aicore_num, enable_uncache 等 8 项属性 | utils.h:59 | cpp:391 的属性迁移 |
| matmul_fusion_utils_pass.cpp | CreateMatMulLikeNode 实现：使用 CompliantNodeBuilder 构建 IR（inputs={x1,x2,bias,offset_w?}, attrs={transX1,transX2,offsetX?}），AddEdgeAndUpdatePeerDesc 连接 x1/x2，AddOptionalEdges 连接 bias/offset_w | utils.cpp:214-255 | 新 MatMul 节点的 IR 结构和数据边连接方式 |
| matmul_fusion_utils_pass.cpp | CopyOtherAttrs 实现：复制 _op_impl_mode_enum(int64), fixed_shift_value(int64), _user_stream_label/_user_stream_priority/_super_kernel_scope/_super_kernel_options/_op_aicore_num/_op_vectorcore_num(AscendString), enable_uncache(int64) | utils.cpp:155-201 | 新 MatMul 节点继承的所有非显式属性 |
| error_util.h | OPS_LOG_D/I/W/E 宏定义，通过 Ops::Base::GetSafeStr/GetOpInfo 包装日志 | error_util.h:43-50 | 所有日志输出 |
| error_util.h | OPS_ERR_IF 宏：使用 __builtin_expect(cond,0) 的 unlikely 分支 | error_util.h:52-56 | （本文件未直接使用，CreateMatMulLikeNode 中使用） |
| matmul_biasadd_fusion_pass.h | 类声明：MatMulBiasAddFusionPass 继承 PatternFusionPass，3 个 protected override（Patterns/MeetRequirements/Replacement），无成员变量 | h:18-25 | 实现文件的类结构 |
| test_matmul_biasadd_fusion_pass.cpp | 23 个 TEST_F 覆盖成功/失败/边界场景 | test:239-1090 | 验证融合 Pass 的正确性和鲁棒性 |
| test_matmul_biasadd_fusion_pass.cpp | SetPlatformInfo950 设置 Ascend950 平台（ai_core_cnt=24, l1=512KB, l2=192MB） | test:33-47 | 所有测试的平台前置条件 |

## TilingData 值域溯源

> 不适用。本代码为图融合 Pass，不涉及 TilingData 结构。无 `tilingData->xxx` 字段读取，无 `op_host/*.cpp` Tiling 代码。

## 芯片架构参数

> 本融合 Pass 不直接依赖芯片架构参数（无 NPU arch 相关分支）。以下为 UT 测试中注入的平台信息：

| 参数 | 值 | 来源 | 影响范围 |
|------|-----|------|---------|
| ai_core_cnt | 24 | test:37 (PlatformInfo.soc_info.ai_core_cnt) | 仅影响测试环境 |
| l1_size | 512KB (524288B) | test:38 | 仅影响测试环境 |
| l2_size | 192MB | test:39 | 仅影响测试环境 |
| soc_version | "Ascend950" | test:40 | 测试平台标识 |

## 代码关联

**上游文件**:
| 文件路径 | 关联方式 | 依据 |
|----------|----------|------|
| matmul/common/op_graph/fusion_pass/matmul_fusion_utils_pass.h | #include "common/op_graph/fusion_pass/matmul_fusion_utils_pass.h" | cpp:36 — 提供常量、FUSION_PASS_CHECK 宏、CreateMatMulLikeNode/CopyOtherAttrs 声明 |
| common/inc/error_util.h | #include "common/inc/error_util.h" | cpp:35 — 提供 OPS_LOG_D/I/W/E 日志宏 |
| ge/es_graph_builder.h | #include | cpp:38 — 提供 EsGraphBuilder |
| ge/compliant_node_builder.h | #include | cpp:38 — 提供 CompliantNodeBuilder |
| ge/ge_utils.h | #include | cpp:39 — 提供 GeUtils::InferShape |
| platform/platform_info.h | #include | cpp:40 — 提供 PlatformInfo（版本检查间接依赖） |
| version/ge-compiler_version.h | #include | cpp:41 — 提供 GE_COMPILER_VERSION_NUM 宏 |
| acl/acl_rt.h | #include | cpp:42 — 提供 aclsysGetVersionNum |
| ge/fusion/pass/pattern_fusion_pass.h | #include (via h:14) | 提供 PatternFusionPass 基类 |

**下游文件**:
| 文件路径/API | 关联方式 | 依据 |
|----------|----------|------|
| test_matmul_biasadd_fusion_pass.cpp | 测试依赖 | test:22 #include "../../../op_graph/fusion_pass/matmul_biasadd_fusion_pass.h" |
| matmul_fusion_utils_pass.cpp | 实现依赖 | 提供 CreateMatMulLikeNode/CopyOtherAttrs 实现 |
| GE 编译框架 | 注册依赖 | REG_FUSION_PASS 宏注册到 GE 流水线 |

## 高性能设计（仅 Kernel 侧）

> 不适用。本代码为图融合 Pass，不涉及 AI Core 流水线、Buffer 管理、多核切分等 Kernel 级性能设计。融合本身的性能收益在于消除中间 tensor 的 kernel launch 和 GM 读写开销。

## 跨文件关系（多文件）

> 追踪 file_input 中 3 个文件之间的依赖关系。

| 关系类型 | 源文件 | 目标文件 | 内容 | 位置 |
|---------|--------|---------|------|------|
| include | test_matmul_biasadd_fusion_pass.cpp | matmul_biasadd_fusion_pass.h | 测试包含被测类声明 | test:22 → h:1 |
| 实现 | matmul_biasadd_fusion_pass.cpp | matmul_biasadd_fusion_pass.h | 实现头文件声明的 3 个 override 方法 | cpp:27 include → h:18 类声明 |
| 共享常量 | matmul_biasadd_fusion_pass.cpp | matmul_fusion_utils_pass.h | 使用 kX1InputIdx/kOpTypeMatMul/kTargetGeCompilerVersion 等常量 | cpp:36 include → utils.h:34-51 |
| 函数调用 | matmul_biasadd_fusion_pass.cpp | matmul_fusion_utils_pass.cpp | 调用 CreateMatMulLikeNode (cpp:267,476), CopyOtherAttrs (cpp:391) | utils.cpp:214, utils.cpp:155 |
| 宏使用 | matmul_biasadd_fusion_pass.cpp | matmul_fusion_utils_pass.h | FUSION_PASS_CHECK 宏（condition+log+return 三段式） | utils.h:23-30 → cpp:133,135,224,229,411,445,450,454,458,465,485 |
| 共享常量 | test_matmul_biasadd_fusion_pass.cpp | matmul_biasadd_fusion_pass.cpp | kPassName 常量重复定义（"MatMulBiasAddFusionPass"） | test:31 = cpp:52 |
| 测试验证 | test_matmul_biasadd_fusion_pass.cpp | matmul_biasadd_fusion_pass.cpp | 23 个 TEST_F 通过 pass.Run() 验证 Patterns/MeetRequirements/Replacement 逻辑 | test:247,262,... → cpp:399,401,440 |

### UT 测试覆盖摘要

| 类别 | 用例数 | 代表用例 | 覆盖场景 |
|------|--------|---------|---------|
| 融合成功（正常） | 13 | batchMatMulBiasAddFp16, matMulAddMmFirstFp16, matMulV2AddFp16, batchMatMulV2BiasAddBf16, matMulAddDynamicShape | 4 种 MatMul 类型 × BiasAdd/Add × FP16/BF16/动态 shape × 输入顺序 |
| 融合成功（带下游） | 3 | batchMatMulBiasAddWithRelu, biasAddOutputToMultipleNodes, matMulBiasAddWithCtrlEdges | 下游有 Relu/Neg、多输出、控制边迁移 |
| 融合成功（多节点） | 1 | fanOutPredecessorNodeOrderTest | 多个 MatMul+BiasAdd 同时存在，验证节点顺序 |
| 融合失败（前置条件） | 6 | batchMatMulAddNot1DBias, matMulAddBiasDimMismatch, matMulAlreadyHasBias, matMulOutputToMultipleNodes, addNon1DBiasMm*, matMulAddMm*Non2DOutput | bias 非 1D、维度不匹配、已带 bias、matmul 多输出、输出非 2D |
| **合计** | **23** | — | — |
