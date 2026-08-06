# BiasAdd-Conv 精简验收测试实施方案

## 1. 文档状态

- 状态：已确认，待实施
- 制定日期：2026-08-05
- 目标：在不修改任何既有测试和辅助函数的前提下，在现有 UT 文件末尾追加少于 20 个测试，覆盖旧 UT 的独立行为、当前八个 Pattern，以及融合后的关键图结构
- 新增测试数量：15 个

## 2. 背景和约束

当前 BiasAdd-Conv 测试文件代码量较大，不适合在短时间代码审议中逐个分析全部辅助函数和全部测试。为降低审议成本，在该文件末尾追加一个边界清楚、显式、数量受控的验收测试区块。

本方案遵守以下约束：

1. 现有 `test_biasadd_conv_fusion_pass.cpp` 只允许在文件末尾追加验收测试，不得修改追加点之前的任何既有内容；
2. 新增测试数量不超过 20 个，本方案固定为 15 个；
3. “数量不超过 20 个”指新增验收测试数量，现有测试数量已经超过 20 个，且不能在“不修改既有测试”的前提下压缩；
4. 新测试尽量直接使用新框架接口，不依赖现有文件中的自定义构图和验证辅助函数；
5. 旧 UT 用于确认已经实际验证的输入图和结果，新测试不得借迁移旧 UT 扩大或缩小旧行为；
6. 每个当前 Pattern 至少有一个正例；
7. 正例必须验证融合后目标图，不能只验证 Tail 消失；
8. 反例必须验证原关键结构保持，不能只验证 Pass 返回 `GRAPH_NOT_CHANGED`；
9. 测试使用显式用例，不使用循环或参数化测试隐藏不同 Pattern；
10. 本方案不修改生产代码、行为合同、SD、CMake、既有测试、既有 fixture 或既有辅助函数；唯一允许的 UT 变更是在文件末尾追加新区块。

## 3. 参考文件

### 3.1 旧 UT

```text
/mnt/workspace/gitCode/yan_sui/canndev/ops/built-in/tests/ut/
graph_fusion/ai_core/biasadd_conv_fusion_test.cpp
```

作用：确认旧测试实际构造的图、平台条件和已经执行过的融合结果。

### 3.2 当前 Pass

```text
conv/conv2d_v2/op_graph/fusion_pass/biasadd_conv_fusion_pass.cpp
conv/conv2d_v2/op_graph/fusion_pass/biasadd_conv_fusion_pass.h
```

作用：确认当前八个 Pattern 的真实划分，以及执行 Pass 所需的新框架接口。

### 3.3 现有 UT

```text
conv/conv2d_v2/tests/ut/op_graph/test_biasadd_conv_fusion_pass.cpp
```

作用：保留现有回归能力，并作为 15 个新增验收测试的追加位置。新增测试不得修改或删除文件中已经存在的测试、fixture 和辅助函数。

## 4. 追加位置和既有内容保护

不新增测试源码文件。15 个测试统一追加到以下文件末尾：

```text
conv/conv2d_v2/tests/ut/op_graph/test_biasadd_conv_fusion_pass.cpp
```

追加位置为当前最后一个既有 `TEST_F` 的结束大括号之后。追加区块必须使用清晰的固定边界：

```cpp
// ============================================================================
// BiasAdd-Conv 精简验收测试
// 以下测试只使用框架接口，不修改或依赖上方既有测试的实现逻辑。
// ============================================================================
```

由于新增内容仍位于已经参与构建的 `.cpp` 文件中，因此不需要修改 CMake，也不需要依赖新增文件被通配规则发现。

### 4.1 追加前记录既有内容边界

追加前记录原文件行数 `N`：

```bash
testFile=conv/conv2d_v2/tests/ut/op_graph/test_biasadd_conv_fusion_pass.cpp
originalLineCount=$(wc -l < "$testFile")
printf '%s\n' "$originalLineCount"
```

然后计算前 `N` 行的 SHA-256：

```bash
head -n "$originalLineCount" "$testFile" | sha256sum
```

同时保存 `originalLineCount` 和哈希结果，作为既有内容基线。

### 4.2 追加后验证既有内容未改变

追加测试后，继续使用实施前保存的 `originalLineCount` 计算前 `N` 行哈希：

```bash
head -n "$originalLineCount" "$testFile" | sha256sum
```

前 `N` 行哈希必须与追加前一致。新增内容必须全部位于第 `N+1` 行及其后；不得通过在文件中间插入内容后再恢复总行数的方式绕过检查。

## 5. 当前八个 Pattern

当前实现包含六个普通 Pattern 和两个 R Pattern：

| Pattern 编号 | 输入主结构 | 说明 |
| --- | --- | --- |
| PT-01 | Conv2D + Add | 普通 Pattern |
| PT-02 | Conv2D + BiasAdd | 普通 Pattern |
| PT-03 | DepthwiseConv2D + Add | 普通 Pattern |
| PT-04 | DepthwiseConv2D + BiasAdd | 普通 Pattern |
| PT-05 | Conv3D + Add | 普通 Pattern，不包含 Reshape |
| PT-06 | Conv3D + BiasAdd | 普通 Pattern |
| PT-07 | Conv3D + Add + Reshape，R single | Reshape 只有 Add 一个直接数据消费者，且不是外部输出 |
| PT-08 | Conv3D + Add + Reshape，R double | Reshape 还有其他消费者，或者需要作为外部输出保留 |

普通 Pattern 固定为：

```text
x -------> Conv.input0
filter --> Conv.input1
Conv.output0 --> Add/BiasAdd.input0
bias ---------> Add/BiasAdd.input1
```

R Pattern 固定为：

```text
x -------> Conv3D.input0
filter --> Conv3D.input1

bias  --> Reshape.input0
shape --> Reshape.input1

Conv3D.output0  --> Add.input0
Reshape.output0 --> Add.input1
```

## 6. 旧 UT 独立行为整理

旧文件共有 11 个测试。其中 V100 和 V220 存在四组输入结构相同、平台不同或行为重复的测试。按独立行为整理后，需要迁移以下 8 个测试。

| 新编号 | 旧 UT 行为 | 平台 | 预期结果 | 主要验证目的 |
| --- | --- | --- | --- | --- |
| L-01 | Conv2D + BiasAdd + Const，BiasAdd 有两个下游消费者 | Ascend910A，无 FixPipe | 融合 | Const 路径与两个下游重连 |
| L-02 | Conv2D + BiasAdd + Const，BiasAdd 有两个下游消费者 | Ascend910B，有 FixPipe | 融合 | Const 路径不依赖 FixPipe |
| L-03 | Conv2D + Add + Variable bias | 代表性有效平台 | 不融合 | Variable + Add 旧反例 |
| L-04 | 已带 bias 的 Conv2D + BiasAdd | 代表性有效平台 | 不融合 | 原 Conv input2 已连接时拒绝 |
| L-05 | Conv3D + Add + Reshape，bias 为 Data、shape 为 Const | 代表性有效平台 | 不融合 | 复刻旧 R 反例 |
| L-06 | Conv2D + BiasAdd + 直接 Data bias | Ascend910A，无 FixPipe | 不融合 | P 路径平台反例 |
| L-07 | Conv2D + BiasAdd + 直接 Data bias | Ascend910B，有 FixPipe | 融合 | P 路径平台正例 |
| L-08 | Conv2D + Add + Const `[1]`，Conv Cout=64 | 代表性有效平台 | 不融合 | 一维 Const 与 Cout 不匹配 |

“代表性有效平台”默认使用平台信息能够正常查询的 Ascend910B。该选择只减少重复测试，不改变输入图的旧判断条件。

## 7. 八个 Pattern 的正例安排

L-01、L-02 和 L-07 已覆盖 PT-02，即 Conv2D + BiasAdd。其余七个 Pattern 分别新增一个正例。

| 新编号 | 覆盖 Pattern | bias 来源 | 预期结果 | 同时覆盖的模式 |
| --- | --- | --- | --- | --- |
| P-01 | PT-01：Conv2D + Add | Const | 融合 | C |
| P-02 | PT-03：DepthwiseConv2D + Add | Const | 融合 | C |
| P-03 | PT-04：DepthwiseConv2D + BiasAdd | Variable | 融合 | T |
| P-04 | PT-05：普通 Conv3D + Add | 直接 Const，不经过 Reshape | 融合 | C |
| P-05 | PT-06：Conv3D + BiasAdd | Const | 融合 | C |
| P-06 | PT-07：R single | Const bias + Data shape | 融合 | R |
| P-07 | PT-08：R double | Const bias + Data shape | 融合 | R |

P 模式由 L-06 和 L-07 覆盖。因此 15 个测试同时覆盖 T、C、R、P 四类 bias 路径。

## 8. 测试总数

```text
旧 UT 独立行为迁移：8 个
其余 Pattern 正例：7 个
总计：15 个
```

不再增加只改变 dtype、format 或 shape 参数但没有独立代码路径的组合测试。此类覆盖继续由现有 UT 承担。

## 9. 接口使用规范

### 9.1 允许直接使用的框架接口

新测试直接使用以下框架和测试接口：

- `es::EsGraphBuilder`；
- `es::CompliantNodeBuilder`；
- `es::AddEdgeAndUpdatePeerDesc`；
- `Graph`、`GNode`；
- `TensorDesc`、`Tensor`；
- `CustomPassContext`；
- `ops::BiasaddConvFusionPass::Run`；
- GoogleTest 的 `ASSERT_*` 和 `EXPECT_*`。

### 9.2 不使用的现有自定义辅助函数

新测试不调用现有测试文件中的以下辅助函数：

```text
BuildConstNode
BuildConstNodeWithValue
BuildVariableNode
BuildConvNode
BuildConvNodeWithBias
BuildAddNode
BuildBiasAddNode
BuildReshapeNode
RunPass
CountNodes
FindFirstNodeByType
ExpectFusionTargetGraph
```

### 9.3 允许保留的最小公共结构

在追加区块中定义新的 acceptance fixture，不修改或继承既有 fixture 的内部实现。允许使用 GoogleTest 标准 fixture 的 `SetUp()` 和 `TearDown()`：

- `SetUp()` 注入测试所需的平台信息；
- `TearDown()` 清空平台信息，避免用例之间互相影响。

不得在 fixture 中隐藏图构造、Pass 结果判断或目标图断言。

新增测试统一使用独立名称前缀，例如：

```text
BiasaddConvFusionAcceptanceTest
acceptanceLegacy...
acceptancePattern...
```

名称必须与既有测试明显区分，方便使用 GoogleTest filter 只运行追加区块。

### 9.4 禁止的抽象方式

为了便于逐个审议，不使用：

- 自定义图工厂；
- 将完整测试图隐藏在辅助函数中；
- 参数化测试生成八个 Pattern；
- 循环批量执行多个 Pattern；
- 用一个布尔参数同时表达多个不同输入图；
- 只返回“成功/失败”而隐藏图结构的验证接口。

上述限制会带来少量重复代码，但每个测试的输入图、执行过程和断言均可在单个函数内直接阅读。

## 10. 正例通用断言

六种普通 Pattern 正例至少检查：

1. Pass 返回 `SUCCESS`；
2. 原 Add/BiasAdd 节点已经删除；
3. 目标 Conv 类型与原 Conv 一致；
4. 目标 Conv input0 仍来自原 x；
5. 目标 Conv input1 仍来自原 filter；
6. 目标 Conv input2 来自原 bias；
7. 目标 Conv 的 `matmul_has_bias` 为 true；
8. 原 Tail 下游消费者已经改接到目标 Conv；
9. Tail 原为图输出时，目标 Conv 成为对应图输出；
10. 本测试显式设置的卷积属性仍然存在且值不变。

不得只用“Tail 数量为 0”判定融合正确。

## 11. R single 断言

P-06 至少检查：

1. Pass 返回 `SUCCESS`；
2. Add 删除；
3. 原仅服务于 Add 的 Reshape 不再作为旁路保留；
4. Conv3D input0 和 input1 来源保持；
5. bias 来源直接连接到目标 Conv3D input2；
6. `matmul_has_bias=true`；
7. Add 原下游或图输出由目标 Conv3D 承接；
8. shape 来源不存在被误接到目标 Conv bias 端口的情况。

## 12. R double 断言

P-07 至少检查：

1. Pass 返回 `SUCCESS`；
2. Add 删除；
3. 目标 Conv3D 存在且 input2 来自原 bias 来源；
4. 等价 Reshape 仍然存在；
5. 等价 Reshape input0 来自原 bias；
6. 等价 Reshape input1 来自原 shape；
7. Reshape 的外部消费者仍从等价 Reshape 获取输入；
8. Add 原下游或图输出改由目标 Conv3D 承接；
9. bias、shape 的其他共享消费者没有被删除或改接错误。

## 13. 反例通用断言

L-03、L-04、L-05、L-06 和 L-08 至少检查：

1. Pass 返回 `GRAPH_NOT_CHANGED`；
2. Add/BiasAdd 仍然存在；
3. 原 Conv 仍然存在；
4. Conv input2 的连接状态与执行前一致；
5. Tail input0 和 input1 的来源与执行前一致；
6. `matmul_has_bias` 没有被错误设置为 true；
7. 原下游消费者或图输出没有被改接；
8. 不存在已经创建但未正确接入的目标 Conv 或 Reshape。

反例应在执行 Pass 前保存本用例需要比较的节点名称、类型和端口来源，并在执行后使用框架接口重新读取和比较。不得依赖隐藏全部细节的自定义快照接口。

## 14. 单个测试的推荐代码结构

每个测试按以下顺序组织，并使用中文分块注释：

```text
1. 准备平台状态和 TensorDesc
2. 使用框架接口创建输入节点
3. 创建 Conv、Tail 或 Reshape
4. 按固定端口连接数据边
5. 保存执行前需要比较的节点和端口来源
6. 构建图并执行 Pass
7. 检查 Pass 返回状态
8. 检查节点是否删除或保留
9. 检查目标 Conv input0/input1/input2
10. 检查下游消费者、图输出和 R 旁路
11. 清理平台状态
```

所有关键断言都写在对应测试内，使审阅者不需要跳转到辅助函数才能理解预期结果。

## 15. 串行实施顺序

### 阶段 A：冻结原测试

1. 记录现有测试文件行数 `N`；
2. 记录现有文件前 `N` 行的 SHA-256；
3. 记录当前 BiasAdd-Conv 定向测试结果；
4. 确认后续只允许从第 `N+1` 行开始追加内容。

### 阶段 B：迁移旧 UT

严格按 L-01 至 L-08 串行实施：

1. 在固定追加区块中加入当前测试，不进入或修改既有代码区域；
2. 对照旧 UT 写出相同的关键输入图；
3. 直接使用新框架接口构图；
4. 加入比旧 UT 更完整的目标图或原图保持断言；
5. 单独编译并运行当前测试；
6. 当前测试通过后再进入下一个测试。

### 阶段 C：补齐 Pattern 正例

严格按 P-01 至 P-07 串行实施：

1. 在同一固定追加区块中继续追加，不修改 L-01 至 L-08 和既有代码；
2. 每个测试只对应一个未覆盖 Pattern；
3. 使用能合法进入对应 T/C/R 模式的最小输入图；
4. 检查融合后目标结构；
5. 单独运行并记录结果；
6. 不在同一测试内批量验证多个 Pattern。

### 阶段 D：统一验证

按以下顺序执行：

1. 15 个新增 acceptance 测试；
2. 原 BiasAdd-Conv UT；
3. `nn_op_graph_ut_cases_obj` 独立编译；
4. 完整 `nn_op_graph_ut`；
5. 使用实施前记录的 `N`，再次计算文件前 `N` 行 SHA-256；
6. 确认所有新增内容均位于第 `N+1` 行及其后；
7. 记录与本 Pass 无关的失败，不用修改本测试期望来规避无关失败。

## 16. 暂停条件

实施过程中遇到以下情况必须暂停，不直接修改生产代码或现有 UT：

1. 复刻旧 UT 后，新 Pass 结果与旧 UT 明确结果相反；
2. 当前 Pattern 数量或输入结构与本方案列出的八种不一致；
3. 直接使用框架接口无法构造旧 UT 的关键输入图；
4. R single/double 无法保持方案规定的目标外部结构；
5. 新增测试必须依赖复杂自定义图工厂才能完成；
6. 新测试必须修改既有测试、既有辅助函数、既有 fixture 或 CMake 才能完成；
7. 为使测试通过，需要增加旧代码不存在的融合或拒绝条件；
8. 测试暴露生产代码差异，但旧代码证据不足以决定正确行为。

暂停报告至少包含：

```text
测试编号：
最小输入图：
旧 UT 或旧代码结果：
当前实现结果：
期望目标图：
阻塞原因：
建议处理：
```

## 17. 完成条件

只有以下条件全部满足，才认为精简验收测试建设完成：

- 新增测试总数为 15，未超过 20；
- 八个 Pattern 均有独立正例；
- 旧 UT 的八类独立行为均已迁移；
- T/C/R/P 四类路径均有正例；
- 所有正例都检查融合后目标图；
- 所有反例都检查关键原图结构保持；
- 新测试未使用现有自定义构图和验证辅助函数；
- 所有新增测试均位于固定追加区块中；
- 实施前原文件前 `N` 行的 SHA-256 与实施后相同；
- 第 `N+1` 行之前没有插入、删除或改写内容；
- 原 BiasAdd-Conv UT 没有因新增测试而减少或改写；
- 新增测试编译通过并全部执行通过；
- 完整 UT 中的无关失败已单独记录。
