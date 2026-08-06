# BiasAdd-Conv 融合的非 AI、可重复图结构验证操作手册

> 基于当前 CANNLab、CANN 9.0.0、GE 图 API 与 GoogleTest  
> 适用读者：只具备 Linux 终端和基础 C++ 语法知识的初学者  
> 日期：2026 年 8 月 1 日



## 文档说明

本文是一份面向初学者的操作手册。读者只需要会使用 Linux 终端，并理解最基本的 C++ 函数、变量和条件判断，就可以在当前 CANNLab 中验证 BiasAdd-Conv 融合前后的图结构。

整个验证过程不需要下载新工具，也不需要 AI 判断结果。预期结构由人工审阅后写成固定断言；运行时由 GoogleTest、CANN GE 图接口、进程退出码和 XML 报告机械地给出通过或失败。本文同时说明这种方法能证明什么、不能证明什么，以及如何把验证结果交给第三方复核。


## 本文要解决的问题


我们需要回答三个问题：

1. 对一个给定输入图，BiasAdd-Conv 融合 Pass 是否执行了融合？
1. 如果执行了融合，融合后的节点、数据边、端口、控制边和图输出是否符合预期？
1. 如果没有执行融合，原图是否完全没有被部分修改？


本文的目标是把以上判断变成一个普通程序可以执行的规则：

```text
固定测试输入图
       |
       v
运行 BiasAddConvFusionPass
       |
       v
用 GE 图 API 读取实际结果
       |
       v
执行已经冻结的结构断言
       |
       v
退出码与 XML：PASS 或 FAIL
```


> **规则：非 AI 判定的准确含义**
>
> “不依赖 AI”不等于“没有任何人定义预期”。任何验证都必须先回答“正确结果应该是什么”。本方案的做法是：由开发者、导师或第三方先人工审阅并冻结预期图结构；之后每次运行都只由固定程序判断，不再由 AI 或人工临场解释日志。


## 本文的使用范围


### 本文负责的内容


本文负责：

- 在当前 CANNLab 中确认验证环境；
- 构建或使用现有 GoogleTest 测试程序；
- 运行单个测试或全部 BiasAdd-Conv 测试；
- 通过 CANN GE 图 API 检查节点、端口和边；
- 对拒绝融合的图比较融合前后快照；
- 生成 XML、命令日志和可选图 Dump；
- 形成第三方可以重复执行的证据包。


### 本文不负责的内容


本文不负责：

- 修改 BiasAdd-Conv 的功能需求；
- 判断旧 Pass 应该支持哪些新场景；
- 根据当前实现反向创造测试预期；
- 证明融合前后浮点计算结果完全相同；
- 证明所有真实网络都已被测试覆盖。


结构验证可以证明“图被改成了预期结构”，但不能独自证明“所有数值都完全等价”。如果需要数值证明，应另行增加输入数据运行和数值比较。CANN 中的 `msaccucmp/operator_cmp` 可以作为数值验证工具，但它不替代本文的图结构断言。

## 初学者需要理解的五个概念


### 节点


节点表示一个算子，例如 `Conv2D`、`BiasAdd`、`Add`、`Reshape` 或 `NetOutput`。

可以把节点理解为一个函数：它接收若干输入，产生若干输出。

### 数据边


数据边表示一个节点的输出被另一个节点作为输入使用。例如：

```text
Conv2D.output0  ------>  BiasAdd.input0
```


这里的 `output0` 和 `input0` 是端口编号。

### 控制边


控制边不传递 Tensor 数据，只表达执行先后关系。结构验证不能只检查数据边；如果测试场景包含控制边，还要确认控制边没有丢失、悬空或错误连接。

### 图输出


图输出表示整张计算图对外提供的结果。在 GE 测试图中，它通常表现为一个 `NetOutput` 节点。融合后，即使中间的 `BiasAdd` 或 `Add` 被删除，原来的图输出仍必须得到相同逻辑结果。

### 测试预言机


“预言机”不是 AI，而是一组明确规则。例如：

```text
成功融合时：
1. BiasAdd 节点不存在；
2. bias 节点连接到 Conv 的 input2；
3. Conv 的 input0 和 input1 来源不变；
4. 原 BiasAdd 的下游改为使用 Conv.output0。

拒绝融合时：
1. Pass 返回 GRAPH_NOT_CHANGED；
2. 融合前图快照与融合后图快照完全相同。
```


这些规则被写进 C++ 测试后，程序只进行机械比较。

## 当前 CANNLab 已经具备的条件


当前环境使用以下路径：

| 项目 | 当前路径 |
| --- | --- |
| ops-nn 仓库 | `/mnt/workspace/gitCode/yan_sui/ops-nn` |
| CANN 安装目录 | `/home/developer/Ascend/cann-9.0.0` |
| BiasAdd-Conv Pass | `conv/conv2d_v2/op_graph/fusion_pass/biasadd_conv_fusion_pass.cpp` |
| BiasAdd-Conv UT | `conv/conv2d_v2/tests/ut/op_graph/test_biasadd_conv_fusion_pass.cpp` |
| UT 可执行文件 | `build/tests/ut/op_graph/nn_op_graph_ut` |


当前测试源码已经包含以下辅助函数：

- `CaptureGraphSnapshot`：读取整图快照；
- `EqualGraphSnapshot`：比较两个整图快照；
- `ExpectGraphUnchanged`：断言拒绝融合后原图不变；
- `ExpectFusionTargetGraph`：断言目标 Conv 至少具有可读的 input0、input1、input2，input2 描述非空，并且 `matmul_has_bias=true`。


> **注意：已有测试不自动等于最终验收标准**
>
> 已有 UT 证明当前环境具备机器验证能力，但只有当每个测试的预期都经过旧代码或正式需求的独立审阅后，整套 UT 才能作为最终第三方验收标准。测试程序不能从当前生产 Pass 自动推导“正确答案”。


## 完整验证流程概览


推荐把验证分成七个操作步骤：

1. 冻结测试用例和预期结构；
1. 确认当前 CANNLab 文件齐全；
1. 构建验证程序；
1. 设置测试运行所需的动态库路径；
1. 列出测试并确认过滤器名称；
1. 运行单个测试，确认环境正确；
1. 运行全部目标测试并生成 XML、命令日志和退出码证据。


完成七个操作步骤后，再按后文说明保存环境版本和文件哈希，形成第三方证据包。

## 步骤一：冻结预期结果


### 为什么必须先冻结


假设生产代码和测试预期一起修改，那么测试总能被改到“通过”，但这不能证明生产代码正确。因此，必须先固定一张由人审阅的用例表。

每个用例至少记录：

| 字段 | 含义 |
| --- | --- |
| 用例编号 | 稳定编号，例如 `C-POS-001` |
| 最小输入图 | 输入有哪些节点、边和端口 |
| 预期决定 | `FUSED` 或 `NOT_FUSED` |
| 目标结构 | 成功融合后的节点、边、端口和图输出 |
| 依据 | 旧代码分支编号或已经批准的需求条款 |
| 测试名 | 对应的 GoogleTest 名称 |
| 审阅人和日期 | 谁确认了该预期，以及确认时间 |


### 冻结规则


> **规则：预期结果的变更规则**
>
> 生产代码修改不能顺便修改测试预期。若测试预期确实错误，应先提交独立证据，由导师或第三方批准后再单独修改预期。这样可以防止测试跟着错误实现一起移动。


## 步骤二：确认当前环境，不下载任何内容


打开终端，执行以下命令：

```bash
repoRoot=/mnt/workspace/gitCode/yan_sui/ops-nn
cannRoot=/home/developer/Ascend/cann-9.0.0

test -d "$repoRoot" && echo "[OK] ops-nn repository exists"
test -d "$cannRoot" && echo "[OK] CANN directory exists"
test -f "$cannRoot/include/graph/graph.h" && echo "[OK] GE graph API exists"
test -x "$cannRoot/bin/atc" && echo "[OK] ATC exists"
test -f "$repoRoot/conv/conv2d_v2/tests/ut/op_graph/test_biasadd_conv_fusion_pass.cpp" \
  && echo "[OK] BiasAdd-Conv UT source exists"
test -x "$repoRoot/build/tests/ut/op_graph/nn_op_graph_ut" \
  && echo "[OK] UT binary exists"
```


如果最后一项没有输出 `[OK]`，表示测试程序还没有构建。此时继续执行下一节的构建步骤。

> **必须停止：发现下载行为时应停止**
>
> 本文的前提是当前 CANNLab 已经包含 CANN 和仓库依赖。如果构建命令开始从互联网下载第三方依赖，应立即停止，并先确认当前构建缓存或依赖目录是否完整。不要为了完成本验证临时下载来源不明的工具。


## 步骤三：构建验证程序


### 设置 CANN 环境


```bash
repoRoot=/mnt/workspace/gitCode/yan_sui/ops-nn
cannRoot=/home/developer/Ascend/cann-9.0.0

source "$cannRoot/set_env.sh"
cd "$repoRoot"
```


`source` 的作用是把 CANN 的程序和动态库路径加入当前终端环境。该操作只影响当前终端，不会修改生产代码。

### 构建目标


```bash
cmake --build "$repoRoot/build" --target nn_op_graph_ut -j2
```


命令含义如下：

- `cmake --build`：使用已经生成的构建目录；
- `--target nn_op_graph_ut`：只构建图融合 UT 目标；
- `-j2`：最多使用两个并行编译任务，降低资源压力。


如果当前代码没有变化，构建可能很快结束。为了保证测试确实被执行，后文仍会显式运行测试二进制，而不是仅根据构建日志判断。

## 步骤四：设置测试运行所需的动态库路径


Linux 程序启动时需要找到它依赖的动态库。当前测试还依赖 ops-nn 构建目录中的 UT 库，因此只执行 CANN 的 `set_env.sh` 可能不够。

执行：

```bash
repoRoot=/mnt/workspace/gitCode/yan_sui/ops-nn
cannRoot=/home/developer/Ascend/cann-9.0.0

export LD_LIBRARY_PATH="$repoRoot/build/tests/ut/op_host:\
$repoRoot/build/es_packages_math/lib64:\
$repoRoot/build/es_packages/lib64:\
$cannRoot/lib64:\
$cannRoot/aarch64-linux/lib64:\
${LD_LIBRARY_PATH}"

validatorBin="$repoRoot/build/tests/ut/op_graph/nn_op_graph_ut"
```


如果没有这一步，常见报错是：

```text
error while loading shared libraries: libophost_nn_ut.so:
cannot open shared object file: No such file or directory
```


这个报错表示“程序找不到库”，不表示融合逻辑错误。

## 步骤五：列出测试，确认过滤器名称


执行：

```bash
"$validatorBin" --gtest_list_tests \
  | sed -n '/BiasaddConvFusionPassTest\./,/^[^ ]/p'
```


你应该看到类似：

```text
BiasaddConvFusionPassTest.
  conv2dBiasAddConstSuccess
  conv2dAddVariableFail
  conv2dBiasAddDataFixpipeSuccess
  ...
```


完整测试名由“测试套件名”和“用例名”组成：

```text
BiasaddConvFusionPassTest.conv2dBiasAddConstSuccess
```


## 步骤六：先运行一个最小正例


执行：

```bash
"$validatorBin" \
  --gtest_filter=BiasaddConvFusionPassTest.conv2dBiasAddConstSuccess \
  --gtest_color=no

testStatus=$?
echo "test exit code: $testStatus"
```


`$?` 表示上一条命令的退出码。必须在测试命令之后立即保存，因为再执行其他命令会覆盖它。

正确结果示例：

```text
[ RUN      ] BiasaddConvFusionPassTest.conv2dBiasAddConstSuccess
[       OK ] BiasaddConvFusionPassTest.conv2dBiasAddConstSuccess
[  PASSED  ] 1 test.
test exit code: 0
```


判断规则：

- 退出码为 0：本次选中的全部断言通过；
- 退出码非 0：至少一个断言失败，或者测试程序异常退出。


> **注意：关于 DrvMngGetConsoleLogLevel failed**
>
> 当前 CANNLab 运行 UT 时可能先打印 `DrvMngGetConsoleLogLevel failed. (ret=4)`。已验证该提示可以和 UT 正常通过同时出现。不要仅凭这行提示判定融合失败；最终以 GoogleTest 断言、退出码和 XML 为准。如果测试本身崩溃或退出码非 0，则仍应按失败处理。


## 步骤七：运行全部 BiasAdd-Conv 用例并生成证据


下面的命令会同时保存终端日志和 XML。只有在 `BiasaddConvFusionPassTest.*` 中的用例都已经完成预期审阅时，才把整个测试套件作为正式验收集；否则应把过滤器替换成经过批准的精确测试名列表。

```bash
resultDir=/tmp/biasadd_graph_verification
mkdir -p "$resultDir"

"$validatorBin" \
  --gtest_filter='BiasaddConvFusionPassTest.*' \
  --gtest_color=no \
  --gtest_output="xml:$resultDir/result.xml" \
  2>&1 | tee "$resultDir/run.log"

testStatus=${PIPESTATUS[0]}
echo "$testStatus" | tee "$resultDir/exit_code.txt"
```


这里不能直接使用 `$?`，因为命令通过管道交给了 `tee`。`PIPESTATUS[0]` 保存管道中第一个程序，也就是测试程序的退出码。

结果目录应包含：

```text
/tmp/biasadd_graph_verification/
  result.xml
  run.log
  exit_code.txt
```


### 读取结果


```bash
cat "$resultDir/exit_code.txt"
grep -nE '<testsuites|<testsuite|<testcase|<failure' "$resultDir/result.xml"
tail -n 30 "$resultDir/run.log"
```


正式判定必须同时满足：

1. `exit_code.txt` 为 0；
1. XML 中没有 `<failure` 元素，并且 `failures="0"`；
1. 测试数量与冻结清单一致；
1. 没有用错误的过滤器导致“0 tests”运行。


## 程序如何检查融合结果


### 成功融合的公共结构


对普通 T/C/P 场景，结构目标可以简化为：

```text
x --------> Conv.input0
filter ---> Conv.input1
bias -----> Conv.input2
               |
               v
       原 Tail 的下游或图输出

Tail（BiasAdd/Add）已删除
```


一个简化的 C++ 断言形式如下：

```cpp
Status status = pass.Run(graph, passContext);
ASSERT_EQ(status, SUCCESS);

// 公共辅助函数只检查最低公共条件：
// 1. 找到支持的 Conv；
// 2. input0/input1/input2 均有来源；
// 3. matmul_has_bias 为 true；
// 4. input2 的 TensorDesc 可读且 shape 非空。
ExpectFusionTargetGraph(graph);

// 下列内容必须由本用例继续明确检查：
// 1. input0/input1/input2 是不是来自预期的 x/filter/bias；
// 2. BiasAdd 或 Add 是否已经删除；
// 3. 原 Tail 下游和 NetOutput 是否已改接到目标 Conv；
// 4. 控制边和共享消费者是否保持。
```


GoogleTest 的常用断言：

- `EXPECT_EQ(a,b)`：记录失败，但继续执行当前测试；
- `ASSERT_EQ(a,b)`：失败后立即停止当前测试；
- `EXPECT_TRUE(x)`：要求条件 `x` 为真；
- `ASSERT_NE(a,b)`：要求两个值不同。


### 拒绝融合时必须比较整图


只检查返回值是不够的。错误实现可能先删除一条边，然后才返回“不融合”。因此应在运行 Pass 前保存快照：

```cpp
const GraphSnapshot before = CaptureGraphSnapshot(graph);

Status status = pass.Run(graph, passContext);
ASSERT_EQ(status, GRAPH_NOT_CHANGED);

ExpectGraphUnchanged(before, graph);
```


`ExpectGraphUnchanged` 会再次读取图并比较：

- 节点名称和类型；
- 输入边及其端口；
- 输出消费者；
- 控制输入和控制输出；
- 输入输出 TensorDesc；
- 关键属性；
- 图输出。


### R single 场景


R single 表示 Reshape 的数据输出只被 Add 使用，并且不是需要单独保留的图输出。成功融合后应检查：

- Add 被删除；
- Reshape.input0 的 bias 来源连接到 Conv3D.input2；
- Add 原下游和图输出由 Conv3D 承接；
- 不存在需要保留却被删除的 Reshape 外部消费者。


### R double 场景


R double 表示 Reshape.output0 除 Add 外还有消费者，或者 Reshape.output0 本身是图输出。此时替换结果需要同时保留融合主路径和 Reshape 旁路：

```text
bias ------> 等价 Reshape.input0 ------> 旁路消费者或图输出
  |                    ^
  |                    |
  |               shape -> input1
  |
  +--------> Conv3D.input2 ------> 原 Add 下游或图输出

Add 已删除；等价 Reshape 保留 bias 与 shape 两个输入。
```


R double 至少要检查：

- 替换图的两个输出顺序和 Pattern 边界输出顺序一致；
- 第一个输出承接原 Add.output0；
- 第二个输出承接原 Reshape.output0；
- 等价 Reshape 同时拥有 bias 和 shape 两个输入；
- 原 Reshape 的其他消费者和图输出没有丢失。


## 如何新增一个正例测试


本节给出一个从“打开文件”到“看到测试通过”的完整例子。示例选择最容易理解的 `Conv2D + BiasAdd + Const bias`。掌握这个例子后，再按照末尾的替换表改成其他 Pattern。

### 0. 先确定本次要修改的文件和插入位置

本任务只修改下面这个测试源文件：

```text
/mnt/workspace/gitCode/yan_sui/ops-nn/conv/conv2d_v2/tests/ut/op_graph/test_biasadd_conv_fusion_pass.cpp
```

生产 Pass、头文件和 CMake 都不是本步骤的修改对象。测试不能通过修改被测对象来制造通过结果。

先在终端定位测试夹具和现有测试：

```bash
repoRoot=/mnt/workspace/gitCode/yan_sui/ops-nn
testFile="$repoRoot/conv/conv2d_v2/tests/ut/op_graph/test_biasadd_conv_fusion_pass.cpp"

test -f "$testFile" && echo "[OK] test source exists"
grep -nE '^class BiasaddConvFusionPassTest|^TEST_F\(BiasaddConvFusionPassTest,' "$testFile"
```

当前文件依次包含头文件、辅助函数、`BiasaddConvFusionPassTest` 测试夹具和已有 `TEST_F`。新测试必须位于文件最外层，并放在某个已有 `TEST_F` 的完整函数结束之后。不要粘贴到另一个函数的大括号内部。

推荐位置：普通 Pattern 正例放在已有 `conv2dBiasAddConstSuccess`、`conv2dAddConstSuccess` 等普通正例附近；R 正例放在已有 `p0RMode...` 测试附近。使用测试名搜索位置，不依赖容易变化的行号。

### 1. 检查测试名是否重复

```bash
grep -nF 'TEST_F(BiasaddConvFusionPassTest, exampleConv2dBiasAddConstSuccess)' "$testFile"
```

没有输出才可以使用该名称。如果已经有输出，应换一个唯一名称，不能再次定义同名 `TEST_F`。

### 2. 逐行录入测试代码并立即理解

下面的代码仍然可以整体复制，但每一行代码后面都紧跟一条 `// 理解：` 注释。阅读时先看代码行，再看紧随其后的解释；实际粘贴到测试文件时，可以保留这些注释，也可以删除注释。代码必须粘贴到一个已有测试函数的 `}` 后面。

```cpp
TEST_F(BiasaddConvFusionPassTest, exampleConv2dBiasAddConstSuccess) // [L01]
// 理解：声明一个 GoogleTest 用例，并为它设置唯一名称。
{ // [L02]
// 理解：开始测试函数，后续构图和断言都属于这个函数。
    SetUpFixpipePlatform(); // [L03]
    // 理解：准备可被 Pass 查询到的平台信息；这不是说 Const 路径依赖 FixPipe。

    const std::vector<int64_t> dimsX{1, 56, 56, 64}; // [L04]
    // 理解：定义输入 x 的 NHWC 形状，供后面的 TensorDesc 使用。
    const std::vector<int64_t> dimsFilter{64, 1, 1, 64}; // [L05]
    // 理解：定义卷积核形状，供 filter Const 和 Conv.input1 使用。
    const std::vector<int64_t> dimsBias{64}; // [L06]
    // 理解：定义一维 bias；长度 64 对应输出通道数 64。
    const std::vector<int64_t> dimsOut{1, 28, 28, 64}; // [L07]
    // 理解：定义 Conv 和 BiasAdd 输出的形状。

    auto graphBuilder = es::EsGraphBuilder("example_conv2d_biasadd_const"); // [L08]
    // 理解：创建一张空的测试图，后续节点都会加入这张图。
    auto x = graphBuilder.CreateInput(0, "x", DT_FLOAT, FORMAT_NHWC, dimsX); // [L09]
    // 理解：创建图外输入 x，它最终连接目标 Conv.input0。
    auto filter = BuildConstNodeWithValue( // [L10]
    // 理解：开始创建带真实数据的 filter Const；调用被拆成多行。
        graphBuilder, "filter", dimsFilter, FORMAT_NHWC, DT_FLOAT); // [L11]
        // 理解：指定 filter 的名称、形状、format 和 dtype。
    auto bias = BuildConstNodeWithValue( // [L12]
    // 理解：开始创建带真实数据的 bias Const。
        graphBuilder, "bias_const", dimsBias, FORMAT_NHWC, DT_FLOAT); // [L13]
        // 理解：指定 bias 名称和描述，名称稍后用于确认 input2 来源。

    auto convOutput = BuildConvNode( // [L14]
    // 理解：开始创建待融合的原始 Conv。
        graphBuilder, "conv", "Conv2D", x, filter, // [L15]
        // 理解：指定 Conv 类型，并让 x、filter 分别成为 input0、input1。
        {1, 2, 2, 1}, {1, 1, 1, 1}, "NHWC"); // [L16]
        // 理解：指定 strides、pads 和 data format；此处不连接 Conv bias。
    SetOutputDesc(*convOutput.GetProducer(), 0, dimsOut, FORMAT_NHWC, DT_FLOAT); // [L17]
    // 理解：设置 Conv.output0 的 TensorDesc，使 Pattern 能读取完整描述。

    auto biasaddOutput = BuildBiasAddNode( // [L18]
    // 理解：开始创建要被融合删除的 BiasAdd。
        graphBuilder, "biasadd", convOutput, bias); // [L19]
        // 理解：按固定顺序连接 Conv 输出到 BiasAdd.input0、bias 到 BiasAdd.input1。
    SetOutputDesc(*biasaddOutput.GetProducer(), 0, dimsOut, FORMAT_NHWC, DT_FLOAT); // [L20]
    // 理解：设置 BiasAdd.output0 的 TensorDesc。

    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset({biasaddOutput}); // [L21]
    // 理解：完成图构造，并把 BiasAdd.output0 设为融合前的图输出。
    ASSERT_NE(graph, nullptr); // [L22]
    // 理解：构图失败时立即停止，避免继续访问空图。
    RunPass(graph, SUCCESS); // [L23]
    // 理解：运行 Pass，并要求这个正例成功融合。

    EXPECT_EQ(CountNodes(graph, "BiasAdd"), 0); // [L24]
    // 理解：要求融合后原 BiasAdd 已被删除。
    EXPECT_EQ(CountNodes(graph, "Conv2D"), 1); // [L25]
    // 理解：要求融合后存在且只存在一个目标 Conv2D。

    GNode fusedConv; // [L26]
    // 理解：声明变量，用来保存找到的目标 Conv。
    ASSERT_TRUE(FindFirstNodeByType(graph, "Conv2D", fusedConv)); // [L27]
    // 理解：按类型找到目标 Conv；找不到时停止后续端口访问。
    const auto xSource = fusedConv.GetInDataNodesAndPortIndexs(0); // [L28]
    // 理解：读取目标 Conv.input0 的来源。
    const auto filterSource = fusedConv.GetInDataNodesAndPortIndexs(1); // [L29]
    // 理解：读取目标 Conv.input1 的来源。
    const auto biasSource = fusedConv.GetInDataNodesAndPortIndexs(2); // [L30]
    // 理解：读取目标 Conv.input2 的来源。
    ASSERT_NE(xSource.first, nullptr); // [L31]
    // 理解：确认融合后 x 没有丢失。
    ASSERT_NE(filterSource.first, nullptr); // [L32]
    // 理解：确认融合后 filter 没有丢失。
    ASSERT_NE(biasSource.first, nullptr); // [L33]
    // 理解：确认 bias 确实连接到目标 Conv.input2。

    AscendString biasName; // [L34]
    // 理解：声明保存 bias 来源名称的变量。
    ASSERT_EQ(biasSource.first->GetName(biasName), GRAPH_SUCCESS); // [L35]
    // 理解：读取 bias 来源节点名称，读取失败就停止测试。
    EXPECT_STREQ(biasName.GetString(), "bias_const"); // [L36]
    // 理解：确认 input2 来源是预期的 bias_const，而不是其他节点。

    bool hasBias = false; // [L37]
    // 理解：声明保存带 bias 语义属性的变量。
    ASSERT_EQ(fusedConv.GetAttr("matmul_has_bias", hasBias), GRAPH_SUCCESS); // [L38]
    // 理解：读取目标 Conv 的 matmul_has_bias 属性。
    EXPECT_TRUE(hasBias); // [L39]
    // 理解：确认目标 Conv 已开启带 bias 语义。

    ClearPlatform(); // [L40]
    // 理解：清理本测试设置的平台状态，避免影响后续用例。
} // [L41]
// 理解：结束测试函数；到这里一个完整正例才算写完。
```

### 3. 补充：为什么每一行都必须保留

上一节已经在每行代码后给出即时理解。本节表格只补充“为什么必须保留”的验收角度，避免把代码作用和验收必要性混在同一句话中。

| 标记 | 代码作用 | 为什么必须有 |
| --- | --- | --- |
| L01 | 使用 `TEST_F` 声明测试套件和唯一用例名 | 测试程序靠完整名称筛选用例 |
| L02 | 写出测试函数开始的大括号 | 后续构图和断言都属于这个测试函数 |
| L03 | 准备平台信息 | 让 Pass 的平台查询成功；不是新增业务条件 |
| L04 | 定义输入 x 的 NHWC 形状 `{1,56,56,64}` | `CreateInput` 需要用它建立 x 的 TensorDesc |
| L05 | 定义 filter 形状 `{64,1,1,64}` | filter Const 和 Conv.input1 需要该描述 |
| L06 | 定义一维 bias 形状 `{64}` | bias 长度 64 对应输出通道数 64 |
| L07 | 定义 Conv 和 BiasAdd 输出形状 | 两个输出描述保持一致，减少无关变量 |
| L08 | 创建空图构造器 | 后续节点都会进入这张图 |
| L09 | 创建外部输入 x | x 最终连接 Conv.input0 |
| L10 | 开始调用 `BuildConstNodeWithValue` 创建 filter | 调用被拆成两行，便于阅读参数 |
| L11 | 传入 builder、名称、形状、format 和 dtype | 创建名为 `filter` 的 fp32 Const |
| L12 | 开始创建 bias Const | bias 也必须有真实 payload |
| L13 | 传入 bias 的名称和描述 | 名称 `bias_const` 会在融合后来源断言中使用 |
| L14 | 开始调用 `BuildConvNode` | 创建要被融合的原始 Conv |
| L15 | 传入 builder、节点名、类型、x 和 filter | 这行确定 Conv 类型及 input0/input1 来源 |
| L16 | 传入 strides、pads 和 data format | 这些是 Conv 构造所需属性；这里没有连接 input2 |
| L17 | 设置 Conv.output0 的 TensorDesc | 让 Pattern 和结构检查能读取输出描述 |
| L18 | 开始创建 BiasAdd | 这是融合前需要被删除的 Tail |
| L19 | 传入 Conv 输出和 bias | 第三个参数进入 input0，第四个进入 input1 |
| L20 | 设置 BiasAdd.output0 的 TensorDesc | 图输出和目标描述需要明确来源 |
| L21 | 完成图构造，并把 BiasAdd.output0 设为图输出 | 融合前外部观察的是 BiasAdd 的结果 |
| L22 | 检查图不为空 | 构图失败时立即停止，避免空指针 |
| L23 | 运行 Pass 并要求 `SUCCESS` | 这是必须融合的正例 |
| L24 | 要求融合后 `BiasAdd` 数量为 0 | 证明原 Tail 已被删除 |
| L25 | 要求融合后 `Conv2D` 数量为 1 | 证明目标 Conv 没有丢失或重复 |
| L26 | 声明用于保存目标 Conv 的 `GNode` 变量 | 下一行会把找到的节点写入它 |
| L27 | 按类型找到目标 Conv2D | 找不到时立即停止后续端口访问 |
| L28 | 读取目标 Conv.input0 的来源 | 用来证明 x 输入仍然存在 |
| L29 | 读取目标 Conv.input1 的来源 | 用来证明 filter 输入仍然存在 |
| L30 | 读取目标 Conv.input2 的来源 | 用来证明 bias 已经进入 Conv |
| L31 | 断言 input0 来源非空 | 避免融合后丢失 x |
| L32 | 断言 input1 来源非空 | 避免融合后丢失 filter |
| L33 | 断言 input2 来源非空 | 只删除 BiasAdd 却没连接 bias 时，本行会失败 |
| L34 | 声明保存 bias 来源名称的字符串对象 | 后续从来源节点读取真实名称 |
| L35 | 读取 input2 来源节点名称 | API 失败时立即停止，避免使用无效名称 |
| L36 | 要求来源名称等于 `bias_const` | 防止 filter、shape 或其他节点误接成 bias |
| L37 | 创建保存 bias 语义属性的布尔变量 | 下一行会读取目标 Conv 属性 |
| L38 | 从目标 Conv 读取 `matmul_has_bias` | 属性不存在时测试失败 |
| L39 | 要求该属性值为真 | 证明目标 Conv 已开启带 bias 语义 |
| L40 | 清理本测试设置的平台状态 | 避免当前用例影响后续用例 |
| L41 | 写出测试函数结束的大括号 | 新测试到这里完整结束 |

### 4. 理解融合前后的图

运行到 L21 时，融合前图是：

```text
x ------------------------------> Conv2D.input0
filter -------------------------> Conv2D.input1
                                   Conv2D.output0 -> BiasAdd.input0
bias_const --------------------------------------> BiasAdd.input1
                                                     BiasAdd.output0 -> 图输出
```

运行 L23 后，L24-L39 验证的是：

```text
x --------------------> 目标 Conv2D.input0
filter ---------------> 目标 Conv2D.input1
bias_const ------------> 目标 Conv2D.input2
                          目标 Conv2D.output0 -> 图输出

BiasAdd 已删除，matmul_has_bias=true。
```

只检查 BiasAdd 消失不能证明融合正确，所以 input2 来源和属性断言不能省略。

### 5. 保存、检查位置并编译

保存测试文件后执行：

```bash
git diff -- "$testFile"
cmake --build "$repoRoot/build" --target nn_op_graph_ut -j2
```

先从 `git diff` 确认新测试位于另一个 `TEST_F` 的结束大括号之后，且没有修改生产 Pass。构建命令只重新生成 `nn_op_graph_ut`，不会自动运行测试。

编译失败时优先检查：

- 是否漏复制了 `{`、`}`、`;`；
- 是否把新测试粘贴到了另一个函数内部；
- 测试名是否重复；
- `BuildConvNode`、`BuildBiasAddNode` 等已有辅助函数是否拼写正确。

不要因为测试代码的语法错误去修改生产 Pass。

### 6. 只运行新增测试

```bash
validatorBin="$repoRoot/build/tests/ut/op_graph/nn_op_graph_ut"
"$validatorBin" \
  --gtest_filter=BiasaddConvFusionPassTest.exampleConv2dBiasAddConstSuccess \
  --gtest_color=no
```

通过时应看到：

```text
[ RUN      ] BiasaddConvFusionPassTest.exampleConv2dBiasAddConstSuccess
[       OK ] BiasaddConvFusionPassTest.exampleConv2dBiasAddConstSuccess
[  PASSED  ] 1 test.
```

如果显示 `0 tests`，执行：

```bash
"$validatorBin" --gtest_list_tests | grep -F 'exampleConv2dBiasAddConstSuccess'
```

没有输出表示新测试没有进入当前二进制，通常是测试名写错或修改后没有重新构建。

### 7. 改成其他七种 Pattern 时只改变必要部分

| Pattern | 要替换的代码 | 必须保持的结构 |
| --- | --- | --- |
| `Conv2D + Add` | 使用 `BuildAddNode`，Tail 计数类型改为 `Add` | Conv.output0 -> Add.input0，bias -> Add.input1 |
| `Conv2D + BiasAdd` | 保持本例的 `BuildBiasAddNode` | bias 必须进入 BiasAdd.input1 |
| `DepthwiseConv2D + Add` | Conv 类型改为 `"DepthwiseConv2D"`，形状采用现有 Depthwise 正例，使用 `BuildAddNode` | 不同时改 bias 来源 |
| `DepthwiseConv2D + BiasAdd` | 使用现有 Depthwise 形状和 `BuildBiasAddNode` | 不交换 Tail 输入 |
| 普通 `Conv3D + Add` | 使用五维形状、`FORMAT_ND`/`NCDHW` 和 `BuildAddNode` | bias 直接进入 Add.input1，不加入 Reshape |
| `Conv3D + BiasAdd` | 使用五维形状和 `BuildBiasAddNode` | 不加入 Reshape |
| R single | 使用 `BuildReshapeNode(bias, shape)`，再把 Reshape.output0 接入 Add.input1 | Reshape.output0 只有 Add 一个外部消费者 |
| R double | 在 R single 图上增加 Reshape.output0 的旁路消费者或图输出 | 旁路必须保留，替换结果需保留等价 Reshape |

具体八种 Pattern 的测试名、完整结构和运行命令见下一章。一个正例只有在能编译、能被 `--gtest_list_tests` 列出、返回 `SUCCESS`、Tail 删除、目标 Conv.input2 来自预期 bias 且 `matmul_has_bias=true` 时才算完成。


## 八种 Pattern 的融合正例实操

本节把当前 Pass 的八种 Pattern 分别落实为一个独立的融合正例。读完并完成本节后，测试文件中应当存在八个能够单独运行的正例；每个正例只负责证明一种 Pattern 能够匹配、能够通过条件检查，并能产生带 bias 的目标 Conv。

> **本节的修改范围**
>
> 本节只指导修改测试文件 `conv/conv2d_v2/tests/ut/op_graph/test_biasadd_conv_fusion_pass.cpp`。不要为了让正例通过而修改生产 Pass、头文件、CMake 或需求文档。若按本节构造的正例失败，应先保存日志并分析原因，不能直接放宽生产代码的条件。

### 为什么正好是八种 Pattern

生产 Pass 的 Pattern 在以下文件中定义：

```text
conv/conv2d_v2/op_graph/fusion_pass/biasadd_conv_fusion_pass.cpp
```

在这个文件中搜索 `BiasaddConvFusionPass::Patterns`，可以看到它按下面的方式生成 Pattern：

```cpp
for (const auto &convType : kConvTypes) {
    for (const auto &tailType : kTailTypes) {
        patterns.emplace_back(MakeOrdinaryPattern(convType, tailType));
    }
}
patterns.emplace_back(MakeReshapePattern(false));
patterns.emplace_back(MakeReshapePattern(true));
```

这里有三种 Conv：

- `Conv2D`；
- `DepthwiseConv2D`；
- `Conv3D`。

普通路径有两种 Tail：

- `Add`；
- `BiasAdd`。

因此普通 Pattern 数量为：

```text
3 种 Conv × 2 种 Tail = 6 种普通 Pattern
```

R 路径还有两个拓扑 Pattern：

- R single：Reshape 的输出只需要供 Add 使用；
- R double：Reshape 的同一个输出还要供其他消费者或图输出使用。

所以总数为：

```text
6 种普通 Pattern + 2 种 R Pattern = 8 种 Pattern
```

这里的 `single` 和 `double` 指 Pattern 需要向替换区域外提供一个还是两个边界输出，并不是说 Reshape 算子有一个或两个输出端口。Reshape 始终只有一个数据输出 `output0`，但 `output0` 可以被一个或多个下游节点使用。

### 八种 Pattern 总表

| 编号 | Pattern 名称 | 融合前的关键结构 | 专门正例测试名 | 当前操作 |
| --- | --- | --- | --- | --- |
| P-01 | `Conv2D + Add` | `Conv2D.output0 -> Add.input0`，Const bias -> `Add.input1` | `conv2dAddConstSuccess` | 已存在，运行并检查 |
| P-02 | `Conv2D + BiasAdd` | `Conv2D.output0 -> BiasAdd.input0`，Const bias -> `BiasAdd.input1` | `conv2dBiasAddConstSuccess` | 已存在，运行并检查 |
| P-03 | `DepthwiseConv2D + Add` | `DepthwiseConv2D.output0 -> Add.input0`，Const bias -> `Add.input1` | `depthwiseConv2dAddConstSuccess` | 若不存在，按下文新增 |
| P-04 | `DepthwiseConv2D + BiasAdd` | `DepthwiseConv2D.output0 -> BiasAdd.input0`，Const bias -> `BiasAdd.input1` | `depthwiseConv2dBiasAddConstSuccess` | 已存在，运行并检查 |
| P-05 | 普通 `Conv3D + Add` | `Conv3D.output0 -> Add.input0`，Const bias 直接进入 `Add.input1` | `conv3dAddConstSuccess` | 若不存在，按下文新增 |
| P-06 | `Conv3D + BiasAdd` | `Conv3D.output0 -> BiasAdd.input0`，Const bias -> `BiasAdd.input1` | `conv3dBiasAddConstSuccess` | 已存在，运行并检查 |
| P-07 | `Conv3D + Add + Reshape`，R single | `Reshape(bias, shape).output0 -> Add.input1`，无其他 Reshape 输出使用者 | `p0RModeDirectConstBiasDataShapeMustFuse` | 已存在，运行并检查 |
| P-08 | `Conv3D + Add + Reshape`，R double | Reshape 的同一个 `output0` 同时进入 Add 和其他消费者，或本身作为图输出 | `p0RModeReshapeMultiConsumerMustFuse` | 已存在，运行并检查 |

P-05 和 P-07 都包含 `Conv3D + Add`，但它们不是同一种 Pattern：

```text
P-05：Const bias --------------------> Add.input1

P-07：Const bias -> Reshape.input0
       shape      -> Reshape.input1
       Reshape.output0 --------------> Add.input1
```

### 操作前先确认文件和测试名

打开终端，执行：

```bash
repoRoot=/mnt/workspace/gitCode/yan_sui/ops-nn
testFile="$repoRoot/conv/conv2d_v2/tests/ut/op_graph/test_biasadd_conv_fusion_pass.cpp"

test -f "$testFile" && echo "[OK] test source exists"
grep -nE '^TEST_F\(BiasaddConvFusionPassTest,' "$testFile"
```

第一条命令把测试文件的完整路径保存到 `testFile`。第二条命令列出当前全部 BiasAdd-Conv 测试。

在真正粘贴新测试前，先检查两个待补名称是否已经存在：

```bash
grep -nE 'depthwiseConv2dAddConstSuccess|conv3dAddConstSuccess' "$testFile"
```

判断方法：

- 没有任何输出：当前没有这两个专门正例，可以按 P-03 和 P-05 的步骤新增；
- 已经找到测试：不要再次粘贴同名 `TEST_F`，否则编译时会发生测试名重复；先阅读已有测试是否已经完成本节要求的结构断言。

### 初学者先认识测试中会用到的工具

本节的八个正例都在同一个测试文件中使用以下已有工具。它们已经存在，不需要重新实现。

| 名称 | 用途 | 初学者可以怎样理解 |
| --- | --- | --- |
| `TEST_F` | 声明一个 GoogleTest 测试 | 定义一个由测试程序自动调用的函数 |
| `SetUpFixpipePlatform()` | 准备可成功查询的平台信息 | 给 Pass 提供稳定的平台测试环境；这不表示 Const 模式依赖 FixPipe |
| `es::EsGraphBuilder` | 创建一张测试图 | 相当于一张空白的计算图画布 |
| `CreateInput` | 创建图的外部输入 | 创建 x 或 shape 等由图外提供的数据 |
| `BuildConstNodeWithValue` | 创建带真实 payload 的 Const | 创建 filter 或 bias 常量 |
| `BuildConvNode` | 创建 Conv，并连接 x 和 filter | 只建立未带 bias 的原始 Conv |
| `BuildAddNode` | 创建 Add，并按参数顺序连接 input0、input1 | 第一个参数必须是 Conv 输出，第二个是 bias 或 Reshape 输出 |
| `BuildBiasAddNode` | 创建 BiasAdd | 第一个参数是 Conv 输出，第二个参数是 bias |
| `BuildReshapeNode` | 创建双输入 Reshape | `input0=bias`，`input1=shape` |
| `SetOutputDesc` | 设置输出的 shape、format 和 dtype | 告诉图框架这个输出 Tensor 长什么样 |
| `BuildAndReset` | 完成图构造并指定图输出 | 把画好的局部节点变成可运行测试的 Graph |
| `RunPass(graph, SUCCESS)` | 运行被测 Pass，并要求成功融合 | 如果 Pass 没有融合，测试立即失败 |
| `CountNodes` | 按类型统计节点 | 用它证明 Add/BiasAdd 被删除、目标 Conv 仍存在 |
| `FindFirstNodeByType` | 找到融合后的 Conv | 用于继续检查 input2 和属性 |
| `ClearPlatform()` | 清理本测试设置的平台信息 | 避免当前测试影响下一个测试 |

正例统一使用 Const bias，是为了让每个测试只证明 Pattern 本身，不把 Variable、父图 Const 映射或 FixPipe Data 等 bias 分类差异混进 Pattern 覆盖测试。

### 每个普通 Pattern 的共同目标图

P-01 到 P-06 的输入图只改变 Conv 类型和 Tail 类型，基本结构相同：

```text
x ---------------------> Conv.input0
filter ----------------> Conv.input1
                          Conv.output0 ----> Add/BiasAdd.input0
bias Const --------------------------------> Add/BiasAdd.input1
                                             |
                                             v
                                          图输出
```

融合后应变成：

```text
x --------> 目标 Conv.input0
filter ---> 目标 Conv.input1
bias ------>目标 Conv.input2
             目标 Conv.output0 -----------> 原 Tail 的图输出或下游

原 Add/BiasAdd 已删除，目标 Conv 的 matmul_has_bias=true。
```

对每个普通正例，至少检查：

1. `RunPass` 得到 `SUCCESS`；
1. 原 Tail 类型的节点数量变成 0；
1. 对应 Conv 类型仍然只有 1 个；
1. 目标 Conv 的 input2 有来源；
1. input2 的来源仍是测试创建的 `bias_const`；
1. `matmul_has_bias` 为 `true`。

### P-01：Conv2D + Add 正例

在测试文件中定位已有用例：

```bash
grep -nF 'TEST_F(BiasaddConvFusionPassTest, conv2dAddConstSuccess)' "$testFile"
```

该用例的核心输入图是：

```text
Conv2D.output0 -> Add.input0
bias_const      -> Add.input1
```

这里最重要的是输入顺序。`BuildAddNode(graphBuilder, "add", convOutput, bias)` 的第三个参数 `convOutput` 会进入 Add.input0，第四个参数 `bias` 会进入 Add.input1。不要交换这两个参数。

单独运行：

```bash
"$validatorBin" \
  --gtest_filter=BiasaddConvFusionPassTest.conv2dAddConstSuccess \
  --gtest_color=no
```

通过时应看到 `[ OK ]`，并且测试中的结构断言应确认 `Add` 已删除、`Conv2D` 仍存在且具有 input2。

### P-02：Conv2D + BiasAdd 正例

定位已有用例：

```bash
grep -nF 'TEST_F(BiasaddConvFusionPassTest, conv2dBiasAddConstSuccess)' "$testFile"
```

核心输入图是：

```text
Conv2D.output0 -> BiasAdd.input0
bias_const      -> BiasAdd.input1
```

单独运行：

```bash
"$validatorBin" \
  --gtest_filter=BiasaddConvFusionPassTest.conv2dBiasAddConstSuccess \
  --gtest_color=no
```

这个用例除了检查 Tail 删除和 input2，还检查 `strides`、`pads` 等原 Conv 属性是否保留。初学者可以把它作为普通正例中断言最完整的参考模板。

### P-03：DepthwiseConv2D + Add 正例

当前测试文件如果没有 `depthwiseConv2dAddConstSuccess`，请把下面完整代码放在已有 `depthwiseConv2dBiasAddConstSuccess` 附近。放在附近只是为了便于阅读，不会影响程序行为。

```cpp
// Pattern P-03: DepthwiseConv2D + Add with Const bias -> fusion success
TEST_F(BiasaddConvFusionPassTest, depthwiseConv2dAddConstSuccess)
{
    SetUpFixpipePlatform();

    std::vector<int64_t> dimsX{1, 56, 56, 64};
    std::vector<int64_t> dimsFilter{64, 1, 1, 1};
    std::vector<int64_t> dimsBias{64};
    std::vector<int64_t> dimsOut{1, 56, 56, 64};

    auto graphBuilder = es::EsGraphBuilder("depthwise_conv2d_add_const_success");
    auto x = graphBuilder.CreateInput(0, "x", DT_FLOAT, FORMAT_NHWC, dimsX);
    auto filter = BuildConstNodeWithValue(
        graphBuilder, "filter", dimsFilter, FORMAT_NHWC, DT_FLOAT);
    auto bias = BuildConstNodeWithValue(
        graphBuilder, "bias_const", dimsBias, FORMAT_NHWC, DT_FLOAT);

    auto convOutput = BuildConvNode(
        graphBuilder, "depthwise_conv", "DepthwiseConv2D", x, filter,
        {1, 1, 1, 1}, {1, 1, 1, 1}, "NHWC");
    SetOutputDesc(*convOutput.GetProducer(), 0, dimsOut, FORMAT_NHWC, DT_FLOAT);

    auto addOutput = BuildAddNode(graphBuilder, "add", convOutput, bias);
    SetOutputDesc(*addOutput.GetProducer(), 0, dimsOut, FORMAT_NHWC, DT_FLOAT);

    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset({addOutput});
    ASSERT_NE(graph, nullptr);
    RunPass(graph, SUCCESS);

    EXPECT_EQ(CountNodes(graph, "Add"), 0);
    EXPECT_EQ(CountNodes(graph, "DepthwiseConv2D"), 1);

    GNode fusedConv;
    ASSERT_TRUE(FindFirstNodeByType(graph, "DepthwiseConv2D", fusedConv));
    auto biasSource = fusedConv.GetInDataNodesAndPortIndexs(2);
    ASSERT_NE(biasSource.first, nullptr);

    AscendString biasName;
    ASSERT_EQ(biasSource.first->GetName(biasName), GRAPH_SUCCESS);
    EXPECT_STREQ(biasName.GetString(), "bias_const");

    bool hasBias = false;
    ASSERT_EQ(fusedConv.GetAttr("matmul_has_bias", hasBias), GRAPH_SUCCESS);
    EXPECT_TRUE(hasBias);

    ClearPlatform();
}
```

逐段理解：

1. 四个 `dims...` 变量描述输入、卷积核、bias 和输出的形状；bias 长度 64 对应输出通道数 64。
1. `BuildConvNode` 创建一个 input2 尚未连接的 `DepthwiseConv2D`。
1. `BuildAddNode(..., convOutput, bias)` 固定 Conv 在 input0、bias 在 input1。
1. `BuildAndReset({addOutput})` 表示融合前整图输出来自 Add。
1. `RunPass(graph, SUCCESS)` 要求该 Pattern 被成功融合。
1. 最后的断言证明 Add 消失，并且同一个 `bias_const` 成为目标 Conv.input2。

### P-04：DepthwiseConv2D + BiasAdd 正例

定位已有用例：

```bash
grep -nF 'TEST_F(BiasaddConvFusionPassTest, depthwiseConv2dBiasAddConstSuccess)' "$testFile"
```

核心输入图：

```text
DepthwiseConv2D.output0 -> BiasAdd.input0
bias_const               -> BiasAdd.input1
```

单独运行：

```bash
"$validatorBin" \
  --gtest_filter=BiasaddConvFusionPassTest.depthwiseConv2dBiasAddConstSuccess \
  --gtest_color=no
```

它与 P-03 的区别只有 Tail 类型。P-03 使用 `BuildAddNode`，P-04 使用 `BuildBiasAddNode`；不要为了减少代码而让一个测试同时覆盖两种 Tail，否则失败时无法立即判断是哪种 Pattern 出错。

### P-05：普通 Conv3D + Add 正例

这个 Pattern 的 Add.input1 直接连接 bias Const，不经过 Reshape。若当前测试文件没有 `conv3dAddConstSuccess`，请把下面代码放在已有 `conv3dBiasAddConstSuccess` 附近：

```cpp
// Pattern P-05: ordinary Conv3D + Add with direct Const bias -> fusion success
TEST_F(BiasaddConvFusionPassTest, conv3dAddConstSuccess)
{
    SetUpFixpipePlatform();

    std::vector<int64_t> dimsX{4, 16, 64, 64, 64};
    std::vector<int64_t> dimsFilter{4, 16, 1, 1, 1};
    std::vector<int64_t> dimsBias{4};
    std::vector<int64_t> dimsOut{4, 4, 64, 64, 64};

    auto graphBuilder = es::EsGraphBuilder("conv3d_add_const_success");
    auto x = graphBuilder.CreateInput(0, "x", DT_FLOAT, FORMAT_ND, dimsX);
    auto filter = BuildConstNodeWithValue(
        graphBuilder, "filter", dimsFilter, FORMAT_NCDHW, DT_FLOAT);
    auto bias = BuildConstNodeWithValue(
        graphBuilder, "bias_const", dimsBias, FORMAT_ND, DT_FLOAT);

    auto convOutput = BuildConvNode(
        graphBuilder, "conv3d", "Conv3D", x, filter,
        {1, 1, 1, 1, 1}, {0, 0, 0, 0, 0, 0}, "NCDHW");
    SetOutputDesc(*convOutput.GetProducer(), 0, dimsOut, FORMAT_ND, DT_FLOAT);

    auto addOutput = BuildAddNode(graphBuilder, "add", convOutput, bias);
    SetOutputDesc(*addOutput.GetProducer(), 0, dimsOut, FORMAT_ND, DT_FLOAT);

    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset({addOutput});
    ASSERT_NE(graph, nullptr);
    RunPass(graph, SUCCESS);

    EXPECT_EQ(CountNodes(graph, "Add"), 0);
    EXPECT_EQ(CountNodes(graph, "Conv3D"), 1);
    EXPECT_EQ(CountNodes(graph, "Reshape"), 0);

    GNode fusedConv;
    ASSERT_TRUE(FindFirstNodeByType(graph, "Conv3D", fusedConv));
    auto biasSource = fusedConv.GetInDataNodesAndPortIndexs(2);
    ASSERT_NE(biasSource.first, nullptr);

    AscendString biasName;
    ASSERT_EQ(biasSource.first->GetName(biasName), GRAPH_SUCCESS);
    EXPECT_STREQ(biasName.GetString(), "bias_const");

    bool hasBias = false;
    ASSERT_EQ(fusedConv.GetAttr("matmul_has_bias", hasBias), GRAPH_SUCCESS);
    EXPECT_TRUE(hasBias);

    ClearPlatform();
}
```

`EXPECT_EQ(CountNodes(graph, "Reshape"), 0)` 用来强调这是普通 Conv3D + Add Pattern，不是 R Pattern。

### P-06：Conv3D + BiasAdd 正例

定位已有用例：

```bash
grep -nF 'TEST_F(BiasaddConvFusionPassTest, conv3dBiasAddConstSuccess)' "$testFile"
```

单独运行：

```bash
"$validatorBin" \
  --gtest_filter=BiasaddConvFusionPassTest.conv3dBiasAddConstSuccess \
  --gtest_color=no
```

它的输入结构是普通 `Conv3D.output0 -> BiasAdd.input0`，bias Const 直接进入 BiasAdd.input1。融合后 BiasAdd 被删除，bias 连接到 Conv3D.input2。

### P-07：R single 正例

定位已有用例：

```bash
grep -nF 'TEST_F(BiasaddConvFusionPassTest, p0RModeDirectConstBiasDataShapeMustFuse)' "$testFile"
```

输入图必须明确包含 Reshape 的两个必选输入：

```text
x ------------------------> Conv3D.input0
filter -------------------> Conv3D.input1

bias_const ---------------> Reshape.input0
shape --------------------> Reshape.input1
Reshape.output0 ----------> Add.input1
Conv3D.output0 -----------> Add.input0
Add.output0 --------------> 图输出
```

R single 的关键是 `Reshape.output0` 没有 Add 之外的其他数据消费者，也不需要作为第二个边界输出保留。融合后：

```text
bias_const -> Conv3D.input2
Conv3D.output0 -> 原 Add 的图输出
Add 删除
内部 Reshape 删除
```

单独运行：

```bash
"$validatorBin" \
  --gtest_filter=BiasaddConvFusionPassTest.p0RModeDirectConstBiasDataShapeMustFuse \
  --gtest_color=no
```

检查该测试时，确认构图代码包含：

```cpp
auto reshapeOutput = BuildReshapeNode(graphBuilder, "reshape", bias, shape);
auto addOutput = BuildAddNode(graphBuilder, "add", convOutput, reshapeOutput);
```

第一行固定 `bias -> Reshape.input0`、`shape -> Reshape.input1`。第二行固定 `Conv3D.output0 -> Add.input0`、`Reshape.output0 -> Add.input1`。

### P-08：R double 正例

定位已有用例：

```bash
grep -nF 'TEST_F(BiasaddConvFusionPassTest, p0RModeReshapeMultiConsumerMustFuse)' "$testFile"
```

R double 的 Reshape 仍只有一个输出端口，但这个 `output0` 有两个消费者：

```text
                         +----> Add.input1
bias -> Reshape.output0 -|
shape -> Reshape.input1  +----> Identity.input0（旁路消费者）

Conv3D.output0 ----------------> Add.input0
```

融合后必须同时保留两条外部语义：

```text
bias --------------------------> 目标 Conv3D.input2
目标 Conv3D.output0 -----------> 原 Add 下游或图输出

bias -> 等价 Reshape.input0
shape -> 等价 Reshape.input1
等价 Reshape.output0 ----------> 原旁路消费者或图输出
```

单独运行：

```bash
"$validatorBin" \
  --gtest_filter=BiasaddConvFusionPassTest.p0RModeReshapeMultiConsumerMustFuse \
  --gtest_color=no
```

这个正例不能只检查 Add 消失。还必须检查：

1. `Conv3D` 仍有 1 个；
1. `Reshape` 仍有 1 个；
1. 原旁路消费者的 input0 仍来自 `Reshape`；
1. 目标 Conv3D.input2 来自 bias；
1. shape 没有误接到 Conv3D.input2；
1. Add 已删除。

### 保存测试文件后先看差异

完成 P-03 和 P-05 后，不要马上修改生产代码。先执行：

```bash
git diff -- "$testFile"
```

检查 diff 时只应看到：

- 新增 `depthwiseConv2dAddConstSuccess`；
- 新增 `conv3dAddConstSuccess`；
- 没有改动已有正例的预期；
- 没有改动任何反例；
- 没有改动生产 Pass。

如果 diff 中出现其他文件，先用 `git status --short` 分清它们是不是你本次产生的修改。不要删除或覆盖仓库原先存在的改动。

### 构建并确认八个测试都能被发现

构建测试目标：

```bash
cmake --build "$repoRoot/build" --target nn_op_graph_ut -j2
```

构建成功后重新设置测试二进制变量：

```bash
validatorBin="$repoRoot/build/tests/ut/op_graph/nn_op_graph_ut"
```

列出并筛选八个测试名：

```bash
"$validatorBin" --gtest_list_tests | grep -E \
  'conv2dAddConstSuccess|conv2dBiasAddConstSuccess|depthwiseConv2dAddConstSuccess|depthwiseConv2dBiasAddConstSuccess|conv3dAddConstSuccess|conv3dBiasAddConstSuccess|p0RModeDirectConstBiasDataShapeMustFuse|p0RModeReshapeMultiConsumerMustFuse'
```

应当看到八个名称。少一个都不要进入“全部通过”的判断，应先检查测试名拼写、测试是否粘贴在类或函数内部、以及测试二进制是否已经重新构建。

### 一次运行八种 Pattern 正例

GoogleTest 用冒号分隔多个精确测试名：

```bash
resultDir=/tmp/biasadd_eight_pattern_positive
mkdir -p "$resultDir"

"$validatorBin" \
  --gtest_filter='BiasaddConvFusionPassTest.conv2dAddConstSuccess:BiasaddConvFusionPassTest.conv2dBiasAddConstSuccess:BiasaddConvFusionPassTest.depthwiseConv2dAddConstSuccess:BiasaddConvFusionPassTest.depthwiseConv2dBiasAddConstSuccess:BiasaddConvFusionPassTest.conv3dAddConstSuccess:BiasaddConvFusionPassTest.conv3dBiasAddConstSuccess:BiasaddConvFusionPassTest.p0RModeDirectConstBiasDataShapeMustFuse:BiasaddConvFusionPassTest.p0RModeReshapeMultiConsumerMustFuse' \
  --gtest_color=no \
  --gtest_output="xml:$resultDir/result.xml" \
  2>&1 | tee "$resultDir/run.log"

testStatus=${PIPESTATUS[0]}
echo "$testStatus" | tee "$resultDir/exit_code.txt"
```

必须同时确认：

```bash
cat "$resultDir/exit_code.txt"
grep -nE '<testsuites|<testsuite|<testcase|<failure' "$resultDir/result.xml"
tail -n 30 "$resultDir/run.log"
```

八种 Pattern 正例通过的机械判定条件是：

1. `exit_code.txt` 的内容为 `0`；
1. XML 的总测试数量为 8；
1. XML 中 `failures="0"` 且 `errors="0"`；
1. XML 中没有 `<failure` 元素；
1. 日志末尾显示 `[ PASSED ] 8 tests.`；
1. 没有任何用例被标记为 `SKIPPED`。

### 八种正例完成后的检查清单

- [ ] P-01 `Conv2D + Add` 能单独通过；
- [ ] P-02 `Conv2D + BiasAdd` 能单独通过；
- [ ] P-03 `DepthwiseConv2D + Add` 能单独通过；
- [ ] P-04 `DepthwiseConv2D + BiasAdd` 能单独通过；
- [ ] P-05 普通 `Conv3D + Add` 能单独通过，并且图中没有 Reshape；
- [ ] P-06 `Conv3D + BiasAdd` 能单独通过；
- [ ] P-07 R single 能单独通过，内部 Add 和 Reshape 被正确替换；
- [ ] P-08 R double 能单独通过，Add 被删除且 Reshape 旁路保留；
- [ ] 每个目标 Conv 的 input2 都来自预期 bias，而不是 shape 或其他节点；
- [ ] 每个目标 Conv 的 `matmul_has_bias` 都为 `true`；
- [ ] 八个用例合并运行时实际执行数量为 8；
- [ ] 本步骤没有修改生产 Pass、头文件、CMake 或反例期望。

> **遇到失败时的停止规则**
>
> 正例失败只能说明“实际结果与该测试写下的预期不同”，不能自动证明生产代码一定错，也不能自动证明测试一定错。保存最小输入图、测试名、退出码和失败断言，然后分别对照 Pattern 定义与已经批准的融合行为。未经确认，不要通过删除断言、放宽 MeetRequirements 或改变预期状态来让测试变绿。


## 如何新增一个反例测试


反例必须做到“单一拒绝原因”和“原图完全不变”。模板如下：

```cpp
TEST_F(BiasaddConvFusionPassTest, exampleMustNotFuse)
{
    // 1. 构造只有一个明确拒绝原因的图。
    std::shared_ptr<Graph> graph = BuildExampleGraph();

    // 2. 在运行 Pass 前保存快照。
    const GraphSnapshot before = CaptureGraphSnapshot(graph);

    // 3. 运行 Pass。
    CustomPassContext passContext;
    ops::BiasaddConvFusionPass pass;
    Status status = pass.Run(graph, passContext);

    // 4. 必须明确返回不改变。
    ASSERT_EQ(status, GRAPH_NOT_CHANGED);

    // 5. 必须证明没有部分改图。
    ExpectGraphUnchanged(before, graph);
}
```


> **必须停止：不能用测试创造需求**
>
> 反例只能来自已经确认的拒绝规则。不能因为“感觉更安全”就写一个新的拒绝测试，再要求生产代码满足它。如果新问题没有旧代码或正式需求依据，应先登记和审阅，不能直接加入正式验收集。


## 可选：导出融合前后图作为可审计附件


GoogleTest 负责自动判定，图 Dump 用于人类复核和保留证据。CANN GE 提供：

```cpp
graph->DumpToFile(Graph::DumpFormat::kOnnx, "biasadd_before");

Status status = pass.Run(graph, passContext);

graph->DumpToFile(Graph::DumpFormat::kOnnx, "biasadd_after");
```


运行后，当前工作目录会出现类似文件：

```text
ge_onnx_00000000_graph_0_biasadd_before.pbtxt
ge_onnx_00000001_graph_0_biasadd_after.pbtxt
```


pbtxt 中通常可以直接看到：

- `name`：节点名称；
- `op_type`：节点类型；
- `input`：该节点的数据输入来源；
- `output`：该节点的数据输出；
- `graph output`：图输出信息。


可以用当前系统命令进行初步查看：

```bash
grep -nE 'name:|op_type:|input:|output:' ge_onnx_*biasadd_before.pbtxt
grep -nE 'name:|op_type:|input:|output:' ge_onnx_*biasadd_after.pbtxt
```


> **注意：不要用原始 pbtxt 的普通 diff 直接判定成功图**
>
> 成功融合一定会改变节点和边，而且 Dump 文件中的序号或顺序也可能变化。原始文本 diff 适合帮助人查看，不适合作为最终自动预言机。最终判定应使用 GE 图 API 的结构断言。对“拒绝融合”场景，可以在规范化后比较整图，但当前 UT 已经提供更直接的 GraphSnapshot 比较。


### 可选：使用 ATC 把 GE txt 转成 JSON


如果测试使用：

```cpp
graph->DumpToFile(Graph::DumpFormat::kTxt, "biasadd_before");
```


则可以使用本机 ATC 9.0.0：

```bash
"$cannRoot/bin/atc" \
  --mode=5 \
  --om=/absolute/path/to/ge_dump_before.txt \
  --json=/tmp/biasadd_graph_verification/before.json
```


其中 `--mode=5` 表示把 GE dump txt 转换为 JSON。输入必须是 `kTxt` 产生的 `.txt`，不能把 `kOnnx` 产生的 `.pbtxt` 直接交给 mode 5。

JSON 便于脚本处理，但它仍然只是图信息的另一种表示方式；ATC 不知道本项目期待的 BiasAdd-Conv 目标结构，因此最终仍需要冻结的结构规则。

## 生成第三方证据包


第三方需要的不只是“测试通过”四个字，而是可以重复执行的材料。

### 记录环境版本


```bash
resultDir=/tmp/biasadd_graph_verification
repoRoot=/mnt/workspace/gitCode/yan_sui/ops-nn
cannRoot=/home/developer/Ascend/cann-9.0.0

git -C "$repoRoot" rev-parse HEAD > "$resultDir/git_commit.txt"
cmake --version > "$resultDir/cmake_version.txt"
g++ --version > "$resultDir/compiler_version.txt"
cp "$cannRoot/share/info/ge-compiler/version.info" \
  "$resultDir/ge_compiler_version.info"
```


### 记录关键文件哈希


```bash
sha256sum \
  "$repoRoot/conv/conv2d_v2/op_graph/fusion_pass/biasadd_conv_fusion_pass.cpp" \
  "$repoRoot/conv/conv2d_v2/op_graph/fusion_pass/biasadd_conv_fusion_pass.h" \
  "$repoRoot/conv/conv2d_v2/tests/ut/op_graph/test_biasadd_conv_fusion_pass.cpp" \
  "$validatorBin" \
  > "$resultDir/sha256.txt"
```


SHA-256 可以证明第三方拿到的源码和二进制是否与运行时一致。如果文件发生变化，哈希也会变化。

### 建议的证据目录


```text
biasadd_graph_verification/
  result.xml
  run.log
  exit_code.txt
  git_commit.txt
  cmake_version.txt
  compiler_version.txt
  ge_compiler_version.info
  sha256.txt
  cases_and_expected_results.md
  dumps/                    # 可选
    *_before.pbtxt
    *_after.pbtxt
```


## 第三方如何独立复核


第三方不需要相信开发者或 AI 的口头结论，只需按以下步骤操作：

1. 阅读并签字确认“用例与预期结果清单”；
1. 检查测试源码中的断言是否与清单一致；
1. 检查测试代码没有调用生产 Pass 内部判断来生成预期；
1. 检查生产代码与测试预期没有在同一次未经批准的修改中一起移动；
1. 在当前 CANNLab 执行本文第七节命令；
1. 检查退出码、XML、测试数量和失败数量；
1. 使用 `sha256sum -c` 或人工比对哈希；
1. 抽查若干 before/after Dump，与 C++ 断言相互印证。


> **规则：第三方通过条件**
>
> 只有当退出码为 0、XML 无失败、测试数量正确、哈希一致、且测试预期已经独立审阅时，才可以给出“图结构验证通过”。任何一项不满足，都不能靠人工解释为通过。


## 防止循环证明


循环证明是指：生产代码说“这个图应该融合”，测试又直接调用生产代码的同一个判断函数来决定“预期应该融合”，最后再用两者相等证明生产代码正确。

为避免循环证明，测试必须遵守：

- 可以调用 `pass.Run`，因为这是被测对象；
- 可以使用公开 GE 图 API 读取实际节点和边；
- 不能调用生产代码中的 `MeetRequirements`、bias 分类或 FusionPlan 辅助函数来决定预期；
- 预期必须直接写成节点、端口和边的断言；
- 预期来源必须指向旧代码行为或批准后的需求条款；
- 修改生产代码时不能自动更新 expected 文件或快照 golden。


## 常见问题排查


| 现象 | 常见原因 | 处理办法 |
| --- | --- | --- |
| 找不到 `libophost_nn_ut.so` | 没有设置构建目录的动态库路径 | 重新执行第四节的 `LD_LIBRARY_PATH` 命令 |
| 显示 `0 tests` | GoogleTest 过滤器拼写错误 | 先执行 `--gtest_list_tests` |
| 构建成功但没有测试输出 | 目标已是最新状态，构建步骤没有重新运行程序 | 显式执行 `nn_op_graph_ut` 二进制 |
| 终端显示失败但 `exit_code.txt` 是 0 | 管道后错误使用了 `$?` | 使用 `PIPESTATUS[0]` |
| 只有 Tail 消失断言 | 测试结构断言不足 | 增加 input2、下游、图输出和属性断言 |
| 反例返回不融合但图已改变 | Pass 发生部分修改 | 使用整图快照比较，测试应失败 |
| 没有生成 pbtxt | 测试中没有调用 `DumpToFile`，或工作目录不同 | 检查调用和测试运行目录 |
| ATC mode 5 拒绝 pbtxt | mode 5 只接受 GE dump txt | 使用 `kTxt` 导出，不使用 `kOnnx` |
| 看到驱动日志提示 | CANNLab 的日志级别查询提示 | 以 GTest 退出码和断言为准；若程序崩溃仍判失败 |


## 不能被本流程掩盖的问题


> **必须停止：测试通过不代表需求一定正确**
>
> 如果冻结的预期本身错误，程序会稳定地验证一个错误答案。因此，需求审阅和机器执行是两个不同阶段。本文解决的是“机器如何不依赖 AI 地执行已经确认的规则”，而不是替代旧代码行为分析和需求审查。


以下情况必须停止并重新审阅预期：

- 旧代码和冻结预期对同一最小输入图给出相反结果；
- 测试为了匹配当前实现而新增旧代码没有的拒绝条件；
- 新框架无法构造需求要求的目标图；
- 正例只检查状态码，没有检查目标结构；
- 反例没有证明原图完全不变；
- 测试源码和生产源码在同一次修改中同时改变行为且没有独立批准。


## 最终执行清单


正式提交给导师或第三方前，逐项确认：

- [ ] 当前 CANNLab 中的 CANN 路径和仓库路径已经记录；
- [ ] 没有下载任何新工具或依赖；
- [ ] 用例与预期结果已经由人独立审阅；
- [ ] 每个正例检查完整目标结构；
- [ ] 每个反例检查整图快照不变；
- [ ] 测试没有使用生产代码内部判断生成预期；
- [ ] 测试程序可以列出正确的 BiasAdd-Conv 用例；
- [ ] 全部目标测试已运行，而不是只有一个示例；
- [ ] 退出码为 0；
- [ ] XML 中没有 `<failure` 元素，且 `failures="0"`；
- [ ] XML 中测试数量与冻结清单一致；
- [ ] 命令日志、commit、版本和 SHA-256 已保存；
- [ ] 可选的 before/after 图 Dump 已归档；
- [ ] 第三方能够按同一命令重复得到相同结论。


## 一键运行命令汇总


下面把前文的主要命令集中在一起。第一次阅读时仍建议按章节逐步执行；熟悉后可以直接使用本节。

```bash
repoRoot=/mnt/workspace/gitCode/yan_sui/ops-nn
cannRoot=/home/developer/Ascend/cann-9.0.0
resultDir=/tmp/biasadd_graph_verification
validatorBin="$repoRoot/build/tests/ut/op_graph/nn_op_graph_ut"

source "$cannRoot/set_env.sh"
cd "$repoRoot"

export LD_LIBRARY_PATH="$repoRoot/build/tests/ut/op_host:\
$repoRoot/build/es_packages_math/lib64:\
$repoRoot/build/es_packages/lib64:\
$cannRoot/lib64:\
$cannRoot/aarch64-linux/lib64:\
${LD_LIBRARY_PATH}"

mkdir -p "$resultDir"

"$validatorBin" \
  --gtest_filter='BiasaddConvFusionPassTest.*' \
  --gtest_color=no \
  --gtest_output="xml:$resultDir/result.xml" \
  2>&1 | tee "$resultDir/run.log"

testStatus=${PIPESTATUS[0]}
echo "$testStatus" | tee "$resultDir/exit_code.txt"

git -C "$repoRoot" rev-parse HEAD > "$resultDir/git_commit.txt"
cmake --version > "$resultDir/cmake_version.txt"
g++ --version > "$resultDir/compiler_version.txt"
cp "$cannRoot/share/info/ge-compiler/version.info" \
  "$resultDir/ge_compiler_version.info"

sha256sum \
  "$repoRoot/conv/conv2d_v2/op_graph/fusion_pass/biasadd_conv_fusion_pass.cpp" \
  "$repoRoot/conv/conv2d_v2/op_graph/fusion_pass/biasadd_conv_fusion_pass.h" \
  "$repoRoot/conv/conv2d_v2/tests/ut/op_graph/test_biasadd_conv_fusion_pass.cpp" \
  "$validatorBin" \
  > "$resultDir/sha256.txt"

echo "verification exit code: $testStatus"
echo "evidence directory: $resultDir"

if [[ "$testStatus" -eq 0 ]]; then
  echo "VERIFICATION PASSED"
else
  echo "VERIFICATION FAILED"
fi
```


如果把以上内容保存为独立 Shell 脚本并交给自动化系统运行，可以在脚本最后增加 `exit "$testStatus"`，让调用者直接获得同一个退出码。若只是逐行粘贴到交互式终端，不建议执行 `exit`，因为它会关闭当前终端会话。

> **最终结论**
>
> 在当前 CANNLab 中，可以不下载新内容，使用已有 CANN 9.0.0、GE 图 API、ops-nn 构建产物和 GoogleTest 完成 BiasAdd-Conv 图结构验证。运行时结果由固定断言、退出码和 XML 自动给出，不依赖 AI。为了使结果具有第三方可信度，唯一必须额外完成的工作是：由人独立审阅并冻结测试用例及预期结构，并禁止生产实现反向改写这些预期。



## 附录 A：当前关键源码位置


| 用途 | 路径 |
| --- | --- |
| 生产 Pass 实现 | `conv/conv2d_v2/op_graph/fusion_pass/biasadd_conv_fusion_pass.cpp` |
| 生产 Pass 头文件 | `conv/conv2d_v2/op_graph/fusion_pass/biasadd_conv_fusion_pass.h` |
| 结构测试 | `conv/conv2d_v2/tests/ut/op_graph/test_biasadd_conv_fusion_pass.cpp` |
| CANN Graph API | `/home/developer/Ascend/cann-9.0.0/include/graph/graph.h` |
| ATC | `/home/developer/Ascend/cann-9.0.0/bin/atc` |
| 测试二进制 | `build/tests/ut/op_graph/nn_op_graph_ut` |


## 附录 B：最小术语表


| 术语 | 简单解释 |
| --- | --- |
| Pass | 按规则检查并改写计算图的一段程序 |
| Pattern | Pass 要寻找的局部图形状 |
| Replacement | Pattern 匹配成功后用于替换原局部图的新图 |
| GNode | CANN GE 中表示图节点的对象 |
| TensorDesc | Tensor 的 shape、dtype、format 等描述 |
| input2 | Conv 的逻辑 bias 输入端口 |
| GraphSnapshot | 把某一时刻的节点、边、描述和属性记录下来 |
| Assertion | 一个必须成立的条件；不成立时测试失败 |
| GoogleTest | 执行 C++ 测试和断言的测试框架 |
| 退出码 | 程序结束时返回给 Shell 的整数，0 通常表示成功 |
| XML 报告 | 机器可读的测试结果文件 |
| pbtxt | Protocol Buffers 的文本表示，可用于查看图结构 |
| SHA-256 | 用于确认文件内容是否变化的哈希算法 |
