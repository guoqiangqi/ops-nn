# BiasAdd-Conv 融合迁移修改执行报告

## 1. 文档信息

- 状态：执行中
- 建立日期：2026-07-29
- 适用分支：`feat/migrate-biasadd-conv-fusion-pass`
- 建立时提交：`8adad5e0f93191f8e1db5e0756f1869d448d0b48`
- 目的：记录本轮代码修改的依据、范围、冲突检查、TDD 红/绿证据、构建与回归结果，防止修改范围扩大或问题被反复打开。
- 本报告是过程记录，不是功能需求，不得反向修改行为合同或 SD。

## 2. 参考资料及优先级

### 2.1 功能与设计基线

1. `biasadd_conv_fusion_behavior_contract.md`
   - 当前代码修改的功能验收标准。

2. `biasadd_conv_fusion_sd.md`
   - 实现方式和职责划分标准。
   - 不得反向改变需求表中的融合行为。

3. 旧 Pass `.cc`
   - 旧行为的唯一历史基线。
   - 用于检查需求是否遗漏旧正例或旧反例。
   - 不照搬旧 API 和旧改图步骤。

4. 旧 Pass `.h`、旧 UT
   - `.h` 只确认接口和成员状态。
   - UT 只确认实际构图和已执行结果。
   - 旧 UT 没覆盖不能直接解释为旧代码不支持。

5. 旧仓算子定义
   - 只确认原输入图是否合法以及 Add、BiasAdd、Reshape、Conv 的计算语义。

6. 当前 CANN 9.0.0 IR 和新框架资料
   - 只确认目标图能否合法构造。
   - 不得因为当前实现不方便而缩小旧融合白名单。

7. 可行性报告和探针
   - 只证明新框架能力。
   - 不得反向修改需求。

### 2.2 新框架与接口参考

- `fusion-pass-rebuild` 技能及 `.opencode/knowledge`：用于约束 PatternFusionPass、ES、CompliantNodeBuilder、InferShape、输入映射和 UT 写法，不作为新增功能需求的来源。
- ops-nn 仓内其他融合 Pass：仅作为已经实际使用的接口和构图方式参考，不复制其业务拒绝条件，也不反向改变本任务的融合白名单。

## 3. 冲突处理与新增检查准入

出现以下任一情况立即暂停，不自行修改：

- 行为合同与旧 Pass `.cc` 冲突。
- SD 会改变行为合同规定的融合结果。
- 当前 IR 无法构造需求要求的目标图。
- 实现必须增加需求中不存在的拒绝条件。
- UT 期望与行为合同不一致。
- 必须修改 CMake、相邻 Pass、旧仓代码或未获准目录。

每项新增拒绝检查必须至少满足一项：

1. 旧 Pass `.cc` 明确执行该检查；
2. 新框架不检查会导致目标图无法构造、崩溃或连接错误；
3. 有具体合法输入图证明不检查会导致融合前后结果不等价。

三项均不满足时，不得增加拒绝条件。可以登记调查项，但不能写入本轮代码。

## 4. 修改范围

### 4.1 默认允许修改

- `conv/conv2d_v2/op_graph/fusion_pass/biasadd_conv_fusion_pass.cpp`
- `conv/conv2d_v2/tests/ut/op_graph/test_biasadd_conv_fusion_pass.cpp`
- 本执行报告

### 4.2 默认禁止修改

- `conv2d_to_conv2dv2_fusion_pass.h/.cpp`
- 任何 `CMakeLists.txt`
- 旧仓 canndev 代码
- 已冻结或候选冻结的行为合同、SD 和证据文档
- 其他算子、其他 Pass 和其他目录
- `biasadd_conv_fusion_pass.h`，除非先发现无法绕开的接口必要性并暂停报告

### 4.3 本轮延期项

- `ISSUE-002`～`ISSUE-004` 只登记，不作为本轮代码修改目标。
- 不主动扩大或进一步收紧这些问题对应的行为。
- 若当前实现与延期条款不一致，先报告，不直接处理。

## 5. 基线锁定

### 5.1 仓库状态

- 分支：`feat/migrate-biasadd-conv-fusion-pass`
- 提交：`8adad5e0f93191f8e1db5e0756f1869d448d0b48`
- `origin`：`https://gitcode.com/yan_sui/ops-nn`
- 建立报告前工作区已有多份 BiasAdd-Conv 文档改动、三个未跟踪审阅文档和未跟踪 `.agents/`；这些均视为用户已有内容，本轮不得覆盖或清理。
- 建立报告前生产 Pass、头文件和 UT 未出现在 `git status --short` 的已修改列表中。

### 5.2 关键文件 SHA-256

| 文件 | SHA-256 |
| --- | --- |
| 行为合同 | `82d9a7b199d874c52be21ac51b563c2fb09fc19324202d6579d4fea43afa53cb` |
| SD | `32d6eeb9520f0a9272c2cfddb9b7a3a62d5776143d97127793ee82c2d55cd4df` |
| 可行性报告 | `82aad67f61af052a4c960338225b8acf69bebb68b1aa3ef16cfde588b8182c5c` |
| 当前 Pass `.cpp` | `e5f668265da93fc40d3201e326bbbd7b451b72ee955eb4c08ef4fac22787e471` |
| 当前 Pass `.h` | `2a1b46404c63c94ac2e7784c1cff6f11e1769b04dcb839162e62920e285716f8` |
| 当前 UT | `7f625715751c3958e4135d8902dbdf18bb8801b5f5fb8486577f9094f3965312` |
| 旧 Pass `.cc` | `b043712a77956c89ed199648397691ed8ee60e72648bdce59e7543086b7dd26d` |
| 旧 Pass `.h` | `a23424be3f15437d1b06d57afa047cc1e49abcc8c5ec83314e29a33919ec5d58` |
| 旧 UT | `3a4ff8d0b266f504791a7ca82bb4b10419f53b085bfb404fcc3f5995b0999e6d` |

### 5.3 真实 CMake 核对

- `conv/conv2d_v2/CMakeLists.txt` 通过目录 glob 添加含 CMakeLists 的子目录。
- `conv/conv2d_v2/op_graph/CMakeLists.txt` 使用 `add_graph_plugin_sources()` 收集图插件源文件。
- `conv/conv2d_v2/tests/ut/op_graph/CMakeLists.txt` 使用 `add_modules_ut_sources(... DIR ${CMAKE_CURRENT_SOURCE_DIR})` 收集 UT。
- 结论：实际配置与任务说明一致，本轮不修改 CMake。

## 6. 新框架核对结论

- Pattern 必须包含完整、自包含拓扑；多种 Conv/Tail/R 输出形态可分别构造 Pattern，并可用受控循环减少重复。
- 正常拒绝逻辑必须在 `MeetRequirements()` 完成；`Replacement()` 不承担业务筛选。
- `Replacement()` 必须按真实 IR input index 建立目标输入映射，不能依赖边界输入出现顺序猜测语义。
- 无 ES API 的 Conv/Reshape 可使用 `CompliantNodeBuilder` 构造；是否使用由当前 CANN 安装包和仓内接口证据决定。
- Pass 在 InferShape 后执行时，替换图必须完成 InferShape 或采用已证明等价的描述恢复策略；format 等 InferShape 不保证的描述需显式保持。
- Pattern 边界存在额外消费者时，可通过增加 Pattern/Replacement 输出保持旁路；无法安全表达的候选在 MeetRequirements 拒绝。
- 仓内参考仅证明接口用法，不引入其 dtype、平台或 shape 限制。

## 7. 串行执行记录

| 阶段 | 状态 | 结果/证据 |
| --- | --- | --- |
| P-01 参考资料和版本锁定 | 完成 | 参考优先级、SHA-256、分支和提交已记录。 |
| P-02 工作区与 CMake 核对 | 完成 | CMake 与说明一致；已有用户改动已识别并保护。 |
| P-03 需求/SD/旧行为冲突检查 | **暂停：需求文档待重新修订** | CONFLICT-001、CONFLICT-002 已关闭；CONFLICT-003 已记录但不再继续修改代码或对应 UT。 |
| P-04 当前实现差异复核 | 待执行 | 尚未形成获准修改清单。 |
| P-05 新增检查准入过滤 | 待执行 | 每项须满足三项准入条件之一。 |
| P-06 定向 UT 基线 | 待执行 | 尚未运行。 |
| P-07～P-09 TDD 单项红/绿/回归 | 待执行 | 一次只处理一个获准差异。 |
| P-10 结构验收 | 待执行 | 尚未执行。 |
| P-11 完整 UT | 待执行 | 尚未执行。 |
| P-12 独立干净构建 | 待执行 | 尚未执行。 |
| P-13 扩大回归 | 待执行 | 尚未执行。 |
| P-14～P-17 追踪与终审 | 待执行 | 尚未执行。 |

## 8. 修改与测试明细

本节将在每个获准差异开始前填写；没有依据的修改不得进入代码。

| 项目 | 需求/SD/旧行为依据 | 新增检查准入 | RED 测试 | 生产修改 | GREEN 结果 | 状态 |
| --- | --- | --- | --- | --- | --- | --- |
| 待确定 | 待 P-03～P-05 完成 | 待核对 | 未运行 | 未修改 | 未运行 | 未开始 |
| CONFLICT-001 / NF-030 | behavior contract v2.6 §6.1.3、NF-030；用户批准的 R-002 安全处置 | 准入3：具体图的逻辑元素数 256 无法等价变成 64 个通道 bias；且已由需求版本正式批准 | `p0ConstMultipleNonOneDimensionsMustNotFuse`：73 项中仅此项失败；实际 `SUCCESS`，期望 `GRAPH_NOT_CHANGED`，原图快照变化 | `NormalizeConstShape()` 记录非1维数量，遇到第二个非1维立即拒绝；将原高维正例改成合法的 `Conv3D(NDHWC) + Add + [1,1,1,1,C]` | `CCACHE_DIR=/tmp/biasadd_conv_ccache cmake --build build --target nn_op_graph_ut -j 16`：73/73 通过，其中 BiasAdd-Conv 69/69、相邻 Pass 4/4 | 完成 |
| CONFLICT-002 / R-001 / ISSUE-005 | behavior contract v2.6 §3.6；第三方处置 R-001；用户批准暂按 contract 实现 | 准入3：rank4 Conv2D 输出与 rank5 Add bias 的正常广播结果为 rank5，删除 Add 后目标 Conv 仍为 rank4，外部输出不等价 | `conv2dMultiDimAddBroadcastMustNotFuse`：73 项中仅此项失败；实际 `SUCCESS`、Add 被删除、快照变化 | `BuildPlan()` 在只读阶段检查 Add bias rank 不得大于 Conv 输出 rank；直接 Const 和父图 Const-backed Data 共用该判断 | 首轮 GREEN 发现同类父图映射旧正例；同步改为反例并保留 rank1 父图 Const 正例后，74/74 通过，其中 BiasAdd-Conv 70/70、相邻 Pass 4/4 | 完成 |

### 8.1 暂停项 CONFLICT-001：多个非 1 维的高维 Const

| 字段 | 结论 |
| --- | --- |
| 冲突输入图 | `Conv2D(NHWC, output=[1,4,4,64]) -> Add`，`Add.input1` 为 Const，shape=`[1,1,1,1,4,64]`；现有 UT 强制写入 64 个 float payload。 |
| 旧代码结果 | 旧 `AdjustShapeOfBiasWeight()` 统计到至少四个 `dim==1` 后取最后一个非 1 维 64，进入融合并把 bias shape 视为 `[64]`。 |
| 行为合同结果 | v2.6 第6.1.3节、NF-030 明确规定：存在两个或更多非 1 维时不融合；逻辑元素数还必须与 payload 和规范化后的 C 一致。该图逻辑元素数为 256，而现有 UT payload 只有 64 个 float，因此同时违反 payload 完整性。 |
| 当前实现结果 | 已按批准修改：`NormalizeConstShape()` 遇到第二个非 1 维立即拒绝；payload 完整性仍作为其他独立差异处理，不在本项扩大修改。 |
| 当前 UT 结果/期望 | 已改为 `p0ConstMultipleNonOneDimensionsMustNotFuse`，验证返回 `GRAPH_NOT_CHANGED` 且 Add 保留；同时把高维正例改为合法的 `Conv3D(NDHWC) + Add + bias=[1,1,1,1,64]`，验证融合后 input2 shape 为 `[64]` 且 Add 删除。两项均通过。 |
| 目标图 | 按当前行为合同不应产生目标图；Pass 应返回图不变。若要保持旧代码正例，则必须先提升/回退需求版本并给出该图数值等价依据，不能直接改实现。 |
| 冲突原因 | 行为合同 v2.5 已接受第三方 R-002 安全收紧，但现有 UT 和当前实现仍停留在旧行为。该处置已记录于 `biasadd_conv_fusion_third_party_issue_disposition.md` 第5节。 |
| 建议处理 | 若继续以 v2.6 为功能验收标准：批准把该 UT 改为拒绝反例并按 TDD 修正实现，同时补充“恰好一个非1维且 payload 完整”的合法高维正例。若决定旧 `.cc` 绝对优先并保留此正例：先修改行为合同版本，不能直接改 UT/代码。 |

用户于 2026-07-29 批准按 behavior contract v2.6 处理该冲突：将多个非 1 维改为拒绝反例，并按 TDD 修正实现；
同时补充“恰好一个非 1 维且 payload 完整”的合法 `Conv3D` 高维正例。RED 阶段只有新反例失败；GREEN 阶段 73/73 项模块 op_graph UT 通过。本项关闭，其他差异仍按串行流程处理。

### 8.2 CONFLICT-002：Conv2D rank4 输出与 Add rank5 bias

| 字段 | 结论 |
| --- | --- |
| 冲突输入图 | `Conv2D(NHWC, output=[1,28,28,64]) -> Add`，`Add.input1` 为直接 Const 或父图 Const 映射 Data，shape=`[1,1,1,1,64]`。 |
| 旧代码结果 | 旧 `AdjustShapeOfBiasWeight()` 统计到四个 `dim==1` 后把 64 规范化为 `[64]`，不检查 Add 广播输出 rank，继续融合。 |
| behavior contract 结果 | v2.6 第3.6节按 Add 右对齐广播判断：rank4 与 rank5 广播产生 rank5 输出，不能等价替换为 rank4 Conv2D 内置 bias，因此不融合。 |
| 新增检查准入 | 满足准入3。旧 Add 的静态推导实现可直接计算出融合前后外部输出 rank 不同；不是以“更安全”为由增加的无证据拒绝。 |
| 当前实现 | `AddBroadcastCanPreserveOutputRank()` 只实现本项所需的最小 rank 前置检查，并在 `BuildPlan()` 中对实际 Add bias 描述执行；没有在本项顺便实现其他广播轴或 format 规则。 |
| UT | 直接 Const 和父图 Const-backed Data 的 rank5 图均检查 `GRAPH_NOT_CHANGED` 和完整图快照；另保留父图 Const-backed Data rank1 `[64]` 的融合正例，避免误伤 C/P 分类。 |
| 文档标记 | behavior contract 新增 ISSUE-005，明确这是旧代码与 v2.6 的已知安全差异；当前按 v2.6 执行，未来恢复必须先提供合法等价图并提升需求版本。 |
| 验证 | RED：72/73 通过且仅目标反例失败；最终 GREEN：74/74 通过。 |

### 8.3 暂停项 CONFLICT-003：Conv2D 语义 data_format=HWCN

| 字段 | 结论 |
| --- | --- |
| 冲突输入图 | `p0ConstCoutFormatMatrix` 的 HWCN 分支：Conv2D output OriginFormat=`HWCN`、output shape=`[4,4,64,1]`，同时把 Conv `data_format` 属性设为 `"HWCN"`，Tail 为 `BiasAdd`、Const bias=`[64]`。 |
| 旧代码结果 | 旧 `AdjustShapeOfBiasWeight()` 把 `HWCN` 作为 OriginFormat 查找 C 轴 index=2，得到 Cout=64 后融合；不检查 Conv 语义 `data_format` 属性是否合法。 |
| behavior contract 结果 | v2.6 第6.1.4节规定 Conv2D/DepthwiseConv2D 的语义 `data_format` 仅为 `NCHW`/`NHWC`；`HWCN` 只能作为历史 OriginFormat，不能直接充当语义 data_format。该图必须不融合。 |
| 当前实现/UT | 当前 `NormalizeConstShape()` 仍按 OriginFormat=`HWCN` 的 index=2 接受并融合；`p0ConstCoutFormatMatrix` 明确期望该分支 `SUCCESS`。因此新代码与旧代码一致、与 contract 冲突。 |
| 新框架必要条件 | 当前 CANN 9.0 Conv2D IR 文档只定义 NCHW/NHWC 的 4D输入输出语义，`data_format` 默认 NHWC；不能证明 target Conv 的 `data_format=HWCN` 是合法语义。满足新增检查准入2。 |
| 建议处理 | 若继续按 v2.6：把该分支改为拒绝反例，并在 BuildPlan 中区分语义 data_format 与 OriginFormat；同时保留“合法 NCHW/NHWC + 历史 HWCN OriginFormat 可一致解释”的独立后续验证。若要求严格复制旧决定：必须先修改 contract 的 P0-5 处置。 |
| 当前状态 | 用户已要求先重修需求文档；本项不再触发代码或 UT 修改，等待新的需求基线。 |

## 8.4 用户决策：暂停代码修改，重修需求基线

2026-07-29，用户确认当前需求文档相对于旧生产代码存在多处新增限制，要求先在需求文档中标记差异并重新修订，
停止继续修改生产代码和 UT。自本记录起：

- 不再根据 v2.6 的新增限制继续扩展 `biasadd_conv_fusion_pass.cpp`；
- 不再为未重新批准的限制修改 `test_biasadd_conv_fusion_pass.cpp`；
- 不修改旧仓代码、相邻 Pass 或 CMake；
- 已完成的 CONFLICT-001/002 修改保留，待新需求基线统一复核；
- 下一步应先形成新的旧行为—合法输入图—目标图需求版本，再恢复实现工作。

## 9. 异常与无关失败

- 首次执行 `bash build.sh --opgraph -u --ops=conv2d_v2` 时，ccache 默认目录 `/home/developer/.cache/ccache` 在当前受限环境不可写；改用 `CCACHE_DIR=/tmp/biasadd_conv_ccache` 后编译和测试正常。该问题是环境写权限问题，不是代码或 UT 失败。
- 后续若全仓测试出现与 BiasAdd-Conv 无关的失败，将记录用例、复现命令和隔离判断，不用修改无关代码消除失败。

## 10. 最终结论

执行中。只有需求—代码—UT 追踪无未说明缺口、定向测试通过、干净构建通过且只读终审无阻塞项时，才可建议冻结；冻结动作仍由用户决定。

## 11. 2026-07-30 串行修改记录：阶段 0 与 DIFF-D-001

本节遵循“报告提供问题线索，旧代码决定是否允许修改”的串行流程。本轮只处理阶段 0 和
`DIFF-D-001`；`DIFF-D-002` 及其他差异均未开始。

### 11.1 阶段 0：基线快照

修改前固定了当前工作区状态，并确认工作区原本已有未提交修改；本轮没有覆盖或回退这些修改。

| 项目 | 修改前 SHA-256 |
| --- | --- |
| 当前 Pass `.cpp` | `9898406b4977cbdc26b1ab4c1d145b994c642e361759eee8f6da6dcdd0bffdba` |
| 当前 Pass `.h` | `2a1b46404c63c94ac2e7784c1cff6f11e1769b04dcb839162e62920e285716f8` |
| 当前 UT | `aa2c332d7457d2c98d99a611ae11a69d7539291e4fd21c0ac87587f616ef0ea8` |
| 旧 Pass 分支账本 | `4b33dd0ae29bffdd80e55a7cd581e2841d965b35a74f989d95ba486382742a61` |
| 三方审计报告 | `fd932874e55e87453c6c4419d213cac5978e7e6922070ae5bb55799bb6b51a3c` |
| 旧 Pass `.cc` | `b043712a77956c89ed199648397691ed8ee60e72648bdce59e7543086b7dd26d` |

基线命令：

```bash
CCACHE_DIR=/tmp/biasadd_conv_ccache bash build.sh --opgraph -u --ops=conv2d_v2
```

基线结果：74/74 通过，其中 BiasAdd-Conv 70 项、相邻 `Conv2dToConv2dV2` 4 项。

### 11.2 DIFF-D-001 修改前旧行为复核

| 字段 | 结论 |
| --- | --- |
| 报告问题 | 当前实现只在直接 Data 候选上查询平台，T/C/R 在平台信息获取失败时仍可能融合。 |
| 旧代码依据 | 旧 `CheckPlatform()` 在平台信息无法获取时返回失败；旧 `Fusion()` 在 bias 来源分类前无条件调用它。对应旧 `.cc` 的 `CheckPlatform()` 和 `Fusion()`，以及账本 `OLD-D-004`、`OLD-D-005`、`OLD-D-039`、`OLD-D-040`。 |
| 旧代码行为 | 平台信息获取失败时，T/C/R/P 都不融合；平台信息获取成功后，只有 P 额外依赖 FixPipe，T/C/R 不要求支持 FixPipe。 |
| 当前代码修改前行为 | C/T/R 不查询平台即可继续融合；P 查询平台并检查 FixPipe。 |
| 最小输入图 | C：`Conv2D -> BiasAdd <- Const`；T：`Conv2D -> BiasAdd <- Variable`；R：`Conv3D -> Add <- Reshape(Const, Data)`。三图均令平台信息查询失败。 |
| 应有结果 | 三图均返回图不变，Tail 保留；不产生融合后目标图。 |
| 预审结论 | `DIFF-D-001` 真实成立，允许进行最小修改；未触发“报告问题不成立则立即暂停”。 |

### 11.3 TDD 证据

RED 阶段先调整/增加三个定向反例：

- 修复既有 Const 用例，使其携带完整 payload，排除“Const 数据不可读”这一无关拒绝原因；
- 增加 Variable/T 模式平台查询失败反例；
- 增加 Conv3D + Add + Reshape/R 模式平台查询失败反例。

生产代码修改前运行 76 项模块 UT，结果为 73/76 通过，且仅上述三个目标用例失败：实际返回
`SUCCESS`，预期 `GRAPH_NOT_CHANGED`，证明当前 C/T/R 路径确实漏掉旧代码的公共平台前置条件。

GREEN 阶段只在 `BuildPlan()` 中把平台查询前移到 T/C/R/P 分类之前，并将查询得到的 FixPipe
能力继续传给 bias 分类；没有向 T/C/R 增加 FixPipe 要求。验证结果：76/76 通过，其中
BiasAdd-Conv 72 项、相邻 Pass 4 项。

### 11.4 本项修改边界

本项实际修改：

- `biasadd_conv_fusion_pass.cpp`：平台信息查询成为 T/C/R/P 的公共前置条件；
- `test_biasadd_conv_fusion_pass.cpp`：修复一个 Const 反例的单一拒绝原因，增加 T、R 两个反例；
- 本过程报告：记录基线、旧行为证据、RED/GREEN 结果和修改边界。

本项明确未修改：

- Pass 头文件、Pattern、Replacement 和融合后目标图；
- 除平台公共前置条件外的任何 T/C/R/P 分类或拒绝条件；
- behavior contract、SD、旧 Pass 分支账本和三方审计报告；
- CMake、相邻 Pass、旧 canndev 代码和其他目录；
- `DIFF-D-002` 及后续问题。

本项状态：`DIFF-D-001` 已完成实现和定向回归，等待用户确认后再决定是否进入下一项。

## 12. 2026-07-30 串行修改记录：DIFF-D-002

本节按最新批准的“旧代码决定是否允许修改”流程处理 `DIFF-D-002`。本节结论替代第 8.1 节
基于旧 behavior contract v2.6 所做的相反实现处置；第 8.1 节仅保留为历史过程记录。

### 12.1 修改前旧行为复核

| 字段 | 结论 |
| --- | --- |
| 报告问题 | 当前 `NormalizeConstShape()` 在高维 Const bias 出现第二个非 1 维时直接拒绝。 |
| 旧代码依据 | 旧 `AdjustShapeOfBiasWeight()` 遍历非一维 bias：未知维拒绝；`dim==1` 计数；每遇到非 1 维都覆盖 `newDim`；只有 `dim==1` 数量少于 4 时拒绝。对应旧 `.cc` 113–160 行及账本 `OLD-D-011`～`OLD-D-014`。 |
| 旧代码行为 | bias rank 非 1、至少四个维度为 1 时允许存在多个非 1 维，并把遍历中最后一个非 1 维作为规范化后的 bias shape；全 1 时得到 `[1]`。 |
| 当前代码修改前行为 | 出现第二个非 1 维立即不融合，删除了旧代码明确支持的 C 模式正例。 |
| 最小输入图 | `Conv2D -> BiasAdd <- Const`，Const shape=`[1,1,1,1,4,64]`，Conv output=`[1,4,4,64]`。使用 `BiasAdd` 隔离本项，避免触发另行登记的 Add rank 检查。 |
| 应有结果 | 融合；Const bias 源连接目标 Conv input2；input2 shape 规范化为 `[64]`；BiasAdd 删除；原 Conv 的 x/filter 和原 Tail 下游由目标 Conv 保持/承接。 |
| 预审结论 | `DIFF-D-002` 真实成立，允许恢复旧行为；未触发“报告问题不成立则立即暂停”。 |

### 12.2 TDD 证据

RED 阶段把已有的相反反例改为旧行为正例
`p0ConstMultipleNonOneDimensionsUseLastDimension`，并断言：

- Pass 返回 `SUCCESS`；
- `BiasAdd` 被删除；
- 找到融合后的 `Conv2D`；
- Conv input2 的 shape 和 origin shape 均为 `[64]`。

生产代码修改前运行 76 项模块 UT：75/76 通过，仅该目标正例失败；实际结果为不融合，证明
当前 `nonOneCount > 1` 分支确实阻断旧正例。

GREEN 阶段只删除 `NormalizeConstShape()` 的多非 1 维计数及第二个非 1 维拒绝分支；每个合法
非 1 维仍覆盖 `nonOneDim`，因此最后一个非 1 维决定规范化 shape。再次运行模块 UT：76/76
通过，其中 BiasAdd-Conv 72 项、相邻 Pass 4 项。

### 12.3 修改后旧行为复核与边界

修改后对照旧 `AdjustShapeOfBiasWeight()`：

- 多个正的非 1 维：不再拒绝，最后一个非 1 维生效；
- 至少四个 `dim==1`：仍是成功所需条件；
- 全 1 高维 bias：仍规范化为 `[1]`；
- 本项没有改变当前实现中其他已登记但尚未处理的负数、payload 或描述检查。

本项实际修改：

- `biasadd_conv_fusion_pass.cpp`：删除“第二个非 1 维即拒绝”的额外分支；
- `test_biasadd_conv_fusion_pass.cpp`：把对应相反反例改成隔离的旧行为正例，并检查目标 input2；
- 本过程报告：记录旧行为预审、RED/GREEN 和复核结果。

本项明确未修改：

- Pattern、Replacement、平台公共检查和其他 T/C/R/P 分类；
- behavior contract、SD、旧 Pass 分支账本和三方审计报告；
- CMake、相邻 Pass、旧 canndev 代码和其他目录；
- `DIFF-D-003` 及后续问题。

本项状态：`DIFF-D-002` 已恢复旧代码明确支持的 C 模式行为并完成模块回归，等待用户确认后
再决定是否进入下一项。

## 13. 2026-07-30 控制边迁移能力闸门：F-08 最小探针

本节只完成进入控制边代码修改前的新框架能力验证，没有修改生产 Pass 或正式 UT。

### 13.1 旧行为与实验问题

旧 Pass 在融合前调用控制边迁移逻辑：对于进入 Tail 的 `StreamSwitch` 控制边，迁移为进入 Conv 的控制依赖；
迁移失败才停止融合。当前实现则对 Conv、Tail 和 R 模式 Reshape 上的任意控制边统一拒绝。

本探针只验证以下最小旧行为场景：

```text
StreamSwitch -control-> Add
Conv2D -------------------> Add <--- Const bias
```

Pattern 只匹配 `Conv2D + Add`，Replacement 只返回带 bias 的目标 Conv2D，控制源位于匹配边界外。

### 13.2 隔离方式

- 新增 `docs/feasibility_experiments/f08_control_edge_migration_probe/`；
- 使用独立最小 `PatternFusionPass`，不调用或修改当前 BiasAdd-Conv Pass；
- 不进入生产 CMake 或正式 UT；
- 编译和 gcov 输出均重定向到 `/tmp`；
- 先用无控制边基线证明 Pattern/Replacement 装置本身能够成功替换。

### 13.3 运行结果

独立脚本连续运行两次，退出码均为 0：

```text
baselinePassed=true
control.targetInControl=noop_in_replacementConv1(NoOp)
control.streamSwitchOutControl=noop_in_replacementConv1(NoOp)
control.bridgeInControl=sourceStreamSwitch(StreamSwitch)
control.bridgeOutControl=replacementConv1(Conv2D)
frameworkPathAvailable=true
firstStatus=0
secondStatus=0
```

新框架没有生成直接的 `StreamSwitch -> target Conv`，而是自动生成语义等价的控制桥：

```text
StreamSwitch -> NoOp -> target Conv
```

### 13.4 闸门结论与边界

- 本最小旧行为场景的新框架能力已确认，控制依赖不会因 Tail 替换而丢失；
- 控制边能力闸门通过，可以进入下一步生产代码差异的旧行为预审和定向 UT；
- 本实验不证明任意控制边拓扑均可放行，不能据此直接删除所有控制边限制；
- 本节没有修改当前 Pass、正式 UT、behavior contract、SD、旧账本或三方审计报告。

## 14. 2026-07-30 串行修改记录：控制边 blanket reject

本节在 F-08 能力闸门通过后，只处理当前实现“任意控制边一律拒绝”的旧行为差异。

### 14.1 修改前旧行为复核

| 字段 | 结论 |
| --- | --- |
| 报告问题 | 当前 `BuildPlan()` 只要 Conv、Tail，或 R 模式 Reshape 存在任意入/出控制边就不融合。 |
| 旧代码依据 | 旧 `Fusion()` 在 bias 识别成功后调用 `PatternFusionUtil::LinkControlEdge(biasaddNode, conv)`；该调用把进入 Tail 的 `StreamSwitch` 控制边迁移到 Conv，只有迁移失败才返回失败。旧代码不存在“发现任意控制边即拒绝”的公共检查。 |
| 旧代码行为 | `StreamSwitch -control-> Tail` 不构成拒绝条件；数据条件满足时继续融合，并保持到 Conv 的控制依赖。 |
| 当前代码修改前行为 | `HasUnsafeControlEdges()` 使该图在 Replacement 前返回不融合。 |
| 最小输入图 | `StreamSwitch -control-> Add`，同时 `Conv2D -> Add <- Const bias`。 |
| 应有结果 | 融合；Add 删除；Const bias 连接目标 Conv input2；StreamSwitch 的控制依赖到达目标 Conv。 |
| 新框架能力 | F-08 连续两次证明框架会自动生成 `StreamSwitch -> NoOp -> target Conv` 的等价控制桥。 |
| 预审结论 | 问题真实成立，允许删除当前 blanket reject；未触发“问题不成立则立即暂停”。 |

### 14.2 TDD 证据

RED 阶段把原先“bias Const 控制进入 Conv 时必须拒绝”的测试替换为旧行为最小正例
`p0StreamSwitchTailControlEdgeMustFuse`，并检查：

- Pass 返回 `SUCCESS`；
- Add 删除，目标 Conv2D 存在且带 bias；
- StreamSwitch 保留；
- StreamSwitch 到目标 Conv 存在直接控制边或单个框架 NoOp 桥。

生产代码修改前运行模块 UT：75/76 通过，仅该目标正例失败。实际返回 `GRAPH_NOT_CHANGED`，Add 保留，
证明 blanket reject 确实阻断旧正例。

GREEN 阶段只删除：

- `HasUnsafeControlEdges()` 辅助函数；
- `BuildPlan()` 中针对 Conv、Tail、R Reshape 的统一控制边拒绝分支。

未增加手工控制边迁移代码，由 PatternFusionPass 使用 F-08 已验证的等价 NoOp 桥保持控制依赖。再次运行模块
UT：76/76 通过，其中 BiasAdd-Conv 72 项、相邻 `Conv2dToConv2dV2` 4 项。

### 14.3 修改后旧行为复核与边界

修改后的最小图结果为：

```text
StreamSwitch -> NoOp -> target Conv2D
Const bias ----------------> input2
target Conv2D -------------> 原 Add 下游/图输出
Add 删除
```

`NoOp` 是新框架生成的控制桥，不是新增业务节点要求；外部控制依赖与旧代码的直接迁移语义等价。

本项实际修改：

- `biasadd_conv_fusion_pass.cpp`：删除旧代码不存在的控制边 blanket reject；
- `test_biasadd_conv_fusion_pass.cpp`：用旧行为 StreamSwitch 正例替换原额外拒绝反例，并断言融合结构和控制依赖；
- 本过程报告：记录旧行为预审、F-08 能力依据、RED/GREEN 和修改边界。

本项明确未修改：

- Pattern、Replacement、T/C/R/P 分类和除控制边外的任何检查；
- behavior contract、SD、旧 Pass 分支账本和三方审计报告；
- CMake、相邻 Pass、旧 canndev 代码和其他目录；
- 后续 `DIFF-D-003`～`DIFF-D-010` 或目标图差异。

本项状态：已恢复旧代码明确处理的 StreamSwitch 控制边路径并完成模块回归，等待用户确认后再进入下一项。

## 15. 2026-07-30 串行修改记录：DIFF-D-003 R shape 来源限制

本节只处理当前 R 模式把 `Reshape.input1` 强制限定为非父图 Const `Data` 的旧行为差异。

### 15.1 修改前旧行为复核

| 字段 | 结论 |
| --- | --- |
| 报告问题 | 当前 `AnalyzeBias()` 要求 R shape 来源节点类型必须是 `Data`，其他来源在读取 shape 描述前直接不融合。 |
| 旧代码依据 | 旧 `GetWeightNode()` 的 R 路径只检查 `Conv3D + Add + Reshape`、Reshape 数据输入 rank、bias 常量候选及其 fp16/fp32 dtype；没有检查 `Reshape.input1` 的节点类型。旧 `GetConstOrDataInputs()` 只把直接 Const 和父图 Const 映射 Data 计入常量候选，Variable shape 不会增加候选数量。 |
| 最小输入图 | `Conv3D -> Add <- Reshape(Const bias, Variable shape)`；bias 为 rank1 fp32，shape 描述为静态 rank1 int64；Reshape 只有一个常量候选。 |
| 旧代码结果 | R 检查通过；bias Const 是唯一 weight/常量候选，最终融合。 |
| 当前代码修改前结果 | `shapeType != "Data"` 直接返回不融合。 |
| 应有目标图 | Add 删除；Const bias 连接目标 Conv3D input2；目标 Conv3D 承接 Add 下游/图输出。无消费者的原 Reshape/shape 路径不再影响目标输出。 |
| 预审结论 | 问题真实成立，允许只删除 `Data-only` 来源限制；未触发“问题不成立则立即暂停”。 |

本项没有把所有 shape 来源无条件放行。旧代码明确会把直接 Const 和父图 Const 映射 Data 计入常量候选；在
同时存在 Const bias 时会触发 weight 数量不等于1。因此这两类 shape 来源仍保持不融合。

### 15.2 TDD 证据

新增最小正例 `p0RModeConstBiasVariableShapeMustFuse`，检查：

- Pass 返回 `SUCCESS`；
- Add 删除；
- 目标 Conv3D 保留；
- Const bias 已连接目标 Conv3D input2。

RED 阶段未修改生产逻辑，运行模块 UT：76/77 通过，仅该新增正例失败；实际返回
`GRAPH_NOT_CHANGED`，Add 保留且 Conv3D input2 未连接，证明 `Data-only` 来源限制确实漏掉旧正例。

GREEN 阶段仅调整 R shape 来源分类：

- 直接 Const shape 继续拒绝；
- Data shape 继续检查父图 Const 映射，父图 Const-backed Data 继续拒绝；
- Variable 等其他非 Const 来源不再仅因节点类型被拒绝；
- shape 描述、dtype、Const 读取结果等其他检查维持原状，留待其各自差异项单独处理。

再次运行模块 UT：77/77 通过，其中 BiasAdd-Conv 73 项、相邻
`Conv2dToConv2dV2` 4 项。已有 `p0RModeParentConstShapeMustNotFuse` 和
`p0RParentConstSourceCombinationsMustNotFuse` 继续通过，证明本项没有误放行 Const/Const-backed shape。

### 15.3 修改后旧行为复核与边界

修改后的最小图结果为：

```text
Const bias ----------------------> target Conv3D input2
原 Conv3D 的 x/filter ----------> target Conv3D
target Conv3D -------------------> 原 Add 下游/图输出
Add 删除
Variable shape -> Reshape 路径不再构成融合拒绝条件
```

本项实际修改：

- `biasadd_conv_fusion_pass.cpp`：把 R shape 来源从 `Data-only` 改为旧候选语义；保留 Const 和父图 Const-backed Data 拒绝；
- `test_biasadd_conv_fusion_pass.cpp`：新增 Variable shape 最小旧正例并断言目标结构；
- 本过程报告：记录旧行为预审、RED/GREEN 和修改边界。

本项明确未修改：

- Pattern、Replacement、T/C/P 分类和 R 的 bias rank/dtype/权重读取检查；
- R shape 的静态描述、int32/int64 和 Const 读取检查（归属其他差异项）；
- behavior contract、SD、旧 Pass 分支账本和三方审计报告；
- CMake、相邻 Pass、旧 canndev 代码和其他目录；
- `DIFF-D-004`～`DIFF-D-010` 或目标图差异。

本项状态：`DIFF-D-003` 已恢复最小旧正例并完成模块回归，等待用户确认后再进入下一项。

## 16. 2026-07-30 串行核查记录：DIFF-D-004 Add rank 限制

| 字段 | 结论 |
| --- | --- |
| 最小合法图 | `Conv2D` 输出 `[1,28,28,64]`，`Add.input1` 为 Const bias `[1,1,1,1,64]`；按旧 Add 静态广播推导，Add 输出为 `[1,1,28,28,64]`。 |
| 旧代码结果 | 旧 Pattern 接受 `Conv2D + Add`；高维 bias 有至少四个 `dim==1` 时规范化为 `[64]`，不检查 Add 输出 rank，随后连接 Conv input2 并删除 Add。 |
| 当前代码结果 | `AddBroadcastCanPreserveOutputRank()` 因 bias rank5 大于 Conv output rank4 而拒绝，原图保持。 |
| 差异判断 | 新旧融合决定不同，但删除检查会使融合前输出 rank5、融合后输出 rank4，外部结构不等价。该检查满足新增检查准入3，不作为需要恢复的旧行为缺口。 |
| UT 修订 | `conv2dMultiDimAddBroadcastMustNotFuse` 的 Add 输出描述已由错误的 rank4 修正为真实广播结果 rank5；生产逻辑未修改。 |
| 验证 | `CCACHE_DIR=/tmp/biasadd_conv_ccache cmake --build build --target nn_op_graph_ut -j 16`：77/77 通过，其中 BiasAdd-Conv 73/73、相邻 Pass 4/4；`git diff --check` 通过。 |
| 状态 | 已关闭。保留当前 rank 限制；未来若要恢复旧融合决定，必须先解决目标图输出 rank 不等价。 |

本项明确未修改生产代码、行为合同、SD、旧账本、CMake、相邻 Pass或旧 canndev 代码。

## 17. 2026-07-30 串行核查记录：DIFF-D-005 strides/pads 限制

| 字段 | 结论 |
| --- | --- |
| 报告问题 | 当前 `HasRequiredConvAttrs()` 要求源 Conv 同时存在 `strides` 和 `pads`，缺少任一属性时不融合。 |
| 旧代码依据 | 旧 Pass `.cc` 不读取或检查 `strides`、`pads`；旧实现复用原 Conv，因此没有重建节点所需的属性完整性问题。 |
| 当前 IR 依据 | CANN 9.0.0 的 Conv2D、DepthwiseConv2D、Conv3D 算子定义均将 `strides`、`pads` 声明为 `REQUIRED_ATTR`，没有可替代的默认值。 |
| 当前目标图构造 | Replacement 通过 `CompliantNodeBuilder` 重建同类型 Conv，并把 `strides`、`pads` 声明为 required；`CopyConvAttrs()` 必须从源 Conv 复制两者。源属性缺失时，无法得到语义确定且符合 IR 的目标 Conv。 |
| 准入判断 | 满足新增检查准入2：不检查会导致合法目标 Conv 无法构造，属于 `FRAMEWORK_BLOCKER`，不是为了实现方便增加的普通业务拒绝。 |
| 处理 | 保留 `HasRequiredConvAttrs()`，不修改生产代码；不扩展到属性取值范围、长度或其他可选属性检查。 |
| UT | 现有 `p0ConvRequiredAttrMissingMustNotFuse` 构造缺少 required attrs 的源 Conv，验证 `GRAPH_NOT_CHANGED`、Add 和 Conv 均保留；定向运行 1/1 通过。 |
| 状态 | 已关闭。DIFF-D-005 从候选阻塞更新为已确认 IR 构图必要条件。 |

本项明确未修改生产代码、UT、行为合同、SD、旧账本、CMake、相邻 Pass或旧 canndev 代码。下一项从 `DIFF-D-006` 开始继续串行预审。

## 18. 2026-07-30 串行核查记录：DIFF-D-006 原 Conv 图输出限制

| 字段 | 结论 |
| --- | --- |
| 报告原判断 | 当前实现显式拒绝原 Conv output0 直接作为图输出；此前认为旧 `CheckParam` 没有图输出专门检查，因此登记为 `EXTRA/UNRESOLVED`。 |
| 旧代码依据 | 旧 `CheckParam()` 在融合前检查 `conv->GetOutDataNodes().size() > 1` 并返回 `NOT_CHANGED`。旧计算图把图输出连接到 `NetOutput` 数据节点；当原 Conv 和 Tail 同时作为图输出时，Conv output0 的直接数据消费者至少为 Tail 和 `NetOutput` 两个。 |
| 旧代码结果 | 不融合。该场景已被旧 Pass 的“Conv 多数据消费者”条件覆盖，不需要另有名为“图输出”的分支。 |
| 当前代码结果 | `BuildPlan()` 先要求 Conv output0 只有 Tail 一个消费者；图输出带来的 `NetOutput` 会使该条件失败。后续边界输出循环再次拒绝原 Conv output0，只是同一旧边界的二次保护。 |
| 新框架能力判断 | 不需要让 Replacement 承接这两个输出，因为旧行为本身拒绝该输入图。即使只看目标语义，原 Conv 图输出是未加 bias 的值，而 Tail 图输出是加 bias 后的值；单个带 bias 目标 Conv 的一个输出不能同时等价表示两者。 |
| 最终处置 | DIFF-D-006 作为旧行为差异不成立，状态改为 `MATCH/CLOSED`。按“问题不成立立即暂停”的规则，不删除当前检查，不修改生产代码。 |

本项明确未修改生产代码、UT、行为合同、SD、旧账本、CMake、相邻 Pass或旧 canndev 代码。只更正了三方审计中的问题分类，并记录当时的旧行为预审结论；随后按串行流程进入 `DIFF-D-007`。

## 19. 2026-07-30 串行修改记录：DIFF-D-007 描述完全一致限制

### 19.1 旧行为预审与最小图

| 字段 | 结论 |
| --- | --- |
| 报告问题 | 当前 `BuildPlan()` 原先要求 Tail input0 的 shape、origin shape、dtype、format、origin format 与原 Conv output0 完全一致；旧 `.cc` 没有该检查。 |
| 最小输入图 | `x/filter -> Conv2D -> Add/BiasAdd`，Conv output0 描述为 NHWC，Tail input0 描述为 NCHW；shape 和 dtype 保持相同。 |
| 旧代码结果 | 除该描述差异外，旧 Pass 的融合前置条件满足，继续把 bias 接入 Conv input2、删除 Tail，并由 Conv 承接 Tail 下游。 |
| 当前修改前结果 | 额外的五项描述完全相等检查返回不融合。 |
| 应有目标图 | 原 Conv 的 x/filter 输入保持；bias 源连接 Conv 逻辑 input2；Conv 带 bias 语义；Conv 承接原 Tail 下游；Tail 删除。目标 Conv output0 使用原 Conv output0 描述。 |
| 预审结论 | 问题真实成立。旧代码没有该拒绝条件，且需要先验证它是否是新框架构图必要条件；未把它保留为新的业务限制。 |

### 19.2 F-09 构图能力证据

隔离探针位于 `docs/feasibility_experiments/f09_description_compatibility_probe/`，不调用生产 Pass，不进入 CMake 或正式 UT。探针分别构造：

```text
源图：Conv output0 = NHWC，Add/BiasAdd input0 = NCHW
目标图：x/filter/bias -> Conv2D(has_bias=true)，output 使用原 Conv output0 描述
```

在当前 CANN 9.0.0 IR 下运行结果为：

```text
sourceValid=true, replacementValid=true
```

因此，Tail input0 与 Conv output0 的五项描述完全相等不是目标 Conv 合法构造的必要条件。该探针只关闭当前额外相等性检查，不扩大或缩小旧融合白名单。

### 19.3 TDD 红/绿证据

新增正式 UT：`BiasaddConvFusionPassTest.conv2dTailInputDescMismatchMustFuse`。

- RED：保留旧实现的相等性检查时，新增用例不融合；模块 UT 为 `77 passed, 1 failed`，唯一失败为该用例。
- 修改：删除 `DescsCompatible` 五项完全相等判断及其辅助函数；没有改变 Pattern、T/C/R/P 分类、其他描述可读性检查、Add rank、属性复制或端口映射。
- GREEN：该定向用例通过；完整当前 UT 为 `78/78 passed`（BiasAdd-Conv 74 项、相邻 `Conv2dToConv2dV2` 4 项）。
- `git diff --check` 通过。

### 19.4 修改边界与最终处置

本项实际修改：

- `op_graph/fusion_pass/biasadd_conv_fusion_pass.cpp`：删除旧代码不存在、且被 F-09 证明非构图必要的 Tail/Conv 五项描述完全相等拒绝；删除随之不再使用的比较辅助函数。
- `tests/ut/op_graph/test_biasadd_conv_fusion_pass.cpp`：增加描述不一致仍融合的最小正例，并检查 Tail 删除、Conv 保留和输出描述。
- `docs/feasibility_experiments/f09_description_compatibility_probe/`：保存隔离探针源码、脚本和结果说明。

明确未修改：

- behavior contract、SD、旧 Pass 分支账本和需求追踪基线；
- `DIFF-D-008`～`DIFF-D-010`、目标图 `DIFF-T-002`～`DIFF-T-004`；
- CMake、相邻 Pass、旧 canndev 代码和其他目录。

最终状态：`DIFF-D-007 = FIXED / MATCH / CLOSED`。修改后已恢复旧 Pass 在该边界上的融合决定；下一项仍需按“旧代码预审 → 单项证据 → 单项修改”流程处理，不因本项结果自动放行其他描述或 R 模式检查。

## 20. 2026-07-30 串行修改记录：DIFF-D-008 R shape 描述限制

### 20.1 四项旧行为预审

| 子项 | 旧 Pass 行为 | 当前实现修改前 | 结论 |
| --- | --- | --- | --- |
| shape 静态性 | R 路径只检查 Reshape 数据输入 rank；不检查 shape input 的静态维度或未知维度 | `IsStaticDesc(shapeDesc, true)` 拒绝未知维度，并且 Replacement 的所有 boundary input 统一要求静态 | 真实过严；允许 shape 描述含未知维度，但仍要求描述可读、非空且能作为边界输入使用 |
| shape dtype | 旧 `.cc` 不显式读取 shape dtype；旧仓 Reshape 定义要求 shape 为 int32/int64 | 当前检查 int32/int64 | 属于算子输入合法性（LEGALITY），不扩大合法输入图范围，保留 |
| shape Const 读取 | R 分支先把 Reshape 的常量权重纳入 `weights`；bias + Const/Const-backed shape 会使权重数量不再唯一并拒绝 | 直接 Const、父图 Const-backed Data 或可读 Const shape 被拒绝 | 与旧单一权重候选边界一致，保留 |
| Reshape output 描述 | 旧 `.cc` 不读取 Reshape output0 描述；单输出 R 只删除 Add，Reshape 不再参与目标计算 | 所有 R Pattern 在 BuildPlan 阶段都要求 Reshape output0 描述可读 | R single 真实过严；R double 保留该条件，因为 target Reshape 仍是外部旁路的一部分 |

### 20.2 F-10 构图证据

隔离探针位于 `docs/feasibility_experiments/f10_r_shape_desc_probe/`，不调用生产 Pass，不进入 CMake 或正式 UT。结果为：

```text
dynamicShapeSource=true, dynamicShapeSingle=true, dynamicShapeDouble=true,
missingReshapeOutputSource=true, missingReshapeOutputSingle=true
```

这证明：

- 动态 shape 描述下，R single 和 R double 的目标图都能构造并通过 `InferShape`；
- Reshape output 描述缺失时，R single 的目标 Conv 仍能构造；
- R double 仍必须有可恢复的 Reshape output 描述，因为旁路属于目标图。

### 20.3 TDD 红/绿证据

新增正式 UT：

- `p0RModeDynamicShapeDescMustFuse`；
- `p0RModeMissingReshapeOutputDescMustFuse`。

RED 阶段（保留原统一限制）：80 项中 78 项通过，新增两项均因 `GRAPH_NOT_CHANGED` 失败。

GREEN 阶段只调整 D-008 对应路径：

- `IsStaticDesc` 支持仅对 R shape 边界放行未知维度；其他描述仍按原静态检查；
- Replacement 只对 R shape boundary input 允许未知维度；
- R single 在 Reshape output 不可读时回退使用 Add.input1 描述进行 bias/rank 判断；
- R double 仍要求 Reshape output 描述可读；
- shape dtype int32/int64 检查保留；Const-readable shape 的拒绝保留。

修改后模块 UT：`80/80 passed`，其中 BiasAdd-Conv 76 项、相邻 `Conv2dToConv2dV2` 4 项。
`git diff --check` 通过。

### 20.4 修改边界与最终处置

本项实际修改：

- `op_graph/fusion_pass/biasadd_conv_fusion_pass.cpp`：仅放宽 R shape 的未知维度描述和 R single 的 Reshape output 描述读取；保留 dtype、Const 候选、bias rank/dtype、R double 旁路描述等条件。
- `tests/ut/op_graph/test_biasadd_conv_fusion_pass.cpp`：增加两个旧行为正例，均检查 Add 删除和目标 Conv 保留。
- `docs/feasibility_experiments/f10_r_shape_desc_probe/`：保存隔离构图及 InferShape 结果。

明确未修改：

- behavior contract、SD、旧 Pass 分支账本；
- DIFF-D-009、DIFF-D-010 和目标图 DIFF-T-002～DIFF-T-004；
- shape dtype 合法性、Const/父图 Const 来源边界、R bias rank/dtype 检查；
- CMake、相邻 Pass、旧 canndev 代码和其他目录。

最终状态：`DIFF-D-008 = FIXED / SPLIT / CLOSED`。静态性和 R single output 描述的过严限制已按旧行为恢复；dtype 与 Const 读取分别以合法性和旧权重数量证据保留；R double output 描述作为旁路构造必要条件保留。

## 22. 2026-07-30 串行核查记录：DIFF-D-010 Conv input0/input1 限制

### 22.1 旧代码预审

旧 Pass `CheckParam`（旧 `.cc` 262–288 行）只拒绝 Conv 数据输入总数为 0 的图，没有分别检查 input0（x）和 input1（filter）。因此，若一个非完整 Conv 仍有另一个数据输入，并且其余 BiasAdd/Add、bias 来源和消费者条件满足，旧控制流会继续尝试融合；这说明当前 `BuildPlan` 的“两个端口都必须有来源”不是旧 `.cc` 的同等功能检查。

这条旧行为不能被解释为“缺 filter 是旧 Pass 的推荐合法正例”。旧算子定义只把它确认成不完整的 Conv 输入图；旧代码行为证据和算子合法性在这里分别记录，不混为同一结论。

### 22.2 F-11 隔离验证

新增隔离探针：`docs/feasibility_experiments/f11_required_conv_inputs_probe/`。探针不调用生产 BiasAdd-Conv Pass，也不进入 CMake/正式 UT，运行产物写入 `/tmp`。

探针分别构造缺 input0 和缺 input1 的源图，并用一个 input0/input1 均为 required 的 Pattern 观察 `MeetRequirements`：

```text
missingInput0: sourceBuilt=true, patternRejectedBeforeMeet=true,
  meetCount=0, replacementCount=0, targetGraphBuilt=true,
  targetBothRequiredInputsConnected=false, targetInferStatus=1343225857
missingInput1: sourceBuilt=true, patternRejectedBeforeMeet=true,
  meetCount=0, replacementCount=0, targetGraphBuilt=true,
  targetBothRequiredInputsConnected=false, targetInferStatus=1343225857
```

结果含义：测试构图器可以保存不完整源图和分配目标节点对象，但 Pattern 没有进入
`MeetRequirements`；手工创建的目标 Conv 缺少任一必选输入时，`InferShape` 失败，不能形成合法可推导的目标图。

当前 CANN 9.0.0 IR 的三类目标 Conv 均把 `x`、`filter` 定义为必选输入：

- `Conv2D`：`nn_calculation_ops.h:992–1004`；
- `DepthwiseConv2D`：`nn_calculation_ops.h:403–414`；
- `Conv3D`：`nn_calculation_ops.h:1423–1435`。

### 22.3 处置

`DIFF-D-010` 标记为 `FRAMEWORK_BLOCKER / NO_ACTION / CLOSED`：

- 不修改生产 Pass；
- 不修改 behavior contract、SD、旧行为账本或正式 UT 期望；
- 保留当前 Pattern 的 required input0/input1 和 `BuildPlan` 防护；
- 保留既有正式 UT `p0ConvMissingFilterMustNotFuse`，其验证的是当前新框架对不完整 Conv 的安全拒绝；
- F-11 增加了 input0/input1 两个方向的可复核证据。

该处置只解决“当前新框架能否构造合法目标图”的阻塞，不把旧 Pass 对不完整图的继续尝试扩大为新的业务拒绝白名单，也不新增其他 Conv 输入限制。

## 21. 2026-07-30 串行核查记录：DIFF-D-009 R 输出与消费者限制

### 21.1 旧代码预审

旧 Pass 的唯一 Pattern 只约束 `Conv -> BiasAdd/Add`，没有把 R 的 `Reshape` 声明为匹配节点，也没有检查 Reshape 的数据消费者数量或图输出数量。R 分支只从 `Add.input1` 的来源识别 Reshape，成功路径移除 Add；因此：

- Reshape 没有旁路时，旧 Pass 仍进入融合；
- Reshape 还有其他消费者或是图输出时，旧 Pass 也没有额外拒绝条件，旁路不属于 Add 删除之外的融合决策。

### 21.2 当前 single/double 实际验证

当前实现将 R 分成两个 Pattern 变体：

- single：只暴露 Add 输出，适用于 Reshape 没有外部旁路；
- double：按 Add、Reshape 顺序暴露两个输出，适用于 Reshape 有其他消费者或图输出。

F-06 实际运行结果：

```text
singleOutputControl: run=notChanged(1343242304), match=rejectedAsNonSelfContained, graph=unchanged
multiOutputPattern: run=success, boundaryOutputs=2, tail=removed, convPath=correct, reshapePath=preserved, values=preserved, sources=preserved
frameworkPathAvailable=true
```

这表明有旁路时 single 本身不能匹配，但 double 能保持旁路；该行为是框架 Pattern 自包含性要求，不是把旧融合白名单改成拒绝。

正式当前 Pass UT 结果：

- `p0RModeDirectConstBiasDataShapeMustFuse`：R single 成功，Add 删除，Conv3D 保留并接收 bias input2；本次运行观察到无旁路的内部 Reshape 不再保留，合同已明确死节点是否清理由后续清理处理，不把该内部节点存留作为本 Pass 的新功能条件；
- `p0RModeReshapeMultiConsumerMustFuse`：R double 成功，Add 删除，其他消费者仍连接等价 Reshape，共享 bias/shape 来源保持；
- 当前模块 UT：`80/80 passed`。

### 21.3 处置

本项未修改生产代码、behavior contract、SD、旧账本、CMake 或相邻 Pass。`DIFF-D-009` 标记为 `IMPLEMENTATION_ONLY / NO_ACTION / CLOSED`：single/double 的数量和消费者判断只负责选择能够表达目标外部结构的 Pattern，未证明存在旧正例的最终漏融合，也未新增业务拒绝条件。

R single 的死 Reshape 节点存留差异和 R double 重建 Reshape 的未列属性，继续分别登记为 `DIFF-T-003`、`DIFF-T-004`，不在 D009 中提前处置。

## 23. 2026-07-30 串行核查记录：DIFF-D-012 统一静态 TensorDesc 门槛

### 23.1 旧代码预审

旧 Pass 没有对 x、filter、offset_w 或 Variable bias 设置统一的“所有 TensorDesc 维度必须静态”门槛。静态/未知 shape 检查只出现在各自的 bias 分支：C 高维 bias 拒绝 `-1/-2`，P 的直接 Data 要求 rank1 且唯一维不能为 `-1/-2`，R 检查 Reshape 数据输入 rank；Variable 路径使用 Variable 的输出描述，不套 C 的 shape 规则。

但旧 Pass 的 C 一维 bias 需要读取 Conv 输出 OriginShape/OriginFormat 来确定 Cout，且旧融合阶段明确要求候选 Conv/Tail/偏置描述可取得（对应 `OLD-D-016`～`018`、`OLD-D-049`～`054`）。因此“去掉统一静态门槛”不能等价于“接受空的或不可读取的 Conv 输出描述”。

### 23.2 F-12 构图与 Pattern 证据

隔离探针位于 `docs/feasibility_experiments/f12_static_desc_usage_probe/`，不调用生产 Pass，不进入 CMake，产物只写入 `/tmp`。目标 Conv 直接使用带未知维度的 x、filter、bias 或 offset_w 描述时，均能 `BuildAndInfer` 成功；R 动态 Reshape output 也能构造并通过 `InferShape`。最小 Pattern 探针得到：

```text
dynamicInputPattern: sourceBuilt=true, status=1343225857, meetCount=1
```

这里 `meetCount=1` 证明动态 x 能进入 Pattern/MeetRequirements；隔离 Pass 的 `Replacement` 故意返回空图，所以 `GRAPH_FAILED` 不是目标图构造结论。

正式 Pass 的动态 x UT 曾因新框架建图后 Conv output0 描述变为空而返回 `GRAPH_NOT_CHANGED`。尝试用 Tail output 描述回退会使既有 `p0ConvOutputDescMissingMustNotFuse` 反例误融合，已撤回该回退。该结果确认：Conv output 描述仍是本 Pass 的必要使用点，不能为恢复动态边界而整体放宽。

### 23.3 最小修改与验证

本项只做按使用点拆分：

- `IsStaticDesc`/`ReadDesc`/`GetBoundaryInputDesc` 增加“允许未知维度”的局部参数；
- x、filter、offset_w 和通用边界描述在读取时允许保留旧代码未统一拒绝的未知维度；
- Variable bias 在 Replacement 中不再因空 shape 被统一边界门槛提前拒绝；
- C/R/P 的旧分支 shape 规则、非空描述要求、Conv output 描述要求保持；
- 未恢复一个无法取得 Conv output 描述的动态 x C 正例，避免改变旧 `OLD-D-052/054` 的描述缺失拒绝边界。

正式 `conv/conv2d_v2` 模块 UT 结果：`80/80 passed`（BiasAdd-Conv 76 项，相邻 Conv2dToConv2dV2 4 项）；`git diff --check` 通过。

### 23.4 处置结论

`DIFF-D-012 = FIXED / SPLIT / CLOSED`。

本项没有删除静态 TensorDesc 门槛，也没有增加旧代码不存在的业务拒绝条件；只是把原先统一施加在所有边界上的静态维度检查拆到实际使用点。Conv output、必要描述可读性、C/R/P/Variable 分支的旧 shape 限制继续生效。behavior contract、SD、旧行为账本和 CMake 未修改。
