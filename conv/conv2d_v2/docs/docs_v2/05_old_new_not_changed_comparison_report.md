# BiasAdd-Conv 新旧代码 `NOT_CHANGED`/拒绝行为对比报告

## 1. 报告目的

本文回答两个问题：

1. 旧 Pass 的 18 个显式 `NOT_CHANGED` 在新 `PatternFusionPass` 中分别落在什么位置；
2. 为什么从源码表面看，新代码既可能显得“拒绝更少”，又可能显得“拒绝更多”。

本文只比较会影响“候选是否融合”的行为，不比较旧 API 与新 API 的写法，也不修改生产代码、UT、合同或 SD。

## 2. 固定证据

### 2.1 旧代码

- 仓库：`canndev`
- 提交：`f2bab1800e1e50381fdf84ec9b120483687d1382`
- 文件：`ops/built-in/fusion_pass/graph_fusion/ai_core/biasadd_conv_fusion_pass.cc`
- SHA-256：`b043712a77956c89ed199648397691ed8ee60e72648bdce59e7543086b7dd26d`
- 辅助清单：`03_old_pass_not_changed_paths.md`

### 2.2 新代码

- 文件：`conv/conv2d_v2/op_graph/fusion_pass/biasadd_conv_fusion_pass.cpp`
- 比较对象：当前工作区版本
- 已有映射：`04_old_not_changed_mapping_and_requirement_audit.md`

## 3. 先固定正确的计数口径

### 3.1 源码位置数量不能直接代表拒绝行为数量

当前静态统计如下：

| 统计对象 | 数量 | 含义 |
|---|---:|---|
| 旧代码显式 `return NOT_CHANGED` | 18 | 旧源码返回位置，不是18种封闭负向图 |
| 旧代码 `NOT_CHANGED` 状态透传位置 | 2 | 只透传下层结果，不增加拒绝原因 |
| 新代码 `return RejectRequirement(...)` 调用点 | 68 | 判断阶段的具体失败出口；同一原因可在多个模式重复出现 |
| 新代码 `MeetRequirements()` 直接 `return false` | 1 | `BuildPlan()` 已经完成实际判断，入口函数只汇总结果 |
| 新代码 Replacement `return nullptr` | 8 | 构造目标图失败，不等价于旧代码的业务 `NOT_CHANGED` 条目 |

因此以下两种比较都不成立：

```text
18 个旧 return NOT_CHANGED
    对比
1 个 MeetRequirements 直接 return false
```

也不能简单比较：

```text
18 个旧 return NOT_CHANGED
    对比
68 个 RejectRequirement 调用点
```

第一种比较遗漏了 Pattern、`BuildPlan()`、`AnalyzeBias()` 和 `NormalizeConstShape()`；第二种比较把重复分支、新框架构图检查和额外检查全部当成了独立业务条件。

### 3.2 新框架中的三层拒绝

```text
Pattern 不匹配
    -> 不产生 MatchResult，MeetRequirements 不会被调用

Pattern 匹配成功，但 BuildPlan/AnalyzeBias 返回 false
    -> MeetRequirements 返回 false，不进入 Replacement

MeetRequirements 通过，但 Replacement 返回 nullptr
    -> 目标图构造失败，框架不完成替换
```

旧框架则区分 `NOT_CHANGED`、`FAILED`、`PARAM_INVALID` 等状态。新 `MeetRequirements` 只有布尔结果，因此部分旧 `FAILED/PARAM_INVALID` 在新代码中也表现为 `false`。这会让新代码表面上的“拒绝位置”增多，但不一定增加新的业务负例。

## 4. 旧 18 项与新实现逐项对照

| 旧编号 | 旧代码宏观条件 | 新代码落点 | 数量表象 | 功能判断 |
|---|---|---|---|---|
| NC-001 | 已解析的 bias weight 对象为空 | `AnalyzeBias()` 的 Const Tensor 读取；按 R、直接 Const、Const-backed Data 分别处理 | 旧1处在新代码中拆成多处 | 旧拒绝已保留；新代码还混入 payload 完整性要求，额外部分见 EXTRA-004 |
| NC-002 | 非一维 Const bias 出现旧框架未知维度 | `NormalizeConstShape()` | 基本一处，但当前谓词覆盖所有负数 | 旧 `-1/-2` 拒绝已保留；更宽的负数拒绝属于 EXTRA-001 |
| NC-003 | 非一维 Const bias 中值为1的维度少于4 | `NormalizeConstShape()` | 一对一 | 已保留 |
| NC-004 | Conv2D/DepthwiseConv2D 一维 bias 长度不等于 Cout | `NormalizeConstShape()` | 一对一 | 已保留 |
| NC-005 | Tail.input1 没有 bias 来源 | 普通/R Pattern 固定 input1；`BuildPlan()` 再检查边界端口 | 可能看似少，也可能看似多 | Pattern 不匹配时没有显式 `false`；防御性检查又产生多个调用点，宏观拒绝已保留 |
| NC-006 | Variable bias 配合 Add | `AnalyzeBias()` | 一对一 | 已保留 |
| NC-007 | Conv3D+Add 的 input1/Reshape 链路缺失 | R Pattern 固定拓扑；`AnalyzeBias()`、`BuildPlan()` 再检查 | 旧1处在新代码中分散 | 宏观拒绝已保留 |
| NC-008 | R 路径 Reshape 描述不可取得 | `BuildPlan()` 的捕获节点/描述读取 | 与 FW-002 合并 | 已保留“无法读取必要 Reshape 信息则不融合”；新框架边界读取属于 FW-002 |
| NC-009 | R 的 Reshape 数据输入不是一维 | `AnalyzeBias()` 的 R bias Tensor rank 检查 | 与静态/正维检查合并 | rank1 拒绝已保留；“必须正维且描述完整”中的扩大部分属于 EXTRA-001 |
| NC-010 | R 选出的 bias 候选不是 fp16/fp32 | `AnalyzeBias()` | 一对一 | 已保留 |
| NC-011 | P 的直接 Data bias 不是一维 | `AnalyzeBias()` | 一对一 | 已保留 |
| NC-012 | P 的唯一维度为旧框架未知维度 | `AnalyzeBias()` | 一处，但当前使用 `<0` | `-1/-2` 已保留；其他负数也被拒绝时属于 EXTRA-004 |
| NC-013 | 普通路径解析出的 weight 数量不等于1 | 新代码按固定语义端口识别 bias，并用 Const 读取、来源分类及 R shape 限制共同表达 | 没有同名、同形态检查，表面显得“少” | 不能按 API 名称判断遗漏；具体图结果由来源分类决定。R shape Const 等场景由 EXTRA-002 形成当前拒绝 |
| NC-014 | Const shape 调整任一环节未成功 | `BuildPlan/AnalyzeBias` 汇总 `NormalizeConstShape()` 失败 | 旧、新均为汇总点 | 不应当再算一个独立图条件；旧格式失败也由该汇总路径转成不融合 |
| NC-015 | 没有可连接到 Conv input2 的有效 bias 来源 | `AnalyzeBias()` 多个来源分支 | 旧1处在新代码中拆成多处 | 旧拒绝已保留；部分来源完整性限制属于 EXTRA-004 |
| NC-016 | Conv 输出有一个以上数据消费者 | Pattern 自包含约束；`BuildPlan()` 再检查消费者 | Pattern 隐式排除加一处防御检查 | 已保留 |
| NC-017 | Conv 完全没有数据输入 | Pattern 要求 x/filter；`BuildPlan()` 区分“两个都缺失”和“只缺一个” | 旧1项被拆成 OLD-NC-017 与 FW-004 | “完全无输入”已保留；“只缺 x 或 filter”是目标 Conv 必选输入导致的 FW-004 |
| NC-018 | Conv input2 已有 bias | 无 bias Pattern；`BuildPlan()` 再检查 input2 | Pattern 隐式排除加一处防御检查 | 已保留 |

结论：按“最终是否融合”而不是按返回语句数量看，旧 NC-001～NC-018 均能在当前新代码中找到决策落点。这里的“找到落点”只表示旧条件没有因换框架而消失，不代表与其同一行组合出现的 `EXTRA-*` 条件已经获得旧代码依据。

## 5. 为什么新代码看起来拒绝更少

### 5.1 只看 `MeetRequirements()` 函数体会漏掉真实判断

`MeetRequirements()` 自身只有一个拒绝出口：

```cpp
if (!BuildPlan(matchResult, plan)) {
    return false;
}
```

实际判断在 `BuildPlan()`、`AnalyzeBias()` 和 `NormalizeConstShape()` 中。因此不能把这一处理解为新代码只有一个拒绝条件。

### 5.2 Pattern 会在调用判断函数前排除图

Tail 输入缺失、R 拓扑缺失、Conv 额外消费者、Conv 已有 bias 等图，可能根本不产生 `MatchResult`。这种情况下没有 `return false` 日志，但最终结果仍是不融合。

对应旧项主要包括 NC-005、NC-007、NC-016、NC-017、NC-018。

### 5.3 新 API 把旧的 weight 枚举改成固定语义端口

旧 NC-013 使用 `GetWeights(...).size() != 1`。新实现从 Tail.input1 或 Reshape.input0 取得语义 bias，不复刻旧 API，因此源码中没有相同的 `weights.size()` 判断。

这属于实现表达合并，不能仅凭缺少同名代码判定旧拒绝丢失。是否等价必须用具体图比较：旧代码是否融合、新代码是否融合，以及 bias 最终来自哪个端口。

### 5.4 汇总返回不是独立条件

NC-014 只是把 shape 调整失败统一转换为 `NOT_CHANGED`。如果只数独立谓词，新代码不会为它重新发明一个业务检查；它仍作为上层汇总日志存在。

## 6. 为什么新代码看起来拒绝更多

### 6.1 一个旧返回点被按 T/C/R/P 和失败位置拆开

旧 NC-001、NC-005、NC-007、NC-013、NC-015 等返回点覆盖多个运行分支。新代码为了明确边界端口和诊断原因，在不同模式分别检查，所以一个旧编号会出现在多个 `RejectRequirement` 调用点。

这只增加源码出口数量，不一定增加被拒绝的输入图。

### 6.2 新布尔接口合并了旧状态类型

旧代码中的以下结果都表示融合未完成，但状态不同：

- `NOT_CHANGED`：候选不满足融合条件；
- `FAILED`：平台、描述、控制边或改图操作失败；
- `PARAM_INVALID`：候选对象非法；
- Pattern 不匹配：根本不进入 Fusion。

新判断阶段只能返回 `true/false`。捕获节点失败、边界读取失败等旧式失败状态会表现为 `false`，因此新代码的拒绝调用点自然多于旧代码的18个显式 `NOT_CHANGED`。

### 6.3 新框架必须在 Replacement 前确认目标图可构造

当前代码登记了4类 `FW-*`：

| 编号 | 新框架检查 | 为什么旧 `NOT_CHANGED` 中没有 |
|---|---|---|
| FW-001 | 目标 Conv 必需的 `strides/pads` 可取得 | 旧代码原地修改 Conv，不重建 Conv |
| FW-002 | capture、边界端口、描述及输出元数据可解析 | 旧 API 和新 Pattern 边界模型不同 |
| FW-003 | R single/double 输出数量及 Reshape 旁路可保持 | 旧代码删除 Add，并未用 replacement 输出列表重建子图 |
| FW-004 | 目标 Conv 的 x/filter 两个必选输入都存在 | 旧代码只检查至少有一个数据输入；新目标 IR 不能合法缺少任一必选输入 |

这些检查会增加拒绝出口。其中 FW-001、FW-003、FW-004 可能使某些不完整图比旧代码更早停止，但其理由是新框架无法构造要求的合法目标图，不应伪装成旧业务条件。

### 6.4 当前代码还存在6类 `EXTRA-*`

| 编号 | 当前额外拒绝 | 对“拒绝更多”的影响 |
|---|---|---|
| EXTRA-001 | 统一 TensorDesc、shape、format、负维/正维门槛 | 可能拒绝旧代码未检查的描述或维度组合，是真正的收紧候选 |
| EXTRA-002 | R shape 来源、Const-backed、dtype、可读 Const 限制 | 可能改变旧 R 路径的来源边界，是真正的收紧候选 |
| EXTRA-003 | Add 广播不得提高输出 rank | 会拒绝旧代码可能执行、但融合前后输出 rank 不等价的图；属于有具体等价性理由的新增保护，不是旧检查 |
| EXTRA-004 | Data 父节点解析、Const payload、意外 Const 状态、零维等限制 | 可能拒绝旧代码没有显式检查的输入，是真正的收紧候选 |
| EXTRA-005 | 原 Conv output 同时为边界图输出时拒绝 | 在标准图中通常已由旧“Conv 多消费者”拒绝覆盖；当前检查多为二次保护，需按具体图判断是否扩大集合 |
| EXTRA-006 | 平台查询失败时返回 `false` | 旧代码同样停止融合但返回 `FAILED`；融合/不融合结果不变，主要是状态表达差异 |

`EXTRA-*` 表示“旧18项不能直接证明的当前检查”，不是已经批准的旧行为。它们解释了新代码为什么可能在真实输入集合上拒绝更多图。

## 7. 68个新拒绝调用点的组成

按标签是否出现在调用点中统计如下。一个调用点可以同时带多个标签，因此各行不能相加得到68：

| 标签种类 | 被调用点引用次数 | 独立编号数量 |
|---|---:|---:|
| `OLD-NC-*` | 20 | 15 |
| `PATTERN-NC-*` | 4 | 5（另有 Pattern 构造处注释） |
| `AGGREGATE-NC-*` | 3 | 1 |
| `FW-*` | 28 | 4 |
| `EXTRA-*` | 26 | 6 |

旧编号在显式调用点中的独立数量不是18，是因为 NC-005、NC-007 等主要由 Pattern 表达，NC-014 是汇总编号；NC-016～NC-018 同时保留了 Pattern 注释和防御性判断。

## 8. 最终结论

1. **不能认为新代码少实现了旧18项拒绝。** 当前18项均有 Pattern、判断函数或汇总点落位。
2. **不能因为新代码有68个拒绝调用点，就认为新增了50种业务负例。** 大量调用点来自模式拆分、重复防御和新框架元数据检查。
3. **新代码确实存在比旧代码更多的拒绝候选。** 应重点审查的是6类 `EXTRA-*`，而不是68这个源码数量。
4. **4类 `FW-*` 必须按目标图能否构造判断。** 能证明为必需条件的保留；不能证明的不能反向写成业务需求。
5. **后续修改必须按最小输入图逐项进行。** 每次记录旧结果、新结果和目标图；不能按 `return` 数量批量删除或增加检查。

因此，“新代码拒绝更少”和“新代码拒绝更多”并不矛盾：

- “更少”通常是只看某个函数、忽略 Pattern 和辅助判断造成的源码表象；
- “更多”一部分是新框架表达和状态合并造成的源码表象，另一部分则来自 `EXTRA-*` 所代表的真实收紧候选。

