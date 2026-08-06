# BiasAdd-Conv 第二次审阅问题最小处置表

## 1. 文档信息

| 项目 | 内容 |
|---|---|
| 状态 | **已冻结（Second Review Disposition v1.0）** |
| 冻结日期 | 2026-07-27 |
| 输入范围 | 第二次审阅提出的 P0-1～P0-6、P1-1～P1-5 |
| 功能基线 | 旧生产 Pass 的实际图行为优先；早期设计文档只在不覆盖旧行为、不扩大风险时补充 |
| 输出规范 | behavior contract v2.6 Candidate Frozen、SD v1.3 Candidate Frozen |
| 排除范围 | 不审查第二次审阅之外的实现差异，不修改生产 Pass、UT、CMake 或相邻 Pass |

本表只回答：哪些输入图融合、哪些输入图不融合、融合后是什么目标图，以及新框架为安全表达该目标图所必需的
最小条件。不得把一般实现建议、旧 API 细节或送审材料缺失扩大为新的功能限制。

## 2. 统一判定原则

1. 旧代码明确检查和可观察图行为是功能基线。
2. 早期设计文档与旧代码冲突时，以旧代码为准；文档没有被旧代码确认的扩展不能自动成为融合正例。
3. 旧代码没有执行的检查，原则上不新增；只有新框架不检查就无法构造合法目标图、可能崩溃，或已有具体外部不等价证据时，才允许增加最小安全条件。
4. 新框架的 Pattern、MeetRequirements、Replacement、InferShape 和 TensorDesc API 只决定实现路径，不能反向扩大或缩小业务白名单。
5. 正常拒绝在 MeetRequirements 完成；Replacement 只生成已经确定需要融合的目标图。
6. 本表未列出的第三方建议不进入本轮规范更新。

## 3. P0 最小处置

### P0-1：融合开关责任

| 字段 | 内容 |
|---|---|
| 问题编号 | P0-1 |
| 旧代码证据 | 旧 Pass 不读取业务开关；注册使用 `FORBIDDEN_CLOSE`。 |
| 早期文档 | 规定“关闭融合开关不融合”，但没有要求 Pass 内部读取开关。与外部调度解释一致。 |
| 最终行为 | 开关关闭时由外部调度器不调用本 Pass；Pass 被调用后不再判断另一套业务开关。 |
| 目标图 | 不涉及；Pass 未运行时原图不变。 |
| 新框架必要条件 | 无 Pass 内部开关条件；关闭行为由系统集成验证。 |
| 是否改变旧行为 | 否。 |
| 最终处置 | **关闭**：移出 Pass 的不融合清单和类级 UT，保留为系统级前置条件。 |

### P0-2：R 模式静态 shape 的权威来源

| 字段 | 内容 |
|---|---|
| 问题编号 | P0-2 |
| 旧代码证据 | 旧 R 路径检查 `Conv3D + Add + Reshape`、Reshape 数据输入 rank1 和 bias fp16/fp32；没有读取 shape Data 的运行时 payload，也没有完整证明动态 Reshape 输出。 |
| 早期文档 | 说明该规则只支持静态框架，并要求动态/未知场景不融合；没有给出 shape Data payload 算法。 |
| 最终行为 | R 仍只接受非 Const-backed Data 作为 Reshape shape 输入；只有 `Reshape.output0` 的 shape/origin shape 完整静态、无未知维度，逻辑元素数等于一维 bias 的 C，且作为 Add 输入满足既有通道广播规则时融合。任一条件不能确认时不融合。无需读取 shape Data 的运行时 payload。 |
| 目标图 | bias 使用 Reshape.input0 的 Const/Const-backed Tensor 连接 target Conv input2；Add 删除；原 Add 下游改接 target Conv；需要保留的 Reshape 旁路保持。 |
| 新框架必要条件 | MeetRequirements 只读校验 Reshape.output0 静态描述、元素数和 Add 广播；Replacement 不推测 shape Data 的运行时值。 |
| 是否改变旧行为 | 是，属于最小安全收紧：旧代码可能继续处理但静态输出无法确认的 R 图改为不融合。 |
| 最终处置 | **收紧**：只收紧无法确认静态 Reshape 输出语义的 R 图，不改变 R 的来源拓扑和目标图。 |

### P0-3：dtype、类型提升和舍入

| 字段 | 内容 |
|---|---|
| 问题编号 | P0-3 |
| 旧代码证据 | 普通 T/C/P 路径没有“所有 dtype 必须相同”或独立舍入证明；R 仅明确限制 bias 为 fp16/fp32。旧代码依赖原图合法性和目标 Conv 接受该 bias。 |
| 早期文档 | 要求 dtype 组合遍历和混合精度测试，没有规定全部 dtype 相同，也没有提供新的 dtype 白名单。 |
| 最终行为 | R 保留 fp16/fp32；T/C/P 不新增 dtype 白名单。bias dtype 原值连接 target Conv input2，组合必须被目标 Conv IR 接受；target Conv 输出 dtype 必须与原 Tail 输出 dtype 一致。IR 不接受或输出 dtype 不一致时不融合。 |
| 目标图 | bias 数值和 dtype 不变；target Conv output 对外保持原 Tail output dtype。 |
| 新框架必要条件 | 使用目标 IR 合法性、InferShape 和输出描述一致性判断；不增加无法执行的“逐内核同一舍入证明”，也不要求所有输入 dtype 完全相同。 |
| 是否改变旧行为 | 否；将旧代码依赖的合法图前提转换为新框架可执行条件。 |
| 最终处置 | **保留并澄清**：删除抽象的全组合舍入证明要求，不建立新的 dtype 白名单。 |

### P0-4：TensorDesc、OriginDataType、target output 和 input2

| 字段 | 内容 |
|---|---|
| 问题编号 | P0-4 |
| 旧代码证据 | 旧代码把 Conv input2 的 OriginDataType 设置为当前 DataType，并非保留独立的原始 dtype；旧框架原地保留 Conv，并删除 Tail。 |
| 早期文档 | 只要求融合后结构和外部语义等价，没有把 OriginDataType 列为功能字段。 |
| 最终行为 | 新框架完整描述只指其可观察的五项：shape、origin shape、dtype、format、origin format；不新增 OriginDataType。target Conv output 的五项描述以原 Tail output 为外部权威；无法构造相同外部描述时不融合。target input2 使用所属模式的有效一维 shape/origin shape、原 bias dtype，以及目标 Conv bias IR 的 ND format/origin format；bias 源节点描述不修改。 |
| 目标图 | target Conv 替代原 `Conv -> Tail` 的外部输出边界；input2 接原 bias 来源；Tail 删除；R 旁路输出继续使用原 Reshape output 描述。 |
| 新框架必要条件 | Replacement 调用 InferShape，并在返回前恢复上述权威五项描述；目标 IR 无法接受时不融合。 |
| 是否改变旧行为 | 否，不改变融合决策；只固定新框架重建目标图时的可观察描述。 |
| 最终处置 | **部分关闭、部分保留**：OriginDataType 子问题关闭；target output/input2 描述规则保留并确定化。 |

### P0-5：通道轴、format 和默认值

| 字段 | 内容 |
|---|---|
| 问题编号 | P0-5 |
| 旧代码证据 | Conv2D/DepthwiseConv2D 一维 Const 路径从输出 OriginFormat 的 NCHW/NHWC/HWCN 映射读取 Cout；旧代码没有把 HWCN 设置为 Conv 的语义 data_format。Conv3D 未执行同样的 Cout 比较。 |
| 早期文档 | 要求 format 组合测试，但没有给出确定的通道轴或默认值算法。 |
| 最终行为 | Conv2D/DepthwiseConv2D 的语义 data_format 只按 NCHW/NHWC，通道轴分别为1/3，缺失属性使用 IR 默认 NHWC；Conv3D 只按 NCDHW/NDHWC，通道轴分别为1/4，缺失属性使用 IR 默认 NDHWC；BiasAdd 缺失 data_format 时使用 IR 默认 NHWC。HWCN 只可作为旧 OriginFormat 的描述布局证据，不能单独充当 Conv data_format；语义 data_format、shape 和描述无法一致解释时不融合。 |
| 目标图 | target Conv 保留原 Conv 的合法 data_format；输出对外保持原 Tail output 描述；bias 作为一维 ND 输入连接 input2。 |
| 新框架必要条件 | MeetRequirements 必须用确定的 data_format/default 和静态 shape 得到通道轴/Cout；不得从 HWCN 推造新的 Conv data_format。 |
| 是否改变旧行为 | 是，属于最小安全收紧：旧代码会尝试但 format/通道语义无法一致解释的图改为不融合。 |
| 最终处置 | **收紧**：保留旧格式证据，使用当前真实 IR 确定语义通道轴和默认值。 |

### P0-6：送审证据包

| 字段 | 内容 |
|---|---|
| 问题编号 | P0-6 |
| 旧代码证据 | 旧 Pass、头文件和旧 UT 可在同级 canndev 仓库复核。 |
| 早期文档 | 不涉及。 |
| 最终行为 | 不改变任何输入图的融合/拒绝结果。 |
| 目标图 | 不改变。 |
| 新框架必要条件 | 重新送审时提供规范、可行性报告、F-01/F-05/F-06/F-07 探针、旧代码/UT 和 CANN/IR 版本信息。 |
| 是否改变旧行为 | 否。 |
| 最终处置 | **仅补证据**：属于送审包问题，不是功能或实现缺陷。 |

## 4. P1 最小处置

### P1-1：规则级追踪

| 字段 | 内容 |
|---|---|
| 问题编号 | P1-1 |
| 旧代码证据 | 旧代码事实分散在 Pattern、参数检查、bias 分类和 Fusion 中。 |
| 早期文档 | 只有条件列表，没有版本化追踪。 |
| 最终行为 | 不改变。 |
| 目标图 | 不改变。 |
| 新框架必要条件 | 以本表逐项记录旧证据、最终行为、新框架最小条件和行为变化；P0-2/P0-5 分别追踪为 behavior contract v2.6 的安全收紧。 |
| 是否改变旧行为 | 否。 |
| 最终处置 | **仅补证据**：本表作为第二次审阅的规则级追踪，不据此扩大 UT 参数矩阵。 |

### P1-2：高维正例的合法构图

| 字段 | 内容 |
|---|---|
| 问题编号 | P1-2 |
| 旧代码证据 | 旧代码以至少四个值为1的维度处理高维 Const，但旧 UT 没有证明所有高维图具有合法通道广播语义。 |
| 早期文档 | 要求高维 shape 和 format 组合测试，没有给出合法正例的精确构图。 |
| 最终行为 | 不改变高维 C 的融合/拒绝规则。代表性正例使用 Conv3D NDHWC + `[1,1,1,1,C]` 或 NCDHW + `[1,C,1,1,1]`；Conv2D rank4 全1只在 Cout=1 的标量场景作为正例。 |
| 目标图 | 合法高维 Const 规范化为 `[C]` 后连接 target Conv input2；源 Const 不修改。 |
| 新框架必要条件 | F-05 继续只证明描述恢复机制；行为 UT 必须使用具备真实通道等价性的输入图。 |
| 是否改变旧行为 | 否，只修正测试证据。 |
| 最终处置 | **仅补证据**。 |

### P1-3：控制边目标映射

| 字段 | 内容 |
|---|---|
| 问题编号 | P1-3 |
| 旧代码证据 | 旧 Fusion 删除 Tail 前调用控制边迁移工具；该事实不证明所有控制边拓扑都能迁移。 |
| 早期文档 | 没有给出完整控制边映射算法。 |
| 最终行为 | 仅当融合后 target Conv 能保持原 Conv 和 Tail 的全部外部控制依赖，R 中仍存在的等价 Reshape 能保持原 Reshape 控制依赖时融合；出现重复、自环、悬空或无法确定映射时不融合。 |
| 目标图 | 原 Conv/Tail 对外的控制依赖由 target Conv 等价承接；R 等价 Reshape 承接原 Reshape 的对外控制依赖。 |
| 新框架必要条件 | MeetRequirements 在替换前证明映射可表达；Replacement 不首次决定正常拒绝。 |
| 是否改变旧行为 | 否；确定化既有“无法安全迁移则拒绝”边界。 |
| 最终处置 | **保留并澄清**。 |

### P1-4：bias 标识命名

| 字段 | 内容 |
|---|---|
| 问题编号 | P1-4 |
| 旧代码证据 | 旧代码设置 `ge::MATMUL_HAS_BIAS`，需求层表达为 has_bias 语义。 |
| 早期文档 | 只要求 Conv 成为带 bias 的 Conv。 |
| 最终行为 | 不改变；融合成功后必须存在有效 bias 输入并设置 has_bias 语义。 |
| 目标图 | 当前目标分支实际属性键统一为 `matmul_has_bias=true`。 |
| 新框架必要条件 | SD 和 UT 使用 `matmul_has_bias`；行为合同可继续使用“has_bias 语义”。 |
| 是否改变旧行为 | 否。 |
| 最终处置 | **保留并统一命名**。 |

### P1-5：旧证据可复现标识

| 字段 | 内容 |
|---|---|
| 问题编号 | P1-5 |
| 旧代码证据 | canndev commit 为 `f2bab1800e1e50381fdf84ec9b120483687d1382`；旧 Pass、头文件和旧 UT 可用 SHA-256 唯一标识。 |
| 早期文档 | 不涉及。 |
| 最终行为 | 不改变。 |
| 目标图 | 不改变。 |
| 新框架必要条件 | 旧行为证据表使用 commit、文件哈希和函数名作为主锚点，行号只作辅助。 |
| 是否改变旧行为 | 否。 |
| 最终处置 | **仅补证据**。 |

## 5. 规则级追踪摘要

| 规则 ID | 最小输入/问题 | 旧代码结果 | v2.6 最终结果 | 原因 | 引入版本 | 验收证据 |
|---|---|---|---|---|---|---|
| SR-P0-1 | 外部开关关闭 | 外部不调度；Pass 内无判断 | 同旧行为 | 责任边界澄清 | v2.6 | 系统集成测试，不进入 Pass UT |
| SR-P0-2 | R 的 Reshape.output0 非静态、未知或元素数不能确认为 C | 旧代码未完整检查，可能继续处理 | 不融合 | 新框架静态目标图无法安全确定 | v2.6 | R 静态/动态 shape 正反例 |
| SR-P0-3 | 合法混合 dtype | 普通路径无新增白名单 | 目标 Conv IR 接受且输出 dtype 等于 Tail 时融合 | 保持旧范围，删除抽象舍入要求 | v2.6 | 代表性合法/非法 IR 组合 |
| SR-P0-4 | OriginDataType | 旧代码设置为当前 dtype | 不作为独立字段 | 新框架无独立 API，且非旧外部语义 | v2.6 | 五项 TensorDesc 断言 |
| SR-P0-4B | target output/input2 描述 | 旧代码原地 Conv、删除 Tail | output 以 Tail 为权威；input2 为 `[C]`/原 dtype/ND | 重建目标图必须唯一 | v2.6 | 目标输出及 input2 五项描述 |
| SR-P0-5 | format/通道语义冲突或未知 | 旧代码只做有限 OriginFormat 映射 | 不融合 | 当前 IR 无法唯一构造合法通道 bias | v2.6 | NCHW/NHWC/NCDHW/NDHWC/default 正反例 |
| SR-P0-6 | 第三方未收到探针 | 不影响旧 Pass | 不改变行为 | 送审材料问题 | Disposition v1.0 | 完整送审包清单 |
| SR-P1-2 | 高维 C 代表正例 | 旧代码形状路径可进入 | 行为不变，改用合法 Conv3D 通道图验证 | 修正测试证据 | SD v1.3 | Conv3D NDHWC/NCDHW 正例 |
| SR-P1-3 | 控制边不能等价映射 | 旧代码调用有限迁移工具 | 不融合 | 防止控制依赖丢失/自环/悬空 | SD v1.3 | 可迁移正例或不可迁移快照反例 |
| SR-P1-4 | bias 标识 | 设置旧宏语义 | `matmul_has_bias=true` | 统一当前目标分支命名 | SD v1.3 | 目标属性断言 |
| SR-P1-5 | 旧证据版本 | 仅路径/行号不稳定 | 增加 commit/hash/函数锚点 | 可复现性 | Evidence v1.2 | 哈希核验 |

## 6. 冻结结论

1. 本轮只允许 behavior contract v2.6 和 SD v1.3 落实本表结论。
2. 只有 P0-2、P0-5 改变部分输入图的融合/拒绝结果，均已标注为最小安全收紧。
3. P0-1、P0-3、P0-4、P0-6 和全部 P1 不得被解释为扩大融合白名单或新增通用拒绝白名单。
4. 后续若提出本表之外的功能问题，必须新建问题编号和独立证据，不得混入本轮修改。
5. 本表冻结后，先完成 behavior contract v2.6、SD v1.3 的候选冻结；生产代码和 UT 在下一阶段再按新基线处理。
