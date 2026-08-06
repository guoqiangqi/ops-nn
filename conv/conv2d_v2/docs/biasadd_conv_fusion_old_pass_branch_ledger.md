# BiasAdd-Conv 旧 Pass 封闭分支账本

## 1. 范围和冻结规则

本账本只依据旧生产 Pass：

`canndev/ops/built-in/fusion_pass/graph_fusion/ai_core/biasadd_conv_fusion_pass.cc`

基线 commit：`f2bab1800e1e50381fdf84ec9b120483687d1382`。

本阶段不读取 behavior contract，不解释新框架，也不把旧 API 操作写成功能要求。记录内容只转换为：

- 输入图是否进入融合成功路径；
- 输入图是否被拒绝或失败；
- 成功后外部图结构如何变化。

本账本只冻结旧代码能够明确证明的功能行为：

- 哪些输入图融合；
- 哪些输入图不融合；
- 融合后的外部结构。

旧框架 API 名称、调用顺序、返回值和内部数据组织只能用于定位代码，不能单独作为融合条件、拒绝条件或目标图要求的证据。新框架不需要复刻旧接口和旧改图过程。

“已覆盖”表示旧 `.cc` 的该决策分支已经登记在本表；不表示旧 UT 已覆盖。

## 2. 分支账本

| 编号 | 文件和位置 | 条件（图结构） | 结果 | 所属模式 | 影响 | 是否已覆盖 |
|---|---|---|---|---|---|---|
| OLD-D-001 | `DefinePatterns` 57–62 | 融合候选模式对象无法建立 | 不融合/失败 | 公共 | 没有可执行候选 | 是 |
| OLD-D-002 | `DefinePatterns` 64–67 | Tail 类型为 `BiasAdd`/`Add`，Conv 类型为 `Conv2D`/`DepthwiseConv2D`/`Conv3D`，Conv 是 Tail 的 input0，Tail 输出作为候选输出 | 进入候选 | 公共 | 固定支持类型和输入顺序 | 是 |
| OLD-D-003 | `DefinePatterns` 64–67 | Tail.input0 不是支持的 Conv，或类型不在白名单 | 不融合 | 公共 | 候选不匹配 | 是 |
| OLD-D-004 | `CheckPlatform` 73–79 | 平台信息获取失败 | 失败，不融合 | 公共 | 所有模式均停止 | 是 |
| OLD-D-005 | `CheckPlatform` 80–81 | 平台信息成功；是否存在 `Intrinsic_fix_pipe_l0c2out` 被记录 | 继续判断 | 公共/P | 只有 P 分支使用 FixPipe 能力 | 是 |
| OLD-D-006 | `GetConstOrDataInputs` 85–96 | 候选节点的直接输入来源为 `Const` | 作为常量候选 | C/R | 可形成常量 bias 来源 | 是 |
| OLD-D-007 | `GetConstOrDataInputs` 97–102 | 来源为 `Switch` 且当前被检查节点类型为 `Matmul`，并能递归找到 Const | 作为常量候选 | 公共 | 旧辅助逻辑；本 Pass 的 BiasAdd/Reshape 候选不满足 Matmul 条件 | 是 |
| OLD-D-008 | `GetConstOrDataInputs` 103–107 | 来源为 `Data`，且该 Data 的父输入为 `Const` | 作为常量候选 | C/R | Data 归入父图 Const 常量路径 | 是 |
| OLD-D-009 | `GetConstOrDataInputs` 88–94、103–108 | 输入没有来源，或 Data 没有 Const 父输入 | 不加入常量候选 | C/R/P | 候选可继续走 P 或最终失败 | 是 |
| OLD-D-010 | `AdjustShapeOfBiasWeight` 119–121 | 选定 bias weight 为空 | 不融合 | C | 常量 bias 不可用 | 是 |
| OLD-D-011 | `AdjustShapeOfBiasWeight` 126–131 | bias rank 非1，任一维为 `-1` 或 `-2` | 不融合 | C | 动态/未知高维 bias 被拒绝 | 是 |
| OLD-D-012 | `AdjustShapeOfBiasWeight` 132–141 | bias rank 非1，值为1的维度少于4 | 不融合 | C | 非一维 shape 不满足旧规范 | 是 |
| OLD-D-013 | `AdjustShapeOfBiasWeight` 132–144 | bias rank 非1，至少四个维度为1；多个非1维时取遍历中最后一个非1维 | 融合候选，shape 规范化为 `[最后一个非1维]` | C | 确定目标 bias 的逻辑 shape | 是 |
| OLD-D-014 | `AdjustShapeOfBiasWeight` 132–144 | bias rank 非1 且所有维度均为1 | 融合候选，shape 规范化为 `[1]` | C | 确定标量 bias shape | 是 |
| OLD-D-015 | `AdjustShapeOfBiasWeight` 145–146 | bias rank 为1 | 保留原一维 shape | C | 进入后续 Cout/权重判断 | 是 |
| OLD-D-016 | `AdjustShapeOfBiasWeight` 147–153 | Conv 为 Conv2D/DepthwiseConv2D；输出 OriginFormat 为 NCHW、NHWC 或 HWCN，可确定通道轴 | 继续判断 | C | 得到 Cout 位置 | 是 |
| OLD-D-017 | `AdjustShapeOfBiasWeight` 150–151 | Conv2D/DepthwiseConv2D 输出 OriginFormat 不在 NCHW/NHWC/HWCN 映射中 | 失败，不融合 | C | 无法确定 Cout | 是 |
| OLD-D-018 | `AdjustShapeOfBiasWeight` 154–156 | Conv2D/DepthwiseConv2D 的一维 bias 长度不等于 Cout | 不融合 | C | bias 通道数不匹配 | 是 |
| OLD-D-019 | `AdjustShapeOfBiasWeight` 147–158 | Conv3D 的一维 bias | 不执行同样的 Cout 比较，继续 | C | 保留旧 Conv3D 边界 | 是 |
| OLD-D-020 | `GetWeightNode` 166–172 | BiasAdd/Tail 不存在，或 Tail.input1 没有 bias 来源 | 失败/不融合 | 公共 | 无法确定 bias | 是 |
| OLD-D-021 | `GetWeightNode` 173–179 | Tail.input1 直接来自 Variable，Tail 类型为 Add | 不融合 | T | 训练态 Add 被拒绝 | 是 |
| OLD-D-022 | `GetWeightNode` 180–185 | Tail.input1 直接来自 Variable，Tail 类型为 BiasAdd，Variable 描述可读 | 融合 | T | Variable 作为 Conv bias 来源 | 是 |
| OLD-D-023 | `GetWeightNode` 187–190 | 非训练态；读取 Tail 的常量权重和 Const/Const-backed Data 候选 | 进入 R/C/P 分类 | C/R/P | 确定常量候选数量和来源 | 是 |
| OLD-D-024 | `GetWeightNode` 191–203 | Conv3D + Add，Add.input1 缺少来源 | 不融合 | R/C | 特殊路径停止 | 是 |
| OLD-D-025 | `GetWeightNode` 204–214 | Conv3D + Add，Add.input1 直接来自 Reshape，但 Reshape 数据输入 rank 不是1 | 不融合 | R | Reshape bias 数据形状不符合 | 是 |
| OLD-D-026 | `GetWeightNode` 215–226 | Conv3D + Add + Reshape；Reshape 数据输入可作为唯一 bias，且 bias dtype 为 fp16/fp32 | 继续 R/最终融合 | R | 确定 Reshape 前 bias 来源 | 是 |
| OLD-D-027 | `GetWeightNode` 204–226 | Conv3D + Add 的 Add.input1 不是 Reshape | 不进入 R 专用检查，继续普通权重路径 | C | 允许 Conv3D 普通 Const 路径 | 是 |
| OLD-D-028 | `GetWeightNode` 192–193、228–245 | FixPipe、Conv 非 Conv3D、Tail.input1 直接 Data、没有 Const 候选；Data rank 为1且唯一维不是 -1/-2 | 融合 | P | Data 作为 Placeholder bias | 是 |
| OLD-D-029 | `GetWeightNode` 192–193、228–238 | P 候选的 Data rank 非1，或唯一维为 -1/-2 | 不融合 | P | 动态/高维 Data 被拒绝 | 是 |
| OLD-D-030 | `GetWeightNode` 192–193、228–245 | 非 FixPipe、Conv3D，或 Data 被识别为父图 Const 候选 | 不进入 P，继续 C 或失败 | C/P | 父图 Const 不降级为 P | 是 |
| OLD-D-031 | `GetWeightNode` 248–250 | 普通路径权重数量不等于1 | 不融合 | C/R | bias 来源不唯一或缺失 | 是 |
| OLD-D-032 | `GetWeightNode` 251–253 | 普通路径 bias shape 调整失败 | 不融合 | C | shape 规则未满足 | 是 |
| OLD-D-033 | `GetWeightNode` 254–257 | 普通路径没有 Const/Const-backed Data 候选 | 不融合 | C | weight 来源为空 | 是 |
| OLD-D-034 | `GetWeightNode` 257–259 | 普通路径恰有一个可用 bias 候选且 shape 检查通过 | 融合候选成功返回 | C | 确定目标 bias 来源 | 是 |
| OLD-D-035 | `CheckParam` 264–269 | Conv 或 Tail 为空 | 失败，不融合 | 公共 | 候选无效 | 是 |
| OLD-D-036 | `CheckParam` 271–275 | Conv 直接数据消费者数量大于1 | 不融合 | 公共 | 避免多消费者 Conv 候选 | 是 |
| OLD-D-037 | `CheckParam` 277–281 | Conv 直接数据输入数量小于1 | 不融合 | 公共 | 输入图不完整 | 是 |
| OLD-D-038 | `CheckParam` 283–286 | Conv bias input2 已有连接 | 不融合 | 公共 | 只融合无 bias Conv | 是 |
| OLD-D-039 | `Fusion` 300–320 | 参数、Conv/Tail 描述或平台检查失败 | 失败/不融合 | 公共 | 主融合步骤不继续 | 是 |
| OLD-D-040 | `Fusion` 322–327 | bias 来源/shape 分类失败 | 不融合 | T/C/R/P | 不进入目标图构造 | 是 |
| OLD-D-041 | `Fusion` 329–332 | Conv/Tail 的控制依赖迁移失败 | 失败 | 目标图 | 目标图无法保持控制依赖 | 是 |
| OLD-D-042 | `Fusion` 334–344 | 选定 bias 来源描述更新为规范化 shape，并保持相应格式/OriginFormat | 继续融合 | 目标图 | bias 源作为目标 input2 | 是 |
| OLD-D-043 | `Fusion` 346–348 | bias 来源不能连接到 Conv input2 | 失败 | 目标图 | 目标 bias 边无法建立 | 是 |
| OLD-D-044 | `Fusion` 350–353 | Conv bias 语义状态不能设置为 true | 失败 | 目标图 | 目标 Conv 不是带 bias 语义 | 是 |
| OLD-D-045 | `Fusion` 354–378 | 目标 Conv input2 描述更新 | 继续融合 | 目标图 | 目标 input2 描述与 bias 语义对应 | 是 |
| OLD-D-046 | `Fusion` 380–384 | Tail 删除失败 | 失败 | 目标图 | Tail 仍存在，融合未完成 | 是 |
| OLD-D-047 | `Fusion` 385–389 | input2、bias 状态、Tail 删除均完成 | 融合成功 | 目标图 | Conv 承接原 Tail 计算路径并成为融合节点 | 是 |
| OLD-D-048 | `REG_PASS` 392 | 注册状态为 `FORBIDDEN_CLOSE` | 外部关闭时由调度责任控制；Pass 内无业务开关判断 | 公共 | 不新增 Pass 内部融合开关 | 是 |
| OLD-D-049 | `GetWeightNode` 180–181 | Variable bias 节点的输出描述不存在 | 失败，不融合 | T | 无法取得训练态 bias shape | 是 |
| OLD-D-050 | `GetWeightNode` 204–207 | R 候选的 Reshape 描述不存在 | 不融合 | R | 无法取得 Reshape 数据输入 shape | 是 |
| OLD-D-051 | `GetWeightNode` 242–243 | P 候选 Data 的节点描述不存在 | 失败，不融合 | P | 无法取得 Placeholder bias shape | 是 |
| OLD-D-052 | `Fusion` 297–304 | 映射结果缺少 Tail，或 Conv 描述不存在 | 失败，不融合 | 公共 | 候选节点/描述不完整 | 是 |
| OLD-D-053 | `Fusion` 311–316 | Tail 描述不存在 | 失败，不融合 | 公共 | 无法取得 Tail 输入描述 | 是 |
| OLD-D-054 | `Fusion` 334–335 | 已选 bias 来源的描述不存在 | 失败，不融合 | 目标图 | 无法形成目标 input2 描述 | 是 |
| OLD-D-055 | `GetConstOrDataInputs` 99–102 | Matmul/Switch 递归没有找到 Const | 不加入常量候选 | 公共 | 不扩大常量来源 | 是 |
| OLD-D-056 | `CheckParam` 287、`GetWeightNode` 259、`Fusion` 389 | 各阶段的前置条件均通过 | 成功返回当前阶段 | 公共/T/C/R/P/目标图 | 候选继续到下一阶段或最终融合成功 | 是 |

## 3. 账本冻结结论

- OLD-D-001～OLD-D-056 覆盖旧 `.cc` 中影响候选匹配、公共拒绝、T/C/R/P 分类和最终目标结构的分支。
- 旧 `.cc` 中仅影响日志、错误文本、局部变量和状态码名称而不改变上述宏观行为的语句没有重复登记。
- `GetConstOrDataInputs` 的 Matmul/Switch 分支已登记为 OLD-D-007；它在本 Pass 的 BiasAdd/Reshape 候选中不产生额外融合范围。
- 本账本冻结后，不因 behavior contract 或新框架资料新增 OLD-D 条目；无法由旧 `.cc` 确认的内容必须另列 `OLD-UNRESOLVED`，不能猜测。

## 4. 旧代码未检查项的非封闭提醒

旧代码没有执行的检查不得在迁移实现中新增。

下面只列举目前已经发现的例子，不是完整或封闭的负边界集合，包括但不限于：

- 不要求 R shape 来源必须是 Data；
- 不执行通用 Add rank 检查；
- 不执行通用 Add 广播等价检查；
- 不执行通用 payload 字节数检查；
- 不要求所有 TensorDesc 都满足统一的静态完整性条件；
- 不因存在任意控制边就直接拒绝；
- 不统一拒绝除 `-1`、`-2` 以外的所有非正数；
- 不因存在未列出的 Conv 属性就直接拒绝。

后续每次拟增加检查时，都必须重新回到旧代码确认。没有旧代码明确功能依据的检查不得加入。

本节仅作为提醒，不表示旧代码“没有检查的内容”只有上述项目；旧代码未检查项无法穷举，也不得据此建立封闭白名单或负面清单。
