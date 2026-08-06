# BiasAdd-Conv 融合后目标图结构核对表

## 1. 范围

本表只核对 behavior contract 规定的融合后外部结构与旧 Pass 账本的目标图条目。
不比较旧 API 调用顺序、TensorDesc 更新顺序、Pattern 数量或节点对象是否复用。

## 2. T/C/P 目标结构

| 核对项 | 合同要求 | 旧账本依据 | 分类 | 结论 |
|---|---|---|---|---|
| 原 Conv 类型和卷积输入保持 | x、filter 及原有 Conv 输入仍表示同一卷积 | OLD-D-042/047 | TARGET | 一致。 |
| bias 来源 | T=Variable，C=Const/父图 Const Data，P=直接 Data | OLD-D-022/034/028 | TARGET | 一致。 |
| bias 端口 | bias 连接目标 Conv 逻辑 input2 | OLD-D-043/045/047 | TARGET | 一致。 |
| bias 语义状态 | Conv 具有带 bias 语义 | OLD-D-044/047 | TARGET | 一致。 |
| Tail | BiasAdd/Add 从计算路径删除 | OLD-D-046/047 | TARGET | 一致。 |
| Tail 下游 | 原 Tail 外部数据下游由目标 Conv 承接 | OLD-D-047 | TARGET | 合同目标与旧删除 Tail 的外部结构意图一致；具体多消费者转接标记为 OLD-UNRESOLVED-001。 |
| 图输出 | Tail 作为图输出时，目标 Conv 承接同一外部输出语义 | OLD-D-047 | TARGET | 合同目标；旧 `.cc` 未单独验证所有图输出拓扑，不能从账本推导额外正/反例。 |
| 控制边 | 原控制依赖不丢失、不重复、不悬空 | OLD-D-041/047 | TARGET | 目标要求；旧代码只明确尝试迁移，完整边界为 OLD-UNRESOLVED-001。 |

## 3. R 目标结构

| 核对项 | 合同要求 | 旧账本依据 | 分类 | 结论 |
|---|---|---|---|---|
| R 拓扑 | Conv3D → Add，Add.input1 直接来自 Reshape | OLD-D-024/025/026 | TARGET | 一致。 |
| bias 来源 | Reshape 数据输入的 Const/父图 Const Data | OLD-D-026 | TARGET | 一致。 |
| Conv input2 | Reshape 前 bias 来源连接 Conv3D 逻辑 input2 | OLD-D-026/042/045 | TARGET | 一致。 |
| Add 删除 | Add 从计算路径删除 | OLD-D-046/047 | TARGET | 一致。 |
| Add 下游/图输出 | 原 Add 外部输出由 Conv3D 承接 | OLD-D-047 | TARGET | 合同目标；具体拓扑转接细节为 OLD-UNRESOLVED-001。 |
| Reshape 旁路 | Reshape 本身不因本 Pass 被强制删除，其他消费者保持 | OLD-D-026/047 | TARGET | 与旧 R 结构意图一致；共享来源完整语义为 OLD-UNRESOLVED-002。 |

## 4. 目标结构核对结论

1. T/C/P 和 R 的必需外部结构均已对应旧账本中的成功目标操作。
2. 未把旧 API 操作顺序写入目标图要求。
3. 未因为旧 `.cc` 没有覆盖某种外部拓扑而新增拒绝条件；无法确认的拓扑已单列未决项。
4. 本表不产生需求修改建议。若后续新框架不能构造上述目标图，应记录 BLOCKER，并提供旧融合行为、目标外部结构和 IR 阻塞原因，不能直接改写合同为不融合。

