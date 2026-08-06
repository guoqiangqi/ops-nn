# R 模式 weight 解析实现决策

## 1. 决策状态

- 决策编号：`R-WEIGHT-001`
- 状态：已关闭，维持当前代码
- 日期：2026-07-31
- 适用范围：BiasAdd-Conv 融合的 `Conv3D + Add + Reshape`（R 模式）
- 代码处理：不修改生产代码，不修改 UT

本记录只说明为何保留当前新框架实现方式，不新增或修改融合白名单。

## 2. 已确认的旧行为

旧 Pass 在 R 模式中具有以下明确行为：

1. 从 Reshape 上游收集直接 Const 和父图 Const 映射 Data；
2. 使用过滤后的第一个常量候选检查 bias dtype，要求为 fp16 或 fp32；
3. 调用 `ge::OpDescUtils::GetWeights(Reshape)`；
4. 要求 `weights.size() == 1`；
5. 使用通过检查的 weight 作为融合后 Conv3D 的 bias。

因此，R 模式成功路径需要一个可解析的 fp16/fp32 bias weight。普通运行时 Data 不能形成该成功路径；
直接 Const bias 和父图 Const 映射 Data bias 属于已知可解析来源。

## 3. 仍未取得的旧版本证据

当前 `canndev` 缺少 OpenSDK，且没有可直接运行的旧 Pass 二进制或 UT 产物；仓内也没有
`OpDescUtils::GetWeights` 的实现源码。因此，以下映射仍不能作为旧生产版本的直接事实：

```text
Reshape.input1 为直接 Const 或父图 Const 映射 Data
    -> 旧 GetWeights 一定把它计为第二个 weight
```

当前 CANN 9.0.0 的 `libgraph.so` 导出了同名函数。有限静态检查表明该版本会遍历输入并识别
Const、Constant、Data、PlaceHolder 等可解析来源。这是支持“Const shape 可能形成第二个
weight”的辅助证据，但不得反向替代旧生产版本证据。

## 4. 新旧接口边界

旧接口为：

```cpp
ge::OpDescUtils::GetWeights(const ge::Node &)
```

当前 PatternFusionPass 使用公开节点类型 `ge::GNode`。当前安装包没有公开提供可供本 Pass 使用的
`OpDescUtils` 声明头文件，且 `ge::Node` 与 `ge::GNode` 不是同一类型。同名且同属 `ge` 命名空间
不能证明它是新框架支持的公开接口。

当前新框架公开提供：

```cpp
GNode::GetInputConstData(inputIndex, tensor)
```

因此，不通过自行声明符号、内部类型转换或其他方式把旧 `OpDescUtils::GetWeights` 引入当前 Pass。

## 5. 当前实现的端口级表达

当前实现按固定端口判断，而不是先扫描全部输入再猜测候选来源：

```text
Reshape.input0 = bias
Reshape.input1 = shape
```

其当前行为为：

1. `input0` 必须能解析出完整、静态、rank-1、fp16/fp32 的常量 bias；
2. 直接 Const bias 和父图 Const 映射 Data bias 可以进入 R 成功路径；
3. 普通运行时 Data bias 无法读取常量 Tensor，因此不进入 R 成功路径；
4. `input1` 必须存在并满足 Reshape shape 的 int32/int64 输入要求；
5. `input1` 若为直接 Const、父图 Const 映射 Data 或能读取为常量 Tensor，当前实现拒绝该候选；
6. 当前实现不调用旧 `GetWeights`，也不使用过滤后候选数组的下标推断端口含义。

需求和审计材料描述这一行为时，应使用：

> R 模式只有 bias 可以作为可解析常量 weight；shape 必须存在，但不能形成第二个可解析 weight。

不得把实现细节扩大为 Reshape 算子的一般规则，例如“所有 Reshape 的 shape 必须是非 Const”。

## 6. 最终决策

维持当前端口级实现，不改为调用旧 `OpDescUtils::GetWeights`，理由如下：

1. 当前实现使用新框架公开 API；
2. bias 和 shape 的原始端口身份明确，不会出现过滤后下标与原端口混淆；
3. 已知合法 R 正例和旧拒绝路径的外部结果保持一致；
4. 同名旧函数缺少公开头文件并且参数类型不兼容；
5. 当前没有直接证据证明现有实现造成旧正例漏融合。

本决策不证明旧生产版本对所有 shape 来源的 `GetWeights` 计数细节，只决定在现有证据下不修改代码。

## 7. 重新打开条件

只有出现以下任一证据，才重新打开 `R-WEIGHT-001`：

1. 获得旧 OpenSDK、旧 `GetWeights` 实现或旧生产二进制，并证明某个当前拒绝的合法 R 图在旧 Pass 中融合；
2. 获得可隔离其他拒绝原因的旧环境最小探针结果；
3. 当前 CANN 正式公开适用于 `GNode` 的 weight 枚举接口，并有文档证明其语义与旧生产版本一致；
4. 出现具体合法输入图，证明当前端口级判断与旧 Pass 的融合/不融合结果不同。

在上述条件出现前，不因同名函数、命名空间相同或推测性的 API 等价关系修改生产代码。
