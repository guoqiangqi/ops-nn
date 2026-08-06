# 旧 BiasAdd-Conv Pass 的 `NOT_CHANGED` 路径清单

## 1. 文档目的

本文只回答一个问题：旧 `BiasaddConvFusionPass` 在什么情况下返回 `NOT_CHANGED`。

`NOT_CHANGED` 在这里表示：当前候选图不执行融合，交还原图；它不同于 `FAILED`、`PARAM_INVALID` 等执行错误。

本文是旧代码控制流的记录，不描述新框架实现，也不增加新的融合或拒绝条件。

## 2. 证据范围

- 旧仓库：`canndev`
- 旧仓库提交：`f2bab1800e1e50381fdf84ec9b120483687d1382`
- 源文件：`ops/built-in/fusion_pass/graph_fusion/ai_core/biasadd_conv_fusion_pass.cc`
- 文件 SHA-256：`b043712a77956c89ed199648397691ed8ee60e72648bdce59e7543086b7dd26d`
- 统计口径：文件中显式出现的 `return NOT_CHANGED`

旧 `.cc` 中共有 **18 个显式 `return NOT_CHANGED` 源码位置**：

| 区域 | 数量 | 作用 |
|---|---:|---|
| `AdjustShapeOfBiasWeight` | 4 | 检查普通常量 bias 的 weight 和 shape |
| `GetWeightNode` | 11 | 判断 bias 来源并区分训练、R、P 和普通常量路径 |
| `CheckParam` | 3 | 检查 Conv 的公共图结构条件 |
| 合计 | **18** | 当前候选不融合 |

注意：18 是源码返回位置数量，不代表负向输入图只有 18 种。不同条件可以组合，`AdjustShapeOfBiasWeight` 的结果还会被上层再次转换为 `NOT_CHANGED`。

## 3. `AdjustShapeOfBiasWeight` 中的 4 个返回位置

### NC-001：bias weight 对象为空

源码位置：`AdjustShapeOfBiasWeight`，119--121 行。

```cpp
if (biases == nullptr) {
    OP_LOGW(FUSED_OP_TYPE.c_str(), "Biasadd node weight is null, fusion failed.");
    return NOT_CHANGED;
}
```

中文解释：虽然上层取得了一个 weight 条目，但该条目本身是空指针，无法作为 Conv 的 bias，因此当前候选不融合。

### NC-002：非一维 bias 含未知维度

源码位置：`AdjustShapeOfBiasWeight`，126--130 行。

```cpp
if (biases->GetTensorDesc().GetShape().GetDims().size() != 1) {
    for (int64_t dim : biases->GetTensorDesc().GetShape().GetDims()) {
        if (PatternFusionUtil::IsUnknownShape(dim)) {
            return NOT_CHANGED;
        }
```

中文解释：当 bias 不是一维时，旧代码逐维检查 shape；只要存在旧框架认定的未知维度，就不能确定规范化后的 bias shape，因此不融合。

### NC-003：非一维 bias 中值为 1 的维度少于 4 个

源码位置：`AdjustShapeOfBiasWeight`，138--140 行。

```cpp
if (dim1Count < DIM_COUNT) {
    OP_LOGW(FUSED_OP_TYPE.c_str(),
            "count of dim=1 in biasShapeDim exptect >= 4, but got: %ld.", dim1Count);
    return NOT_CHANGED;
}
```

中文解释：旧代码要求非一维 bias 至少有 4 个维度的值为 1。数量不足时，不把该 bias 规范化为一维，当前候选不融合。

### NC-004：一维 bias 长度与 Conv2D/DepthwiseConv2D 的 Cout 不相等

源码位置：`AdjustShapeOfBiasWeight`，147--156 行。

```cpp
if (conv->GetType() == CONVOLUTION || conv->GetType() == DEPTHWISECONVOLUTION) {
    // 依据 Conv 输出 OriginShape 和 OriginFormat 找到 Cout。
    FUSION_PASS_CHECK(biasShape.GetDims()[0] != coutLen,
        OP_LOGI(FUSED_OP_TYPE.c_str(),
                "conv not support nd bias which shape: %ld not equals cout: %ld!",
                biasShape.GetDims()[0], coutLen),
        return NOT_CHANGED);
}
```

中文解释：对于一维 bias，若 Conv 类型为 Conv2D 或 DepthwiseConv2D，旧代码要求 `bias.shape[0] == Cout`；不相等时不融合。该处没有对 Conv3D 做同样的 Cout 比较。

## 4. `GetWeightNode` 中的 11 个返回位置

### NC-005：Tail 的 input1 没有上游数据边

源码位置：`GetWeightNode`，168--172 行。

```cpp
auto biasaddPeerAnchor = biasaddNode->GetInDataAnchor(1)->GetPeerOutAnchor();
FUSION_PASS_CHECK(
    biasaddPeerAnchor == nullptr,
    VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(),
                                   "biasaddPeerAnchor is null, fusion failed."),
    return NOT_CHANGED);
```

中文解释：旧代码固定从 Tail 的 `input1` 寻找 bias 路径。该端口没有连接上游输出时，无法取得 bias 来源，因此不融合。

### NC-006：Variable bias 配合 Add

源码位置：`GetWeightNode`，173--179 行。

```cpp
bool caseTraining = (nodeInfrontOfAdd->GetType() == VARIABLE);
if (caseTraining) {
    FUSION_PASS_CHECK(
        biasaddNode->GetType() == ADD_3D,
        OP_LOGI(FUSED_OP_TYPE.c_str(),
                "Conv2D + Add in training mode is not support."),
        return NOT_CHANGED);
```

中文解释：当 Tail 的 `input1` 直接来自 Variable 时，旧代码把它视为训练路径。训练路径只接受 BiasAdd；Tail 为 Add 时不融合。

### NC-007：Conv3D + Add 路径的 Add input1 链路缺失

源码位置：`GetWeightNode`，191--202 行。

```cpp
bool caseConv3dWithReshape =
    (biasaddNode->GetType() == ADD_3D && conv->GetType() == CONVOLUTION_3D);
if (caseConv3dWithReshape) {
    bool checkNull = biasaddNode->GetInDataAnchor(1) == nullptr ||
                     biasaddNode->GetInDataAnchor(1)->GetPeerOutAnchor() == nullptr ||
                     biasaddNode->GetInDataAnchor(1)->GetPeerOutAnchor()->GetOwnerNode() == nullptr;
    FUSION_PASS_CHECK(checkNull, /* log */, return NOT_CHANGED);
}
```

中文解释：进入 Conv3D + Add 特殊分支后，如果 Add 的 `input1`、对应的上游输出或上游节点不存在，旧代码不能继续识别 bias 路径，因此不融合。

### NC-008：R 路径中的 Reshape 没有有效 OpDesc

源码位置：`GetWeightNode`，204--207 行。

```cpp
if (nodeInfrontOfAdd->GetType() == "Reshape") {
    ge::OpDescPtr inputTensorOp = nodeInfrontOfAdd->GetOpDesc();
    FUSION_PASS_CHECK(inputTensorOp == nullptr,
                      OP_LOGE(FUSED_OP_TYPE.c_str(), "inputTensorOp is null."),
                      return NOT_CHANGED);
```

中文解释：Conv3D + Add 的 `input1` 上游为 Reshape 时，若 Reshape 的算子描述为空，旧代码无法读取其输入描述，因此不融合。

### NC-009：R 路径中 Reshape input0 的描述不是一维

源码位置：`GetWeightNode`，208--214 行。

```cpp
auto inputTensor0 = inputTensorOp->GetInputDesc(0);
std::vector<int64_t> inputSize = inputTensor0.GetShape().GetDims();
FUSION_PASS_CHECK(inputSize.size() != 1,
                  OP_LOGI(FUSED_OP_TYPE.c_str(),
                          "The Node in front of Add:[%s]'s inputShapeSize %zu is not equal to 1.",
                          nodeInfrontOfAdd->GetName().c_str(), inputSize.size()),
                  return NOT_CHANGED);
```

中文解释：R 路径要求 Reshape 的数据输入 `input0` 在描述上是一维；rank 不是 1 时不融合。这里检查的是 Reshape 的输入描述，不是 Reshape 输出的消费者数量。

### NC-010：R 路径选出的第一个常量候选不是 fp16/fp32

源码位置：`GetWeightNode`，215--226 行。

```cpp
weights = ge::OpDescUtils::GetWeights(nodeInfrontOfAdd);
constInputNodes = GetConstOrDataInputs(nodeInfrontOfAdd);
FUSION_PASS_CHECK(
    constInputNodes[0]->GetOpDesc()->GetOutputDesc(0).GetDataType() != ge::DT_FLOAT16 &&
        constInputNodes[0]->GetOpDesc()->GetOutputDesc(0).GetDataType() != ge::DT_FLOAT,
    /* log */,
    return NOT_CHANGED);
```

中文解释：R 路径重新从 Reshape 解析 weight 和常量候选。旧代码要求过滤结果中的第一个候选输出 dtype 为 fp16 或 fp32；否则不融合。

注意：源码在访问 `constInputNodes[0]` 前没有先检查容器非空，因此“完全没有候选”不能仅凭本返回点解释为会稳定返回 `NOT_CHANGED`。

### NC-011：P 路径的直接 Data bias 不是一维

源码位置：`GetWeightNode`，228--235 行。

```cpp
} else if (casePlaceholderFusion) {
    ge::GeShape inNodeShape = inNodeDesc.GetShape();
    vector<int64_t> inNodeDim = inNodeShape.GetDims();
    FUSION_PASS_CHECK(inNodeDim.size() != 1,
        OP_LOGW(FUSED_OP_TYPE.c_str(),
                "BiasaddConvFusionPass cannot be applied for multi-dimensional bias."),
        return NOT_CHANGED);
```

中文解释：在满足 FixPipe、非 Conv3D、Tail input1 为普通 Data 且没有常量候选的 P 路径中，Data bias 必须是一维；否则不融合。

### NC-012：P 路径的一维 Data bias 维度未知

源码位置：`GetWeightNode`，236--238 行。

```cpp
FUSION_PASS_CHECK(PatternFusionUtil::IsUnknownShape(inNodeDim[0]),
    OP_LOGW(FUSED_OP_TYPE.c_str(),
            "BiasaddConvFusionPass cannot be applied for unknown bias shape."),
    return NOT_CHANGED);
```

中文解释：P 路径通过一维检查后，若唯一维度被旧框架认定为未知 shape，则不融合。

### NC-013：普通常量路径解析出的 weight 数量不等于 1

源码位置：`GetWeightNode`，247--250 行。

```cpp
FUSION_PASS_CHECK(weights.size() != 1,
    OP_LOGI(FUSED_OP_TYPE.c_str(),
            "The Node in front of biasAdd:[%s]'s weight size %zu is not equal to 1.",
            nodeInfrontOfAdd->GetName().c_str(), weights.size()),
    return NOT_CHANGED);
```

中文解释：除训练路径和已成功返回的 P 路径外，旧代码要求当前解析对象恰好得到一个 weight。数量为 0 或大于 1 时都不融合。

在普通 C 路径中解析对象是 Tail；在进入 Reshape 的 R 路径中，解析对象已改为 Reshape。

### NC-014：普通常量 bias 的 shape 调整没有成功

源码位置：`GetWeightNode`，251--253 行。

```cpp
FUSION_PASS_CHECK(AdjustShapeOfBiasWeight(conv, weights, biasShape) != SUCCESS,
    OP_LOGI(FUSED_OP_TYPE.c_str(),
            "The bias shape is not valid for node %s!", biasaddNode->GetName().c_str()),
    return NOT_CHANGED);
```

中文解释：这是上层汇总返回点。`AdjustShapeOfBiasWeight` 只要没有返回 `SUCCESS`，当前候选最终都按 `NOT_CHANGED` 处理。

它会透传 NC-001～NC-004 的原因；此外，该辅助函数在一维 Conv2D/DepthwiseConv2D 无法识别输出 `OriginFormat` 时返回 `FAILED`，这里也会把该结果转换成 `NOT_CHANGED`。因此 NC-014 是显式源码位置，但不是一个完全独立于 NC-001～NC-004 的图条件。

### NC-015：没有可用于连入 Conv 的 Const 或父图 Const 映射 Data 节点

源码位置：`GetWeightNode`，254--256 行。

```cpp
FUSION_PASS_CHECK(constInputNodes.empty(),
    OP_LOGI(FUSED_OP_TYPE.c_str(),
            "The bias %s's weight is empty!", biasaddNode->GetName().c_str()),
    return NOT_CHANGED);
```

中文解释：weight 数量和 shape 检查通过后，若仍找不到可作为实际 bias 来源节点的直接 Const 或父图 Const 映射 Data，则不融合。

## 5. `CheckParam` 中的 3 个返回位置

### NC-016：Conv 有一个以上的数据消费者节点

源码位置：`CheckParam`，271--274 行。

```cpp
if (conv->GetOutDataNodes().size() > 1) {
    OP_LOGI(FUSED_OP_TYPE.c_str(),
            "conv OutDataNodes size[%zu] is invalid, expect = 1",
            conv->GetOutDataNodes().size());
    return NOT_CHANGED;
}
```

中文解释：若 Conv 的数据输出被一个以上的下游节点使用，旧 Pass 不融合。这里统计的是下游数据节点数量。

### NC-017：Conv 没有任何数据输入节点

源码位置：`CheckParam`，277--280 行。

```cpp
int32_t inEdgesSize = conv->GetInDataNodes().size();
if (inEdgesSize <= 0) {
    OP_LOGI(FUSED_OP_TYPE.c_str(),
            "conv InDataNodes size[%d] is invalid, expect >= 1", inEdgesSize);
    return NOT_CHANGED;
}
```

中文解释：Conv 至少要有一个数据输入节点；完全没有数据输入时，旧 Pass 不融合。该检查本身没有要求输入节点数量必须等于 2。

### NC-018：Conv 的逻辑 bias input2 已经连接

源码位置：`CheckParam`，283--285 行。

```cpp
if (conv->GetInDataAnchor(2)->GetPeerOutAnchor() != nullptr) {
    OP_LOGI(FUSED_OP_TYPE.c_str(),
            "Biasadd_conv_fusion can not support conv op which has already bias");
    return NOT_CHANGED;
}
```

中文解释：本规则只处理原本不带 bias 的 Conv。若 Conv 的逻辑 `input2` 已经有上游连接，则不融合。

## 6. `Fusion` 中的 2 个状态透传点

以下两处没有直接写 `return NOT_CHANGED`，但会把辅助函数返回的 `NOT_CHANGED` 继续返回给框架。它们不产生新的拒绝原因，因此不计入前述 18 个显式位置。

### PROP-001：透传 `CheckParam` 的结果

源码位置：`Fusion`，300--301 行。

```cpp
Status result = CheckParam(conv, biasaddNode);
FUSION_PASS_CHECK(result != SUCCESS, , return result);
```

中文解释：NC-016～NC-018 任一条件成立时，`CheckParam` 返回 `NOT_CHANGED`，`Fusion` 原样返回。

### PROP-002：透传 `GetWeightNode` 的结果

源码位置：`Fusion`，324--327 行。

```cpp
result = GetWeightNode(biasaddNode, conv, weightNode, biasShape);
if (result != SUCCESS) {
    return result;
}
```

中文解释：NC-005～NC-015，以及经 NC-014 汇总的 NC-001～NC-004，最终都由这里原样返回。

## 7. 返回 `NOT_CHANGED` 时原图是否已经修改

上述 `NOT_CHANGED` 判断都发生在 `Fusion` 第 329 行开始执行控制边迁移和后续图修改之前。

`AdjustShapeOfBiasWeight` 在判断过程中只写入局部输出变量 `biasShape`；它没有修改计算图。因此这些路径在返回 `NOT_CHANGED` 时，没有进入连接 Conv bias、设置带 bias 属性或删除 Tail 的改图阶段。

## 8. 不属于 `NOT_CHANGED` 的情况

为避免把不同状态混在一起，以下旧代码路径不计入本文的 18 项：

- Conv、Tail 等必要对象为空时可能返回 `PARAM_INVALID`；
- 平台信息获取失败返回平台检查的失败状态；
- OpDesc 缺失、控制边迁移失败、连接 bias 失败、设置属性失败、删除 Tail 失败等返回 `FAILED`；
- Pattern 没有匹配到候选时不会进入本 `Fusion` 控制流，不能算作这里的 `return NOT_CHANGED`；
- `AdjustShapeOfBiasWeight` 的不支持格式分支自身返回 `FAILED`，但上层 NC-014 会把这个非成功结果转换为最终的 `NOT_CHANGED`。

## 9. 结论

按固定旧提交逐行统计，旧 Pass 有 **18 个显式 `return NOT_CHANGED` 源码位置**和 **2 个只负责透传状态的上层位置**。

这些返回位置共同表达三类宏观行为：

1. 普通常量 bias 的 weight 或 shape 不满足旧规则时不融合；
2. bias 来源不能按训练、R、P 或普通常量路径解析时不融合；
3. Conv 的公共图结构不满足旧规则时不融合。

本清单是控制流账目，不是封闭的负向图枚举；不能据此推断“除列出的 18 张具体图外，其余图都融合”。
