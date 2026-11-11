# 实现说明（不对外，代码上库评审需要）

（暂时只对内。按用户模板，内部实现说明及附录不作为正式对外API文档发布；本次要求在PR中提供评审入口，采用独立内部附属材料，正式上库/公开发布前按仓库规范清理。）

> 本稿日期：2026-11-11。关联PR：[ops-nn !14010](https://gitcode.com/cann/ops-nn/merge_requests/14010)。本说明覆盖M01～M05：有长度tensor时忽略max；cuQ条件必传；isCausal改为maskType。A2/A5普通包、插桩包及接口回归已完成；具体数量、性能范围和未验证项见[本轮验证报告](../interface_contract_m01_m05_validation.md)。计算图解释实际HostAPI链路，不代替设备验收证据。

本说明对应M01～M05。M06暂缓：保留现有Y4/8/16/128、W8/16/32、有序/无序、显式/补尾路径，blockY默认8；本轮maskType仍仅接受1。G字段仍使用numQUnionGroups，不收缩现有ATK规格。以下计算图以Y128/W8为示例，不是全局规格限制。

## 计算图一

场景：blockY=128、unionSize=8，输入采用前缀存储，`isInputIdxSorted=true`、`residualBlockMode=0`、`maskType=1`。此图演示有序且residual=0，按各query有效前缀计算块并集，输出升序块ID、并集数量和token级exactMask。

```mermaid
flowchart TD
    I["sparseIdx / sparseCount"] --> C1["l0op::Contiguous"]
    Q["cuSqlenQ（必传）"] --> C2["l0op::Contiguous"]
    O["cuSqlenKv / seqUsedQ / seqUsedKv（按组合传入）"] --> C3["非空输入：l0op::Contiguous"]
    A["属性及输出描述符"] --> P["CheckParams：校验组合、shape、dtype、容量和范围"]
    P --> C1
    P --> C2
    P --> C3
    C1 --> U["l0op::UnionSparseGen（融合AICore算子）"]
    C2 --> U
    C3 --> U
    U --> V1["l0op::ViewCopy"]
    U --> V2["l0op::ViewCopy"]
    U --> V3["l0op::ViewCopy"]
    V1 --> O1["unionSparseIdx"]
    V2 --> O2["unionSparseCount"]
    V3 --> O3["exactMask"]
```

说明：所有输入和输出描述符均先参与CheckParams；图中为可读性只画出主要数据边。L0内部依据显式G/Lmax及自动U分配中间输出描述符，将融合算子加入执行计划，随后通过三路ViewCopy写到调用方的输出。`GetWorkspaceSize`阶段构造执行计划，第二阶段接口在指定stream上执行，不应将图理解为Host立即计算出tensor结果。

## 计算图二

场景：blockY=128、unionSize=8，固定请求槽位存储，`cuSqlenQ=nullptr`，`seqUsedQ/seqUsedKv`必传，`maskType=1`。这是M02新增的固定槽位寻址路径。

```mermaid
flowchart TD
    X["sparseIdx[H,T,K] / sparseCount / seqUsedQ[B] / seqUsedKv[B]"] --> P["CheckParams：B来自seqUsedQ.shape；校验T可被B整除"]
    P --> C["非空输入：l0op::Contiguous；不处理空cuQ"]
    C --> U["l0op::UnionSparseGen：固定槽位定位"]
    S["Sq=T/B；qBase[b]=b*Sq；有效长度取seqUsed"] --> U
    U --> V["三路l0op::ViewCopy"]
    V --> O["三个输出；G仍按有效长度逐请求求和"]
```

不创建完整的合成cuQ GM中间tensor，不对空cuQ发起Contiguous或Device搬运。B=0的情况必须单独处理，不能除以0。省略cuQ不表示任意packed TND输入均可这样调用；模型接入层必须保证固定槽位排列。

## 计算图三

场景：输出总组数G=0且输入/属性/输出描述符校验通过。

```text
输入与输出描述符、属性
    → CheckParams
    → 创建空执行计划
    → workspaceSize=0，返回executor
```

不加入UnionSparseGen AICore任务，不执行三路ViewCopy。空输出仍必须具有正确的shape和dtype，不能把空指针当成空tensor。

# 附录（不对外，代码上库评审需要）

（暂时只对内；不并入正式对外ACLNN文档。按本次源码核对；验证状态单独记录，不以设计说明代替设备结果。）

## 1. 归属领域

`ops-nn/index`。

算子正式目录：`index/union_sparse_gen`。本算子属于稀疏metadata预处理，不是attention主体计算算子。

## 2. Pytorch AtenIR

无对应的PyTorch原生aten算子。当前通过自定义Torch接口调用ACLNN；不能填写为不存在的`aten::union_sparse_gen`。

目标低层自定义schema（本轮整改实施后）：

```text
cann_ops_nn::union_sparse_gen_launch(
    Tensor sparse_idx,
    Tensor sparse_count,
    Tensor? cu_sqlen_q=None,
    Tensor? cu_sqlen_kv=None,
    Tensor? seq_used_q=None,
    Tensor? seq_used_kv=None,
    int block_x=1,
    int block_y=8,
    int union_size=8,
    int mask_type=1,
    int max_q_seqlen=-1,
    int max_kv_seqlen=-1,
    int layout_sparse_pattern=4,
    bool is_input_idx_sorted=True,
    int residual_block_mode=0,
    int num_q_union_groups=0,
    int max_logical_blocks=1
) -> (Tensor, Tensor, Tensor)
```

低层G/Lmax的0/1默认值不是通用自动推导标志。非空输入应由调用方提供正确几何；公共Python包装层使用CPU长度元数据计算后调用低层入口。

对应目标ACLNN接口：

```cpp
aclnnStatus aclnnUnionSparseGenGetWorkspaceSize(
    const aclTensor* sparseIdx,
    const aclTensor* sparseCount,
    const aclTensor* cuSqlenQ,
    const aclTensor* cuSqlenKv,
    const aclTensor* seqUsedQ,
    const aclTensor* seqUsedKv,
    int64_t blockX,
    int64_t blockY,
    int64_t unionSize,
    int64_t maskType,
    int64_t maxQSeqlen,
    int64_t maxKvSeqlen,
    int64_t layoutSparsePattern,
    bool isInputIdxSorted,
    int64_t residualBlockMode,
    int64_t numQUnionGroups,
    int64_t maxLogicalBlocks,
    aclTensor* unionSparseIdx,
    aclTensor* unionSparseCount,
    aclTensor* exactMask,
    uint64_t* workspaceSize,
    aclOpExecutor** executor);

aclnnStatus aclnnUnionSparseGen(
    void* workspace,
    uint64_t workspaceSize,
    aclOpExecutor* executor,
    aclrtStream stream);
```

## 3. AtenIR参数描述

以下描述的是上述自定义接口。GPU/CPU列不虚构原生框架后端支持：本交付是Ascend NPU实现，CPU标杆仅用于校验。

| 类型 | 名称 | 描述 | GPU支持的数据类型 | CPU支持的数据类型 |
| --- | --- | --- | --- | --- |
| 输入 | sparse_idx | INT32，`[H,T,K]`，逐query选择的块ID，有效范围由count指定 | 不适用，无该原生aten实现 | 不适用，测试标杆不作为生产CPU后端 |
| 输入 | sparse_count | INT32，`[H,T]`，每行有效前缀长度 | 同上 | 同上 |
| 可选输入 | cu_sqlen_q | INT32，`[B+1]`，前缀存储模式必传；固定槽位模式可空 | 同上 | 同上 |
| 可选输入 | cu_sqlen_kv | INT32，`[B+1]`，KV存储前缀；PA接入不传 | 同上 | 同上 |
| 可选输入 | seq_used_q | INT32，`[B]`，有效Q长度；固定槽位模式必传 | 同上 | 同上 |
| 可选输入 | seq_used_kv | INT32，`[B]`，有效KV长度；无cuKV或固定槽位模式必传 | 同上 | 同上 |
| 属性 | block_x | int，仅1 | 不适用 | 不适用 |
| 属性 | block_y | int，4/8/16/128，默认8 | 不适用 | 不适用 |
| 属性 | union_size | int，8/16/32，默认8 | 不适用 | 不适用 |
| 属性 | mask_type | int，当前仅1=causal，默认1 | 不适用 | 不适用 |
| 属性 | max_q_seqlen | int，默认-1；有规定的Q长度tensor时忽略 | 不适用 | 不适用 |
| 属性 | max_kv_seqlen | int，默认-1；有规定的KV长度tensor时忽略 | 不适用 | 不适用 |
| 属性 | layout_sparse_pattern | int，当前仅4 | 不适用 | 不适用 |
| 属性 | is_input_idx_sorted | bool，true/false；true表示有效前缀的排序承诺 | 不适用 | 不适用 |
| 属性 | residual_block_mode | int，0/1，默认0 | 不适用 | 不适用 |
| 属性 | num_q_union_groups | int，G，低层接口需与有效长度分组一致 | 不适用 | 不适用 |
| 属性 | max_logical_blocks | int，Lmax，低层资源和容量几何提示 | 不适用 | 不适用 |
| 输出 | union_sparse_idx | INT32，`[H,G,U]`，升序去重；padding=-1 | 不适用 | 不适用 |
| 输出 | union_sparse_count | INT32，`[H,G]` | 不适用 | 不适用 |
| 输出 | exact_mask | INT32，`[H,G,U*Y]`，membership位图叠加causal；padding=0 | 不适用 | 不适用 |

## 4. HostAPI接口约束

| 功能维度 | 已支持/目标支持 | 应支持但未支持 |
| --- | --- | --- |
| 数据类型 | 当前及目标输入/输出tensor为INT32，标量按接口定义；无dtype自动转换 | 本轮无承诺新增dtype；其他类型不支持 |
| 数据格式 | kernel使用ND；Host接受的公共格式以CheckTensor与Contiguous实际行为为准，私有格式拒绝 | 不承诺私有分形格式 |
| 空Tensor | 当前G=0时校验后返回空执行计划；M02新增B=0等组合需专项验证 | 不支持以空指针代替必需的输出tensor |
| 非连续Tensor | 当前Host通过Contiguous处理输入、三路ViewCopy写出，设计允许非连续；最终能力以定向测试为准 | 不承诺任何未验证的特殊view或非法重叠存储 |
| 长度组合 | 当前前缀模式；目标另支持M02固定槽位省略cuQ | 不支持缺少实际长度输入，仅靠max属性替代 |
| mask类型 | maskType=1，保持右下对齐 | maskType=0及其他类型本轮不实现 |
| 排序/尾部 | 保留已有有序/无序及residual=0/1融合路径 | 不把外部排序流水线作为内部实现 |

低性能场景：

- 不在本稿填未经验证的慢规格或数值。采用哪个算法由现有tiling/key和资源计划决定。
- 非连续输入/输出可能增加Contiguous/ViewCopy成本；其性能与连续tensor调用不必相同。
- 输出exactMask较大时，字节量随`H*G*U*Y`增长。HostAPI内部中间输出及ViewCopy的workspace规划也必须计入资源说明，不能只统计外部三个输出。
- 小算子拼接性能对照属于验证流水线，不是本算子的内部执行图；性能报告另附PR。

未支持类型说明：

- 非INT32的tensor输入按当前接口拒绝，不隐式Cast。
- INT64的GBSA cu前缀与当前Union INT32接口不同；接入方转换时必须确保不溢出。本轮不新增INT64 cu实现。
- maskType其他枚举不等价于已支持。后续扩展时需同时补尾部/可见范围、writer、标杆和下游联调，不只放宽Host判断。

边界值场景说明：

- 所有数据和输出是整数，不涉及NaN/Inf约定；不能照抄浮点算子边界说明。
- 精度要求是三个完整INT32输出逐位一致，包括padding。W32的bit31位模式保留；本轮不因M06未实施而改变已有规格。
- 保留旧负causal边界行为；合法列表中causal后mask全零的块在mode0下仍保留，并集不因此缩短。
- residual=0不隐式追加尾部；residual=1保留已有虚拟尾部规则。显式选择末块仍应用KV末端与causal屏蔽。
- 输出容量`U=min(W*(K+residual),Lmax)`；乘法、字节数和地址范围先检查溢出，不允许静默截断。
- max属性的数值不参与上述计算，也不能掩盖非法的实际长度或输出shape。

## 5. HostAPI异常处理

以下场景应在Host可获得的信息范围内出现参数校验异常，实际错误码和DFX字段以最终源码及测试为准：

- sparseIdx、sparseCount、三个输出、workspaceSize或executor为空指针。
- 对应模式所需的长度输入缺失：前缀存储要求cuQ；固定槽位无cuQ时要求seqUsedQ/KV；KV既无cuKV也无seqUsedKV。
- tensor dtype、rank或格式不符合接口；长度描述符的batch维度不一致。
- 固定槽位模式T不能被非零B整除；B=0但T不为0；非法的负shape或字节/地址范围溢出。
- blockX不等于1、blockY不在{4,8,16,128}、unionSize不在{8,16,32}、layoutSparsePattern不等于4、residualBlockMode不在{0,1}，或maskType不等于1。
- G/Lmax不在允许范围、U计算溢出、三个输出shape或dtype与计算几何不匹配。
- 执行器创建、Contiguous、内部输出描述符分配、launcher或ViewCopy失败；保留已有下层错误原因，不统一覆盖为泛化参数错误。

长度值的责任边界：公共Torch包装层拿到CPU长度时检查前缀与seqUsed实际值；ACLNN直调在无回读设计下只能验证描述符与显式几何，不能宣称它在Host已检查Device端所有前缀、seqUsed、count或ID的内容。调用方必须保证真实长度与G/Lmax一致。无cuQ的调用是否确属固定槽位、PA禁止cuKV等下游layout约束由掌握layout的适配层执行。

有合法长度tensor时maxQ/maxKV数值被忽略，不应仅因小于实际长度、等于0或等于-2而报告参数错误；ABI参数类型仍需合法。

## 6. 兼容性说明

- 功能兼容性：保持旧Step数学并集、有效长度、causal、padding及bit31语义；新固定槽位输入与其等价前缀输入逐位一致后验收。不宣称与不存在的PyTorch原生aten接口完全兼容。
- 平台兼容性：目标覆盖现有A2/A5实现；A3按既有产品支持说明标注，不把它等同于新增实机验证。各平台状态由本轮报告明确。
- 接口兼容性：`isCausal: bool`改为`maskType: int64_t`，Python关键字改为mask_type，cuQ由必选变为条件可选；G字段名和blockY默认值8保持不变；所有相关调用方和安装包须同步迁移并重编译，不能假定旧二进制ABI兼容。
- 行为兼容性：旧合法默认causal调用的输出不变；正数max从上界改为被忽略，-2等旧数值负例改为合法忽略，属于明确的校验放宽；缺少实际长度仍报错。
- 性能兼容性：不修改主要算法偏好、UB配额、writer和tilingkey划分；是否无新增回退由本轮同输入A/B报告判定，不预先承诺加速。
- 资源兼容性：输出公式与低层G/Lmax责任保持；新增固定槽位只调整定位。若tiling data变化，Host/kernel必须使用同一构建，不混装旧包。
- 错误处理兼容性：删除max上界/范围旧错误和无条件cuQ空指针错误，新增条件长度组合及maskType支持值错误；参数名、返回码和DFX测试同步。

## 1.1.4 IR定义

以下为本次GE原型，对照实际`op_graph/union_sparse_gen_proto.h`逐项核对：

```cpp
REG_OP(UnionSparseGen)
    .INPUT(sparse_idx, TensorType({DT_INT32}))
    .INPUT(sparse_count, TensorType({DT_INT32}))
    .OPTIONAL_INPUT(cu_sqlen_q, TensorType({DT_INT32}))
    .OPTIONAL_INPUT(cu_sqlen_kv, TensorType({DT_INT32}))
    .OPTIONAL_INPUT(seq_used_q, TensorType({DT_INT32}))
    .OPTIONAL_INPUT(seq_used_kv, TensorType({DT_INT32}))
    .OUTPUT(union_sparse_idx, TensorType({DT_INT32}))
    .OUTPUT(union_sparse_count, TensorType({DT_INT32}))
    .OUTPUT(exact_mask, TensorType({DT_INT32}))
    .ATTR(block_x, Int, 1)
    .ATTR(block_y, Int, 8)
    .ATTR(union_size, Int, 8)
    .ATTR(mask_type, Int, 1)
    .REQUIRED_ATTR(max_union_sparse_count, Int)
    .REQUIRED_ATTR(num_q_union_groups, Int)
    .REQUIRED_ATTR(max_logical_blocks, Int)
    .ATTR(max_q_seqlen, Int, -1)
    .ATTR(max_kv_seqlen, Int, -1)
    .ATTR(layout_sparse_pattern, Int, 4)
    .ATTR(is_input_idx_sorted, Bool, true)
    .ATTR(residual_block_mode, Int, 0)
    .OP_END_FACTORY_REG(UnionSparseGen)
```

GE原型中的max_union_sparse_count是内部派生几何；正式ACLNN不新增可手动调节该容量的参数。cuQ等输入在原型上可选，其条件必传关系由HostAPI/tiling校验及文档约定共同表达。
