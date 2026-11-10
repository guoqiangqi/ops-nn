# aclnnSwigluGroupQuantV3

## 功能说明

V3 在 [aclnnSwigluGroupQuantV2](aclnnSwigluGroupQuantV2.md) 的参数末尾、输出参数之前新增 `int64_t groupListType`，用于指定 `groupIndexOptional` 的格式。其他参数及量化计算沿用原接口，支持的量化模式和数据类型仍受算子及目标平台约束。

| groupListType | groupIndexOptional | 语义 |
| --- | --- | --- |
| 1 | 可选，一维 INT64 `[G]` | 每个元素为对应组的 token 数。默认模式，与 V1/V2 兼容。 |
| 2 | 必填，连续的 INT64 `[E, 2]` | 每行为 `[group_id, count]`，仅第二列 count 参与计算。 |

`0`（累计边界模式）及其他值不支持。count 必须非负；Block/MX/HiFloat4 的 pair 归约沿用参考实现，count 及其总和须处于 int32 非负范围。pair 模式的 group_id 不参与求和、索引或 token 重排。输入张量不按 group_id 进行 gather。

对于 Block FP8、MX FP8/FP4（以及支持的平台上的 HiFloat4），有效 token 数为 `min(sum(count), T)`，只保证此前缀对应的输出有效；输出形状保持不变。例如 `[2, 3, 0]` 和 `[[7, 2], [1, 3], [9, 0]]` 分别以类型 1 和类型 2 传入时，都表示前 5 个 token 有效。

HiFloat8 的静态/动态按组量化沿用原有分组行为，类型 2 按二元组的行顺序划分 token。静态输入 scale 和动态输出 yScale 按 pair 行顺序对应，长度为 `E`，不使用 group_id 作为 scale 下标；各组 count 总和应不超过 `T`。其尾部补零和 yOrigin 行为沿用原实现。

`quantMode=5` 仍不支持 groupIndexOptional 和 scaleOptional，所以该模式使用 `groupListType=1` 且这两个输入均为 `nullptr`。`alpha`、`bias` 的原有模式约束保持不变。

Torch 接口暂不暴露该参数，继续调用 V1/V2，默认使用 count 模式。

## 接口原型

```cpp
aclnnStatus aclnnSwigluGroupQuantV3GetWorkspaceSize(
    const aclTensor* x,
    const aclTensor* weightOptional,
    const aclTensor* groupIndexOptional,
    const aclTensor* scaleOptional,
    int64_t dstType,
    int64_t quantMode,
    int64_t blockSize,
    bool roundScale,
    double clampLimit,
    double dstTypeMax,
    bool outputOrigin,
    double alpha,
    double bias,
    int64_t groupListType,
    const aclTensor* yOut,
    const aclTensor* yScaleOut,
    const aclTensor* yOriginOut,
    uint64_t* workspaceSize,
    aclOpExecutor** executor);

aclnnStatus aclnnSwigluGroupQuantV3(
    void* workspace,
    uint64_t workspaceSize,
    aclOpExecutor* executor,
    aclrtStream stream);
```

先调用 GetWorkspaceSize 获取 executor 和 workspace 大小，再分配 workspace 并调用执行接口。非法 groupListType、类型 2 缺失 groupIndexOptional、类型 1 输入非一维、类型 2 输入非 `[E, 2]` 时返回错误。

接口由 `op_host/swiglu_group_quant_def.cpp` 中的 `.Version(3)` 属性定义在构建时生成；V1/V2 的函数签名保持不变，自动补齐 `group_list_type=1`。

## 调用示例

参见 [test_aclnn_swiglu_group_quant_v3.cpp](../examples/test_aclnn_swiglu_group_quant_v3.cpp)。

```bash
source /home/luyoubing/ascend/cann/set_env.sh
bash build.sh --pkg --soc=ascend950 --ops=swiglu_group_quant -j8
```
