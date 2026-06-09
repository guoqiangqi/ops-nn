# GroupedQuantMax 代码审查问题报告

## 一、编译级语法错误（必须修复，否则编译失败）

### 问题 1：返回类型不匹配 — `op_api/grouped_quant_max.cpp`

**位置**: 第 34-39 行

**描述**: `GroupedQuantMax` 函数声明返回 `const aclTensor*`（单指针），但调用了 `GroupedQuantMaxAiCore`（返回 `std::array<aclTensor*, 2>`）。类型不兼容，无法编译。

**修改方案**: 修改 `GroupedQuantMax` 返回类型为 `std::array`，或拆分为两个输出参数：

```cpp
// 方案A：改为返回 array
const std::array<aclTensor*, GROUPED_QUANT_MAX_OUT_NUM> GroupedQuantMax(
    const aclTensor* x, const aclTensor* scale, const aclTensor* groupList,
    const char* roundMode, int64_t dstType, const aclTensor* y,
    const aclTensor* amax, aclOpExecutor* executor)
{
    return GroupedQuantMaxAiCore(x, scale, groupList, roundMode, dstType, y, amax, executor);
}
```

同时需要同步修改 `op_api/grouped_quant_max.h` 中的声明。

---

### 问题 2：对非 tuple 类型使用 std::get — `op_api/aclnn_grouped_quant_max.cpp`

**位置**: 第 288-289 行

**描述**: `opResult` 类型是 `const aclTensor*`（单指针），不能对其使用 `std::get<IDX_0>(opResult)`。

**修改方案**: 与问题 1 联动修复后，`opResult` 应该是 array 类型：

```cpp
auto opResults = l0op::GroupedQuantMax(...);
CHECK_RET(opResults[IDX_0] != nullptr, ACLNN_ERR_INNER_NULLPTR);
auto yComputeOut = opResults[IDX_0];
auto amaxComputeOut = opResults[IDX_1];
```

---

### 问题 3：重复变量声明 — `op_api/aclnn_grouped_quant_max.cpp`

**位置**: 第 293 行和第 296 行

**描述**: 同一作用域内声明了两个 `auto viewCopyResult`，编译报重复定义。

**修改方案**:

```cpp
auto viewCopyResultY = l0op::ViewCopy(yComputeOut, y, uniqueExecutor.get());
CHECK_RET(viewCopyResultY != nullptr, ACLNN_ERR_INNER_NULLPTR);

auto viewCopyResultAmax = l0op::ViewCopy(amaxComputeOut, amax, uniqueExecutor.get());
CHECK_RET(viewCopyResultAmax != nullptr, ACLNN_ERR_INNER_NULLPTR);
```

---

### 问题 4：指针解引用方式错误 — `op_host/quant_max_infershape.cpp`

**位置**: 第 105 行

**描述**: `groupListShape` 是 `const gert::Shape*`（指针），代码使用 `groupListShape.GetDim(0)` 应为 `groupListShape->GetDim(0)`。

**修改方案**:

```cpp
auto num_groups = groupListShape->GetDim(0);
```

---

### 问题 5：头文件与实现参数列表不匹配 — `op_host/arch35/`

**位置**: `.h` 第 44-46 行（声明 4 参数） vs `.cpp` 第 208-210 行（实现 5 参数）

**描述**: 头文件 `CheckShape` 声明为 `(xShape, scaleShape, yShape, amaxShape)`，但实现签名为 `(xShape, scaleShape, groupListShape, yShape, amaxShape)`，多了 `groupListShape` 参数。

**修改方案**: 统一头文件声明，添加 `groupListShape` 参数：

```cpp
ge::graphStatus CheckShape(
    const gert::Shape& xShape, const gert::Shape& scaleShape,
    const gert::Shape& groupListShape, const gert::Shape& yShape,
    const gert::Shape& amaxShape) const;
```

---

### 问题 6：未声明的成员变量 — `op_host/arch35/grouped_quant_max_tiling_arch35.cpp`

**位置**: 多处

**描述**: 以下变量在 `.cpp` 中使用但未在 `.h` 中声明：

| 变量 | 使用位置 | 说明 |
|------|----------|------|
| `groupListDtype_` | 第 117 行 | 缺少 `ge::DataType groupListDtype_` 成员 |
| `actCoreNum_` | 第 324, 399 行 | 头文件中是 `actualCoreNum_`，命名不一致 |
| `isGroup_` | 第 381 行 | 缺少成员声明 |
| `baseLen_` | 第 398, 402 行 | 缺少成员声明 |

**修改方案**: 在 `.h` 中补充声明，并统一 `actCoreNum_`/`actualCoreNum_` 命名：

```cpp
// 在 private 区域添加：
ge::DataType groupListDtype_{ge::DT_UNDEFINED};
int64_t isGroup_{0};
int64_t baseLen_{0};

// 统一命名为 actualCoreNum_，将 .cpp 中所有 actCoreNum_ 改为 actualCoreNum_
```

---

### 问题 7：函数名大小写不一致 — `op_host/arch35/grouped_quant_max_tiling_arch35.cpp`

**位置**: 第 373 行

**描述**: 调用 `CalcUBFactor(...)` 但头文件声明为 `CalcUbFactor(...)`，大小写不匹配导致链接错误。

**修改方案**: 统一为 `CalcUbFactor`：

```cpp
OP_CHECK_IF(
    (CalcUbFactor(cacheLine_ / dtypeSize) != ge::GRAPH_SUCCESS),
    ...);
```

---

### 问题 8：未定义变量引用 — `op_host/arch35/grouped_quant_max_tiling_arch35.cpp`

**位置**: 第 54 行

**描述**: `MergeInputShape(xInputShape)` — `xInputShape`（无下划线）不是成员变量也不是局部变量。成员变量名为 `xInputShape_`。但此处逻辑也有问题：`GetOpParam()` 中获取的 `xInputShape` 是局部变量，未赋值给成员 `xInputShape_`。

**修改方案**: 在 `GetOpParam()` 中保存 shape 到成员变量，并修改 DoTiling 调用：

```cpp
// GetOpParam() 末尾添加：
xInputShape_ = xInputShape;

// DoTiling 中改为：
MergeInputShape(xInputShape_);
```

---

### 问题 9：命名空间拼写错误 — `op_host/arch35/grouped_quant_max_tiling_arch35.cpp`

**位置**: 第 21 行

**描述**: `using namespace GrouepdQuantMaxOp;` — "Groue**pd**" 应为 "Group**ed**"。

**修改方案**:

```cpp
using namespace GroupedQuantMaxOp;
```

---

## 二、文档与代码描述不一致

### 问题 10：x 维度范围描述矛盾 — `docs/aclnnGroupedQuantMax.md`

**位置**: 文档返回值表格第 217 行

**描述**: 错误码描述写"x的shape维度不在**2-3**范围之内"，但代码实际检查和参数表格均为 **2-8**。

**修改方案**: 修改为 "x的shape维度不在2-8范围之内"。

---

### 问题 11：代码注释维度范围错误 — `op_api/aclnn_grouped_quant_max.cpp`

**位置**: 第 100 行

**描述**: 注释 `// x shape 检查：[2, 3]` 但实际检查范围是 `[2, 8]`。

**修改方案**: 修改注释为 `// x shape 检查：[2, 8]`。

---

### 问题 12：proto 注释缺少 group_list 输入描述 — `op_graph/grouped_quant_max_proto.h`

**位置**: 第 22-27 行 `@par Inputs` 部分

**描述**: `REG_OP` 实际注册了 3 个 INPUT（x, scale, group_list），但文档注释只描述了 x 和 scale，遗漏了 group_list。

**修改方案**: 在 `@par Inputs` 中补充 group_list 描述：

```cpp
 * @li group_list: A required 1D tensor of type INT64 with shape [num_groups],
 *                 specifying the cumulative group boundaries along dim-0. \n
```

---

### 问题 13：proto 中 scale shape 描述不一致 — `op_graph/grouped_quant_max_proto.h`

**位置**: 第 25-26 行

**描述**: 注释说 scale shape 为 `[1]`，但文档和 op_api 代码明确 scale shape 为 `[num_groups]`。

**修改方案**: 修改为 `shape [num_groups]`。

---

### 问题 14：proto 中 amax shape 描述不一致 — `op_graph/grouped_quant_max_proto.h`

**位置**: 第 41-42 行

**描述**: 注释说 amax shape 为 `[1]`，但文档和 infershape 代码明确 amax shape 为 `[num_groups]`。

**修改方案**: 修改为 `shape [num_groups]`。

---

### 问题 15：infershape 文件头注释 amax shape 错误 — `op_host/quant_max_infershape.cpp`

**位置**: 第 17 行

**描述**: 注释写 "Output amax: shape [1]"，但代码实现设置为 `[num_groups]`。

**修改方案**: 修改注释为 `Output amax: shape [num_groups]`。

---

## 三、文档示例代码错误 — `docs/aclnnGroupedQuantMax.md`

### 问题 16：错误的 include 路径

**位置**: 第 259 行

**描述**: `#include "aclnnop/grouped_aclnn_grouped_quant_max.h"` — 路径拼写多余。

**修改方案**: `#include "aclnnop/aclnn_grouped_quant_max.h"`

---

### 问题 17：groupList 相关变量未声明

**位置**: 第 380-384 行

**描述**: `groupListHostData`、`groupListShape`、`groupListDeviceAddr`、`groupListTensor` 使用但从未声明和初始化。

**修改方案**: 在示例中补充 groupList 变量声明：

```cpp
std::vector<int64_t> groupListShape = {1};
std::vector<int64_t> groupListHostData = {4};  // cumsum: 前1组共4行
void* groupListDeviceAddr = nullptr;
aclTensor* groupListTensor = nullptr;

ret = CreateAclTensor(groupListHostData, groupListShape, &groupListDeviceAddr, aclDataType::ACL_INT64, &groupListTensor);
```

---

### 问题 18：GetWorkspaceSize 调用缺少 groupList 参数

**位置**: 第 405-406 行

**描述**: 调用 `aclnnGroupedQuantMaxGetWorkspaceSize` 时缺少 `groupListTensor` 参数（8 个实参，应为 9 个）。

**修改方案**:

```cpp
ret = aclnnGroupedQuantMaxGetWorkspaceSize(
    xTensor, scaleTensor, groupListTensor, roundMode, dstType, yTensor, amaxTensor, &workspaceSize, &executor);
```

---

### 问题 19：第二段接口函数名错误

**位置**: 第 420 行

**描述**: 调用 `aclnnQuantMax(...)` 应为 `aclnnGroupedQuantMax(...)`。

**修改方案**: `ret = aclnnGroupedQuantMax(workspaceAddr, workspaceSize, executor, stream);`

---

### 问题 20：main 中测试函数名错误

**位置**: 第 457 行

**描述**: 调用 `aclnnQuantMaxTest(...)` 应为 `aclnnGroupedQuantMaxTest(...)`。

**修改方案**: `auto ret = aclnnGroupedQuantMaxTest(deviceId, stream);`

---

## 四、逻辑/代码质量问题

### 问题 21：IsShapeEquals 中无条件打印日志

**位置**: `op_api/aclnn_grouped_quant_max.cpp` 第 65 行

**描述**: `IsShapeEquals` 函数内有一条 `OP_LOGE` 调用，无论 shape 是否相等都会触发错误级别日志。这应该是调试遗留代码。

**修改方案**: 删除该行，或改为 `OP_LOGD` 级别：

```cpp
// 删除此行：
// OP_LOGE(ACLNN_ERR_PARAM_INVALID, "x shape %ld, y shape %ld", shape1.GetShapeSize(), shape2.GetShapeSize());
```

---

### 问题 22：WriteTilingData 使用 coreNum_ 而非 actualCoreNum_

**位置**: `op_host/arch35/grouped_quant_max_tiling_arch35.cpp` 第 391 行

**描述**: `context_->SetBlockDim(coreNum_)` 设置了总核数，但实际使用的核数是 `actualCoreNum_`（可能小于 coreNum_）。多余的核会空跑。

**修改方案**:

```cpp
context_->SetBlockDim(actualCoreNum_);
```

---

## 五、问题汇总

| 严重级别 | 数量 | 问题编号 |
|----------|------|----------|
| 编译错误 | 9 | #1-#9 |
| 文档不一致 | 6 | #10-#15 |
| 示例代码错误 | 5 | #16-#20 |
| 逻辑问题 | 2 | #21-#22 |
| **合计** | **22** | |
