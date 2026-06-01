---
name: reduce-op-infershape-design
description: Reduce 类算子（sum / mean / max / min / prod / euclidean_norm / var / std / norm 等）的 host infershape 设计模式 —— axes 输入形态（tensor vs attr）、空 axes 语义（NumPy identity vs TF/PyTorch all-reduce）、keep_dims 可选默认值、unknown rank 兜底、Ops::Base 公共 helper 的使用与限制。覆盖 reduce_var 风格（attr-axes）与全自定义（tensor-axes）两套常见写法的取舍。
type: reference
---

# Reduce 类算子 Infershape 设计

reduce 类算子的 infershape 看似简单（"按 axes 把 dim 设 1 或删除"），但**语义边界点很多**，不同算子对同一边界做不同选择。本文沉淀这些取舍点，给后续 reduce 算子的 infershape 设计提供一份决策清单。

参考实现：
- `ops-nn/norm/euclidean_norm/op_host/euclidean_norm_infershape.cpp`（全自定义，TF/PyTorch 语义，tensor-axes）
- `ops-math/math/reduce_var/op_host/reduce_var_infershape.cpp`（reduce_var 风格，attr-axes）
- 公共 helper：`opbase/include/op_common/op_host/infershape_reduce_util.h`

配套：[[reduce-normal-pattern-design]] §1.0–1.1（host / framework 输入契约 / pattern 合轴）；[[reduce-design-pitfalls]]。

---

## 一、Reduce 算子的 4 个语义维度

### 1.1 axes 的载体

| 载体 | 典型算子 | infershape 入口 |
|---|---|---|
| **input tensor**（IndexNumberType，int32 / int64）| reduce_sum / reduce_mean / euclidean_norm | `GetInputTensor(axes_idx)`；需配 `InputsDataDependency({axes_idx})` |
| **attr ContinuousVector**（int64）| reduce_var / reduce_std_v2 | `attrs->GetAttrPointer<gert::ContinuousVector>(...)` |

### 1.2 空 axes 语义（最容易踩坑）

`axes` 长度为 0 时，框架间语义不同：

| 语义 | 输出 | 出处 |
|---|---|---|
| **NumPy identity** | `np.sum(x, axis=())` = 原值 | `Ops::Base::InferShape4Reduce`（axesSize==0 `*outShape = *inShape`） |
| **TF / PyTorch all-reduce** | `tf.reduce_sum(x, axis=[])` / `torch.sum(x, dim=[])` = 标量 | reduce_var / reduce_std_v2 / euclidean_norm：把 axes 展开成 `[0..rank-1]` |

选哪个由 op 对标的上游框架决定。**infershape 必须与 tiling 端对 axes 的处理保持一致**，否则 graph 编译时 output rank 对不上。

### 1.3 keep_dims 的形态

| 形态 | infershape 端处理 |
|---|---|
| REQUIRED bool | `OP_CHECK_NULL` + 直接解引用 |
| **OPTIONAL bool**（推荐）| `const bool keepDims = (p == nullptr) ? kDefault : *p;`，默认值与 op_def `.Bool(default)` 对齐 |

> 即使 op_def 写了 `AttrType(OPTIONAL).Bool(false)`，**runtime 仍可能传入 nullptr**（上游图未传该 attr 时）。`OP_CHECK_NULL_WITH_CONTEXT` 会直接 FAILED，**`?:` 兜底是必须的**。其它 OPTIONAL 标量 attr 同此。

### 1.4 输出个数

reduce_var / reduce_std_v2 是多输出（var + mean / std + mean）。**GE 没有"可选输出"概念**——所有声明的 output 都会被分配内存，infershape 必须为每个 output 推 shape，否则 runtime 拿到 garbage。多输出同 shape 时直接 `*meanShape = *varShape` 复制即可。

---

## 二、两套写法的对照

### 2.1 reduce_var 风格：attr-axes + helper

```cpp
auto axesShape = attrs->GetAttrPointer<gert::ContinuousVector>(ATTR_INDEX_AXES);
OP_CHECK_NULL_WITH_CONTEXT(context, axesShape);

if (Ops::Base::IsUnknownRank(*inShape)) {
    Ops::Base::SetUnknownRank(*outShape);
    return GRAPH_SUCCESS;
}

std::vector<int64_t> axes;
int64_t axesSize = axesShape->GetSize();
if (axesSize == 0) {
    axes.resize(inputDimNum);
    for (int64_t i = 0; i < inputDimNum; i++) axes[i] = i;    // ★ all-reduce
} else {
    auto axesData = static_cast<const int64_t*>(axesShape->GetData());
    axes.assign(axesData, axesData + axesSize);
}

const bool* attrKeepDims = attrs->GetAttrPointer<bool>(ATTR_KEEPDIM);
bool keepDims = (attrKeepDims == nullptr) ? false : (*attrKeepDims);    // ★ nullptr 兜底

ge::graphStatus stat = keepDims
    ? Ops::Base::ReduceDimsWithKeepDims<int64_t>(inShape, axes.data(), axes.size(), outShape)
    : Ops::Base::ReduceDimsWithoutKeepDims<int64_t>(inShape, axes.data(), axes.size(), outShape);

if (stat == ge::GRAPH_SUCCESS) *meanShape = *varShape;        // ★ 多输出复制
```

**适用**：axes 是 attr；空 axes 走 all-reduce；keep_dims OPTIONAL；不需要 infershape 端越界 / 重复 axes 报错（helper 自己处理越界，重复 axes 幂等）。

### 2.2 全自定义：tensor-axes + 越界 / 重复检查

```cpp
// 1) unknown rank 透传
if (Ops::Base::IsUnknownRank(*xShape)) { Ops::Base::SetUnknownRank(*yShape); return GRAPH_SUCCESS; }

// 2) keep_dims OPTIONAL 兜底
const bool* p = attrs->GetAttrPointer<bool>(kAttrKeepDimsIdx);
const bool keepDims = (p == nullptr) ? kKeepDimsDefault : *p;

// 3) axes 是 const tensor；runtime 未知 → unknown rank 输出（不要 FAILED）
const gert::Tensor* axesTensor = context->GetInputTensor(kInputAxesIdx);
if (axesTensor == nullptr) { Ops::Base::SetUnknownRank(*yShape); return GRAPH_SUCCESS; }

// 4) tensor 解析 + 空 axes all-reduce + 越界 / 重复检查（与 tiling::ParseAxesTensor 一致）
std::vector<int64_t> axes;
if (!LoadAxesFromTensor(axesTensor, xRank, axes, errMsg)) return GRAPH_FAILED;

// 5) 调 helper 推导
return keepDims
    ? Ops::Base::ReduceDimsWithKeepDims<int64_t>(xShape, axes.data(), axes.size(), yShape)
    : Ops::Base::ReduceDimsWithoutKeepDims<int64_t>(xShape, axes.data(), axes.size(), yShape);
```

`LoadAxesFromTensor` 骨架：
- `axesNum == 0` → all-reduce 展开 `axes = [0..xRank-1]`
- 否则按 `axesTensor->GetDataType()` 走 int32 / int64 分支读 data 指针
- 每个元素做范围检查（`v < -xRank || v >= xRank` → FAILED）+ 负数归一化（`+= xRank`）+ `std::set` 去重（重复 → FAILED）

**适用**：axes 是 tensor 且要 all-reduce 语义；或需要 infershape 端早拒绝越界 / 重复 axes（与 tiling axes 解析同步报错）、unknown rank / nullptr 兜底、跨 int32 / int64 解析等任一情形。

---

## 三、决策树

```
axes 的载体？
├─ tensor input → §2.2（全自定义，与 tiling::ParseAxesTensor 一致）
└─ attr        → §2.1（reduce_var 风格，helper + 自定义骨架）
```

> opbase 一行式 `Ops::Base::InferShape4Reduce`：tensor-axes + 空 axes = NumPy identity + keep_dims REQUIRED 三条同时满足才能用。对标 TF / PyTorch 的算子大多需要 all-reduce 语义，直接走 §2.2，否则空 axes 会与 tiling 端 `PadAraIfPureA` 行为对不上。改 helper 源码不可取（影响所有用 helper 的算子）。

---

## 四、`Ops::Base` 公共 helper 参考

放在 `opbase/include/op_common/op_host/`：

| Helper | 行为 | 注意 |
|---|---|---|
| `IsUnknownRank` / `SetUnknownRank(Shape&)` | unknown rank 判定 / 标记 | unknown rank 透传必备 |
| `ReduceDimsWithKeepDims<T>(xShape, axes, n, outShape)` | `outShape = xShape`，每个 axes[i] 对应 dim 设 1 | 内含 `CheckAxisBounds`，越界返 FAILED；**不去重**（重复 axes 幂等设 1）|
| `ReduceDimsWithoutKeepDims<T>(xShape, axes, n, outShape)` | 输出 = 所有 `j ∉ axes` 的 `xShape[j]` 拼接 | 内含 `CheckAxisBounds`；**不去重**（重复 axes 不影响结果）|
| `InferShape4Reduce(context)` | tensor-axes + identity 空 axes + REQUIRED keep_dims 一行式 | NumPy 语义，与 TF/PyTorch all-reduce 不兼容；见 §三 注 |

helper **不做**：重复 axes 检查（要早拒绝自己 `std::set` 去重）；axes 与 broadcast 维度交互。helper **做对的边界**：scalar input（rank=0）下 `ReduceDimsWith*` 两个都安全（前者 isScalar 早退，后者 dimNum=0 不进循环）。

---

## 五、与 host tiling 的契约

infershape 与 tiling 都消费 axes + keep_dims，**必须算出一致的 output shape / rank**。常见不一致：

| 不一致 | 后果 | 修复 |
|---|---|---|
| infershape 与 tiling 对空 axes 取不同语义 | output rank 不匹配 → graph compile 失败 / runtime OOB | 二者按上游对标统一选一种 |
| infershape 不拒绝重复 axes，tiling 拒绝 | infershape pass / tiling fail → 报错点离用户远 | infershape 端同样拒绝（§2.2 风格）|
| infershape 不处理 unknown rank | runtime 不传 rank 时崩 | infershape 端 `SetUnknownRank` 透传 |
| keep_dims OPTIONAL 不兜底 | infershape `OP_CHECK_NULL` → FAILED | `(p == nullptr) ? false : *p` |

> **空 tensor 的 infershape**：输入是空 tensor（∃ axis size==0）时，`ReduceDimsWith*` helper 不做特殊处理——它按 axes 删 / 设 1 dim 值，dim==0 自然保留 0。

---

## 六、设计误题集

### 6.1 空 axes 语义选错（最常见）
- **错**：infershape 端空 axes 语义与算子上游对标 / tiling 端实现不一致（例：照搬 `Ops::Base::InferShape4Reduce` 给对标 TF 的算子，infershape 走 identity，tiling 走 all-reduce → output rank 对不上）
- **正**：identity 或 all-reduce，与算子上游对标 + tiling axes 处理同步选定（infershape 端展开为 `[0..rank-1]` 或保持原 shape）

### 6.2 OPTIONAL keep_dims 用 OP_CHECK_NULL
- **错**：`OP_CHECK_NULL_WITH_CONTEXT(context, keepDimsPtr); const bool keepDims = *keepDimsPtr;`
- **正**：`(p == nullptr) ? kDefault : *p;`，默认值与 op_def `.Bool(default)` 对齐

### 6.3 InputsDataDependency 与 TilingInputsDataDependency 都要配
- **错**：只配 `IMPL_OP_INFERSHAPE.InputsDataDependency({1})`，tiling 端忘了 `TilingInputsDataDependency({1})` → tiling 阶段 `GetInputTensor(1)` 拿不到 data
- **正**：tensor-axes 的 reduce 算子，infershape + tiling 都要声明值依赖（同一 index）
