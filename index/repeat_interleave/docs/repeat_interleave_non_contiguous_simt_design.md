# RepeatInterleave 非连续输入 SIMT 实现走读

> 从 aclnn 到 tiling 到 kernel 的完整链路梳理

## 0. 文档信息

| 项 | 值 |
|---|---|
| 代码基线 | `repeat_interleave_nc_single_commit`，HEAD `e38a1f1de` |
| 适用架构 | RegBase（DAV_3510/9201/9202，含 Ascend950/350、Ascend960 A6 等），本目录算子注册 `ascend950`、`ascend350`、`ascend960dt`、`ascend960pr` |
| 涉及接口 | `aclnnRepeatInterleaveWithDim`、`aclnnRepeatInterleaveIntWithDim` |
| tiling key | `301`、`302`、`303`、`304` |
| 相关源码 | `index/repeat_interleave/op_api`、`op_host/arch35`、`op_kernel/arch35` |
| 说明 | 本文只梳理当前 SIMT 视图直传方案；不展开无 dim 接口，不对比 NDDMA 分支（key 103） |

**一句话结论**：非连续 `self` 不再先做 `Contiguous` 物化，而是用 `CreateView` 把 viewShape、viewStrides、viewOffset 原样带到 tiling；tiling 由优先级最高的 `RepeatInterleaveTilingKernelSimt` 接管，按“数据宽度 × 前缀和路由”生成 key 301~304；kernel 端先用 `CumSumExclusive`（GM 档）或本核 SIMD 扫描（UB 档）得到 repeats 前缀和，再用 SIMT VF 逐输出元素完成“输出下标 → 行主序坐标 → 替换 repeat 轴源行 → stride 点积”的 gather 拷贝。

---

## 1. 背景

### 1.1 算子语义

`repeat_interleave(x, repeats, dim)` 将 `x` 在 `dim` 轴上按 `repeats` 逐元素重复：

- `repeats` 为标量 `r0`：输出 `dim` 轴长度为 `R = M * r0`，其中 `M = x.shape[dim]`；
- `repeats` 为长度 `M` 的 1D Tensor：输出 `dim` 轴长度为 `R = sum(repeats)`；
- `repeats` 为长度 1 的 1D Tensor：按标量语义处理（`R = M * repeats[0]`）。

输出 shape 与输入相同，仅 `dim` 轴替换为 `R`。无 dim 接口等价于先 flatten 成 1D、再令 `dim = 0`。

### 1.2 非连续输入的问题

`self` 可能是视图而非连续内存：

```text
viewShape   = (2, 3)
viewStrides = (1, 2)      // 列主序视图
viewOffset  = 0
storage     = 原 tensor 的存储
```

逻辑上相邻的元素在 GM 中并不相邻。旧的通用路径会先调用 `l0op::Contiguous` 把视图物化成连续 Tensor，再交给按连续布局实现的 kernel。对于 `repeat_interleave` 这种“按行重复”的场景，物化意味着一次额外的 GM 读写，而且对 BOOL 还要额外做 `BOOL → INT8 → BOOL` 的 cast。

### 1.3 新旧路径对比

| 环节 | 旧路径（非 NC） | 新路径（NC，本特性） |
|---|---|---|
| self 预处理 | `InitializeTensor`：`Contiguous`，0D 再 `BroadcastTo` 成 1D | `CreateView`：保留 viewShape / viewStrides / viewOffset |
| BOOL | cast 成 INT8，计算后 cast 回 BOOL | 按原始字节拷贝，不 cast |
| kernel 选择 | DAV_2201 优先 `RepeatInterleaveV2`，否则 `RepeatInterleave` | 统一 `RepeatInterleave`，由 tiling 选 SIMT 模板 |
| 输出 | `ViewCopy` 到 `out` | `ViewCopy` 到 `out` |
| 额外 GM 流量 | 视图物化一次 | 无物化 |

旧路径对任意 rank、任意 stride 都正确（代价是物化）；新路径只对 **RegBase（含 Ascend950/350、Ascend960 A6 等）、rank 1~4、非零 stride** 的视图启用，其余仍回退旧路径。

---

## 2. 全链路总览

```text
调用方
  │ aclnnRepeatInterleaveWithDim(self, repeats, dim, outputSize, out)
  ▼
[aclnn / op_api]
  CheckParamsDim
    ├─ NC 命中 → CreateView(self)：viewShape + viewStrides + viewOffset 直传
    └─ 否则   → InitializeTensor(self)：Contiguous →（0D）BroadcastTo → BOOL cast
  repeats → InitializeTensor(repeats)（始终 Contiguous）
  IntWithDim 额外：repeatsTensor 由 int64 窄化为 int32
  l0op::RepeatInterleave(x, repeats, axis, outputSize)
  ViewCopy(result → out)
  ▼
[tiling / op_host]
  TilingRegistry::DoTilingImpl
    priority 0：RepeatInterleaveTilingKernelSimt
                 IsCapable = isView_ && rank ∈ [1, 4]
    priority 1：Repeat（输出均匀切核）
    priority 2：Norm（兜底）
  Simt：宽度决策 + 前缀和路由 + 输出均匀切核 → key 301 / 302 / 303 / 304
  ▼
[kernel / op_kernel]
  repeat_interleave_apt.cpp：按 TILING_KEY 分派
    301 / 302（GM 档，tensor repeats）
      CumSumExclusive（多核分片前缀和） → SyncAll → SimtImpl<false>
    303 / 304（UB 档，小 repeats 或标量）
      SimtImpl<true>：本核 SIMD 扫描（tensor）或直接拷贝（scalar）
  SimtImpl::Process
    scalar：CopyScalar（源行 = 输出行 ÷ r0，无表、无同步）
    tensor：ExpandSrcRowTab + SyncAll → CopyTable（查表换源行）
```

### 2.1 五个 aclnn 接口与 NC 分支

| 接口 | repeats 形态 | 是否走 NC 视图直传 | 说明 |
|---|---|---|---|
| `aclnnRepeatInterleave` | Tensor | 否 | 无 dim，先 flatten，`InitializeTensor` 物化 |
| `aclnnRepeatInterleaveInt` | int64 标量 | 否 | 无 dim，先 flatten，`InitializeTensor` 物化 |
| `aclnnRepeatInterleaveWithDim` | Tensor | **是** | 有 dim，`self` 视图可直传 |
| `aclnnRepeatInterleaveIntWithDim` | int64 标量 | **是** | 有 dim，`self` 视图可直传 |
| `aclnnRepeatInterleaveTensor` | — | 否 | 由 `repeats` 生成 Arange 作为 self，无外部 self 视图 |

### 2.2 算子原型与 shape 推导

- 原型：`index/repeat_interleave/op_host/repeat_interleave_def.cpp`，`x`、`repeats` 必选，`axis` 可选，默认值 `1000`（内部表示“无 dim”）；`opFile.value = repeat_interleave_apt`。
- InferShape：`index/repeat_interleave/op_host/repeat_interleave_infershape.cpp:55`。`repeats` 为常量时按 `sum(repeats)` 或 `x[axis] * repeats[0]` 计算输出轴长度；否则输出 shape 置未知 rank。
- op_api 侧：`index/repeat_interleave/op_api/repeat_interleave.cpp:30` 的 `RepeatInterleaveInferShape` 用 `outputSize` 直接替换 `axis` 维，因此 aclnn 调用方必须传对 `outputSize`，最终由 `CheckRepeatresOutShape` 校验。

---

## 3. aclnn 层

### 3.1 非连续门控

`index/repeat_interleave/op_api/aclnn_repeat_interleave.cpp:314`：

```cpp
static bool isSupportNCNonContiguousPath(const aclTensor* self, int64_t axis, int64_t outputSize)
{
    if (!Ops::NN::AclnnUtil::IsRegbase()) {
        return false;
    }
    if (op::IsContiguous(self)) {
        return false;
    }
    int64_t dimNum = GetTensorDimNum(self);
    if (dimNum < 1 || dimNum > REPEAT_INTERLEAVE_SIMT_MAX_DIM) {
        return false;
    }
    auto viewStrides = self->GetViewStrides();
    for (int64_t i = 0; i < dimNum; i++) {
        if (viewStrides[i] == 0) {
            return false;
        }
    }
    return true;
}
```

| 条件 | 取值 | 目的 | 不满足时 |
|---|---|---|---|
| 架构 | `Ops::NN::AclnnUtil::IsRegbase()` | SIMT kernel/tiling 仅在 RegBase 架构提供 | 物化后走通用路径 |
| 连续性 | `!op::IsContiguous(self)` | 只加速真正非连续的视图 | 连续输入直接走通用路径 |
| rank | `1 ≤ rank ≤ 4` | 与 tiling/kernel 的 stride 数组容量一致 | 物化 |
| stride | 所有维 `stride != 0` | 排除 broadcast/expand 视图（零 stride） | 物化 |

> 注意：`axis`、`outputSize` 两个入参在当前实现中未使用，属于预留参数；`REPEAT_INTERLEAVE_SIMT_MAX_DIM = 4` 与 tiling 侧 `REPEAT_INTERLEAVE_SIMT_MAX_DIM_NUM`、kernel 侧 `SIMT_MAX_DIM_NUM` 保持一致。

### 3.2 视图直传：CreateView

`index/repeat_interleave/op_api/aclnn_repeat_interleave.cpp:576`（WithDim）与 `:717`（IntWithDim）：

```cpp
selfInput = uniqueExecutor->CreateView(self, self->GetViewShape(), self->GetStorageShape(),
                                       self->GetViewStrides(), self->GetViewOffset());
```

`CreateView` 不产生额外的数据搬运 kernel，只是把“视图描述”登记到 executor：

- `viewShape`：逻辑形状，tiling 用它算 `M`、`R`、`totalOutSize`；
- `storageShape`：底层存储形状，供框架做地址/边界描述；
- `viewStrides`：每维步长，tiling 采集为 `xStrides_`，最终进入 tiling data；
- `viewOffset`：视图起始偏移，由框架落实到 GM 基址。

对比旧路径 `InitializeTensor`（`aclnn_repeat_interleave.cpp:283`）：它先 `l0op::Contiguous`，再对 0D 做 `BroadcastTo` 成 1D；NC 路径完全跳过这两步（NC 门控已保证 rank ≥ 1）。

### 3.3 WithDim 与 IntWithDim 的差异

| 项 | `aclnnRepeatInterleaveWithDim` | `aclnnRepeatInterleaveIntWithDim` |
|---|---|---|
| repeats 入口 | `const aclTensor*` | `int64_t` 标量 |
| repeats 转 Tensor | `InitializeTensor(repeats)` | `IntToTensor(repeats)`，得到 DT_INT64 的 `[1]` |
| NC 下的 repeats | 保持 int32/int64 | 若为 int64，cast 成 int32（`:730`） |
| 视图直传 | `CreateView` | `CreateView` |
| V2 选择 | `!isSupportNC && IsRepeatInterleaveV2Support(...)` | 同左 |

`IntToTensor` 在 regbase（950/A6 等）上走 `FVector<int64_t>` + `ConvertToTensor`，在非 regbase 上走 `AllocScalar` + `BroadcastTo`；NC 路径只会在 regbase 出现。

### 3.4 repeats 的处理

- `WithDim` 的 `repeats` 无论是否 NC 都走 `InitializeTensor`：先 `Contiguous`，0D 再 `BroadcastTo` 成 `[1]`；`IntWithDim` 走 `IntToTensor`（得到 `[1]` 的 int64 Tensor）。两条路径产生的 repeats 都是连续的。
- `IntWithDim` 在 NC 下把 int64 repeats 窄化成 int32（`:730`），注释给出的依据是“前缀和为 int32 扫描，值 ≤ R ≤ INT32_MAX”。实际上 scalar 路径的数值由 kernel `Init` 以 `r0 = R / M` 推得（见 4.4、5.8），kernel 不读取 repeats[0]；因此该 cast 对 scalar 路径不会造成数值截断，可视为冗余但无害。若后续让 scalar 路径重新读取 repeats，需要重新评估 int64 上限。

### 3.5 输出处理

`l0op::RepeatInterleave` 按 `x->GetViewShape()` 分配一个 **连续** 的输出 Tensor（`outShape` 只替换 `axis` 维为 `outputSize`）。计算完成后统一 `l0op::ViewCopy(repeatInterleaveOut, out)`，由 ViewCopy 处理 `out` 自身的非连续 strides。也就是说：**非连续支持只针对 self 输入；out 的非连续由 ViewCopy 兜底。**

### 3.6 非 NC 回退路径

`isSupportNC == false` 时：

1. `InitializeTensor(self)` → `Contiguous`；
2. `needCast = (dtype == BOOL)`，BOOL 转 INT8；
3. 按平台选择 `RepeatInterleaveV2`（DAV_2201）或 `RepeatInterleave`；
4. 计算后 BOOL cast 回来；
5. `ViewCopy` 到 `out`。

这条路径覆盖：非 RegBase、连续输入、rank > 4、含零 stride 的视图、以及所有无 dim 接口。

### 3.7 aclnn 层源码索引

| 功能 | 位置 |
|---|---|
| NC 门控 | `op_api/aclnn_repeat_interleave.cpp:314` |
| WithDim 入口 | `op_api/aclnn_repeat_interleave.cpp:541` |
| WithDim 视图直传 | `op_api/aclnn_repeat_interleave.cpp:576` |
| IntWithDim 入口 | `op_api/aclnn_repeat_interleave.cpp:678` |
| IntWithDim 视图直传 | `op_api/aclnn_repeat_interleave.cpp:717` |
| int64 → int32 | `op_api/aclnn_repeat_interleave.cpp:730` |
| l0op 封装 | `op_api/repeat_interleave.cpp:39` |
| 输出 shape 推导 | `op_api/repeat_interleave.cpp:30` |

---

## 4. tiling 层

### 4.1 入口与模板优先级

`index/repeat_interleave/op_host/arch35/repeat_interleave_tiling_arch35.cpp:36`：

```cpp
ge::graphStatus RepeatInterleaveTilingForAscendC(gert::TilingContext* context)
{
    ...
    return TilingRegistry::GetInstance().DoTilingImpl(context);
}
```

`DoTilingImpl` 按 priority 从小到大遍历注册表（`common/inc/op_host/tiling_templates_registry.h`）：

| priority | 模板 | 注册位置 | 命中条件 |
|---|---|---|---|
| 0 | `RepeatInterleaveTilingKernelSimt` | `repeat_interleave_tiling_simt.cpp:376` | `isView_ && rank ∈ [1, 4]` |
| 1 | `RepeatInterleaveTilingKernelRepeatTiling` | `repeat_interleave_tiling_repeat.cpp:214` | 输出均匀切核更优的场景 |
| 2 | `RepeatInterleaveTilingKernelNorm` | `repeat_interleave_tiling_normal.cpp:437` | 兜底 |

`TilingBaseClass::DoTiling()` 的执行顺序是 `GetShapeAttrsInfo → GetPlatformInfo → IsCapable → DoOpTiling → ...`，所以即使最终不是 Simt 模板，视图信息也会先在 Base 中采集；`IsCapable()` 返回 false 时返回 `GRAPH_PARAM_INVALID`，注册表继续尝试下一个 priority。

### 4.2 视图感知的 GetShapeAttrsInfo

`index/repeat_interleave/op_host/arch35/repeat_interleave_tiling_base.cpp:131`：

```cpp
isView_ = context_->InputIsView(INDEX_X_INPUT);
auto xStridePtr = context_->GetInputStride(INDEX_X_INPUT);
if (isView_ && xStridePtr != nullptr && xStridePtr->GetDimNum() != 0) {
    inputShape_ = xShapePtr->GetShape();          // 视图形状
    rank_ = static_cast<int64_t>(inputShape_.GetDimNum());
    for (int64_t i = 0; i < rank_ && i < REPEAT_INTERLEAVE_SIMT_MAX_DIM_NUM; i++) {
        xStrides_[i] = xStridePtr->GetStride(static_cast<size_t>(i));
    }
} else {
    isView_ = false;
    inputShape_ = xShapePtr->GetStorageShape();   // 连续输入用 storage shape
    rank_ = static_cast<int64_t>(inputShape_.GetDimNum());
}
```

| 输入形态 | `isView_` | `inputShape_` | `xStrides_` |
|---|---|---|---|
| 连续 Tensor | false | `GetStorageShape()` | 不参与 |
| 视图（stride 指针有效） | true | `GetShape()`（逻辑视图） | 按维采集 |
| 视图但 stride 指针为空 | false | `GetStorageShape()` | 不参与（按连续处理） |

`repeats`、`y` 仍取 `GetStorageShape()`：aclnn 路径下 `repeats` 已被物化成连续，`y` 是算子内部连续输出。`rank_` 与 `xStrides_` 放入 Base 的受保护成员（`repeat_interleave_tiling_base.h:74-77`），供 Simt 子类使用。

### 4.3 IsCapable：视图接管，不判 stride 连续性

`index/repeat_interleave/op_host/arch35/repeat_interleave_tiling_simt.cpp:35`：

```cpp
bool RepeatInterleaveTilingKernelSimt::IsCapable()
{
    return isView_ && rank_ >= 1 && rank_ <= REPEAT_INTERLEAVE_SIMT_MAX_DIM_NUM;
}
```

这里有意 **不** 判断 `stride` 是否连续：

- aclnn 侧用 `op::IsContiguous` 做门控，tiling 侧若再用一套“本地连续性”判断，可能与 aclnn 语义错位；
- 视图一旦直传，BOOL 不再 cast，如果 tiling 把“事实连续”的视图弹回 Repeat/Norm，就会绕过 aclnn 的 BOOL cast，产生 dtype 窟窿；
- 因此视图输入一律由 Simt 接管；如果 stride 恰好是行主序，kernel 的 stride 点积自然退化为稠密访问，正确性和性能都不受影响。

### 4.4 DoOpTiling 全流程

`index/repeat_interleave/op_host/arch35/repeat_interleave_tiling_simt.cpp:230`：

1. **rank 防御**：`rank_ ∈ [1, 4]`，否则 `GRAPH_FAILED`（aclnn 已过滤，这里是兜底）。
2. **UB 预留**：`ubSize_ -= SIMT_DCACHE_SIZE`，`SIMT_DCACHE_SIZE = 128 * 1024`，SIMT 把 128KB UB 当 DCache 使用。
3. **标量判定**：
   ```cpp
   isRepeatScalar_ = (repeatShape_.GetDimNum() == 0 || repeatShape_.GetShapeSize() <= 1) ? 1 : 0;
   ```
4. **标量重复数**：tiling 侧仅计算 `repeatsCount_ = yShape_[axis] / M` 用于 dump；kernel 不再消费该字段，改由 `Init` 用 `totalRepeatSum / repeatAxisSize` 推导。
5. **输出 strides**：`CalcOutStrides()`，输出 shape 为输入 shape 将 `axis` 维替换为 `R = yShape_[axis]`，按行主序计算：
   ```text
   outDims[k] = (k == axis) ? R : inputShape[k]
   outStrides[rank-1] = 1
   outStrides[k] = outStrides[k+1] * outDims[k+1]     (k = rank-2 ... 0)
   ```
6. **输出元素总数**：`totalOutSize_ = Π yShape[k]`。
7. **输出均匀切核**：
   ```text
   formerCoreOutNum = ceil(totalOutSize / totalCoreNum)
   usedCoreNum      = ceil(totalOutSize / formerCoreOutNum)
   tailCoreOutNum   = totalOutSize - formerCoreOutNum * (usedCoreNum - 1)
   ```
   空输出（`totalOutSize <= 0`）时 `usedCoreNum = 1`、前核/尾核输出量均为 0，kernel 整核空跑。
   `formerCoreOutNum/tailCoreOutNum` 不再下发，kernel `Init` 由 `totalOutSize/usedCoreNum` 推导（见 5.4）。
8. **宽度决策**：`CalcUseInt64()`，见 4.5。
9. **前缀和 tiling**（tensor repeats）：`isCumSumCast_ = (repeatDtype == INT32 && useInt64_)`，再调用 Base 的 `CumSumTiling()` 计算 `cumSumCoreNum`、每个核的 repeats 数、循环次数、UB factor 等。
10. **前缀和 GM/UB 路由**：见 4.6，得到 `prefixInUb_`。
11. **字段复用**：`mergedDim_[1] = M`，这是 `CumSumExclusive` 约定 `coreSum` 在 workspace 中的元素偏移（紧跟在长度为 M 的 prefix 之后）。
12. **连续轴合并（已实现）**：`BuildMergedView()`（`repeat_interleave_tiling_simt.cpp:129`）把相邻连续的非 axis 维折叠；`PostTiling` 下发合并后的 `rank/axis/outStrides/xStrides`，`M/R`/输出 shape 不变，kernel 无改动。实现细节见 `repeat_interleave_simt_perf_optimization_design.md`。

### 4.5 宽度单点决策

`index/repeat_interleave/op_host/arch35/repeat_interleave_tiling_simt.cpp:104`：

```cpp
int64_t xSpan = 1;
for (int64_t k = 0; k < rank_; k++) {
    xSpan += (inputShape_.GetDim(k) - 1) * xStrides_[k];
}
useInt64_ = (totalOutSize_ > INT32_MAX_BOUND) || (xSpan > INT32_MAX_BOUND) ||
            (inputShape_.GetDim(axis_) > INT32_MAX_BOUND) ||
            (isRepeatScalar_ == 0 && repeatDtype_ == ge::DT_INT64);
```

| 判据 | 覆盖的超 int32 量 | 说明 |
|---|---|---|
| `totalOutSize > INT32_MAX` | 输出下标 | 非空输出时蕴含 `R ≤ totalOutSize`；空输出由 kernel 整核空跑兜底 |
| `xSpan > INT32_MAX` | 源视图在 storage 中的地址跨度 | `xSpan = 1 + Σ (dim_k - 1) * stride_k`，是主拷贝偏移点积的上界；相对 view 起点，不含 `viewOffset`，也不是 storage 总大小 |
| `M > INT32_MAX` | 行表行号 | `srcRowTab` 的值域以及 `M` 相关乘积 |
| tensor repeats dtype = int64 | repeats 本身 | 避免 `U=int64` 被反向窄化成 `V=int32` |

一旦命中，整条路径统一升到 int64：`IdxT`（输出下标 / 坐标 / 偏移）与 `V`（前缀和 / 行表值）统一为 8 字节；没有“前缀 int64、行表 int32”之类的混合宽度。int32 repeats + int64 宽度的组合由 `isCumSumCast_` 强制走 `U=int32 → V=int64` 的扩宽前缀和。

> **关于 `M` 判据的冗余性**：在 aclnn 门控路径中，stride 已被要求非零（实际视图通常为非负），因此
> `(M - 1) * xStride_axis >= M - 1`，`xSpan > INT32_MAX` 必然蕴含 `M > INT32_MAX`，此时 `M` 判据是冗余的。
> `totalOutSize` 则不能蕴含 `M`：tensor repeats 可以大量为 0，使 `R = sum(repeats)` 远小于 `M`。
> 例如 `M = 2^31`、`repeats = [0, ..., 0, 1]` 时 `R = 1`、`totalOutSize = 1`（其他维为 1），
> 但 `srcRowTab[0] = M - 1`，int32 无法表示；若此时 `xStride_axis == 0`（broadcast 视图），
> `xSpan` 也不随 `M` 增长。保留 `M` 判据是为了覆盖 tiling 模板在 aclnn 之外被调用的情况
> （GE 图模式直接传入视图）：零 stride 时 `xSpan` 不增长，负 stride 时 `xSpan` 甚至可能变小，
> 只有 `M` 判据能保证行表值宽度。因此该判据是对输入域的安全兜底；若确认 tiling 只接受
> aclnn 门控后的视图，可以删除 `M` 判据。

> 非空输出时 `totalOutSize` 蕴含 `R`，所以宽度判断里不再单独列 `R`；其他维为 0 的空输出 `totalOutSize == 0`，由 kernel 整核空跑兜底。

### 4.6 前缀和 GM / UB 路由

tensor repeats 需要先得到前缀和；标量 repeats 不需要（源行可直接用 `q / r0` 计算）。

| 路由 | 条件 | 前缀和来源 | 跨核依赖 |
|---|---|---|---|
| GM | `M > maxPrefixInUb`（容量或 8K 性能上限不足） | apt 侧 `CumSumExclusive` 多核分片 | `SyncAll` |
| UB | `M <= maxPrefixInUb` | 本核 `ScanPrefixUb` 冗余扫描 | 无 |
| 标量 | `isRepeatScalar_ == 1` | 不需要 | 无 |

路由判定（`repeat_interleave_tiling_simt.cpp:254-278`）：

```text
uBytes = sizeof(repeatDtype)
vBytes = sizeof(V)                       // 4 或 8
isCast = (repeatDtype == INT32 && useInt64_)
perElem = uBytes + vBytes + (isCast ? vBytes : 0)
dataBufCnt = isCast ? 3 : 2
fixedUb = dataBufCnt * (32 + 31) + 4 * 32   // 每个数据 buffer +32 padding、≤31 对齐余量；4 个参数 buffer
availUb = ubSize_ - fixedUb - 512

maxPrefixByUb = availUb > 0 ? availUb / perElem : 0   // 按剩余 UB 反推单核前缀容量
maxPrefixByPerf = (8192 - 1) / uBytes                 // 8K 性能经验上限(保持原 < 边界)
maxPrefixInUb = min(maxPrefixByUb, maxPrefixByPerf)   // 最小值保护
prefixInUb = (M <= maxPrefixInUb)
```

`ubSize_` 是扣除 128KB DCache 后的可用 UB；容量项保证换到 UB 更小的芯片时不会越界，`8K` 项保证 UB 路线的冗余扫描仍然划算。`CumSumTiling()` 还有一个 16KB 阈值：`M * sizeof(repeatDtype) < 16384` 时只开 1 个核做前缀和，否则按 `totalCoreNum` 分片；这组 `cumSum*` 字段只被 GM 档消费，UB 档仍会计算但不会使用。

### 4.7 workspace 布局

`GetWorkspaceSize()`（`repeat_interleave_tiling_simt.cpp:52`）按路由裸拼用户区，元素宽度 `W = sizeof(V)`（4 或 8 字节）：

```text
GM 档（301/302，tensor repeats）：
userWs
  ├─ prefix      : M * W                       （与 CumSumExclusive 约定：偏移 0）
  ├─ coreSum     : cumSumCoreNum * W           （元素偏移 = mergedDims[1] = M）
  └─ srcRowTab   : R * W                       （偏移 = srcRowTabOffset）

UB 档（303/304，tensor repeats）：
userWs
  └─ srcRowTab   : R * W                       （srcRowTabOffset = 0）

标量 repeats（归入 UB key）：
  └─ 无用户区（srcRowTab / prefix / coreSum 均不需要）

总 workspace = GetLibApiWorkSpaceSize() + userSize
```

GM 档的三段没有做 32B 对齐：prefix/coreSum 由 `DataCopyPad` 写入，srcRowTab 由 SIMT 标量逐元素读写，都不要求 32B 对齐；这与 Norm/Repeat 老路径的裸拼口径一致。UB 档的 `ScanPrefixUb` 里的 UB buffer 仍然按 32B 对齐分配。

`srcRowTab` 与 GPU 参考实现对齐：PyTorch CUDA `repeat_interleave` 同样在 GM 物化“每个输出行的源行 id”表（`aten/src/ATen/native/Repeat.h` 先算 cumsum，`aten/src/ATen/native/cuda/Repeat.cu::compute_cuda_kernel` 写 `result_ptr[j] = i`），再用该表做 `index_select`。


### 4.8 tiling key

| key | 宽度 `IdxT` | 前缀和路由 | 典型 repeats | apt 行为 |
|---|---|---|---|---|
| 301 | int32 | GM | tensor（int32 dtype；int64 dtype 必定升到 302/304） | `CumSumExclusive<...,int32_t>` → `SyncAll` → `SimtImpl<...,int32_t,false>` |
| 302 | int64 | GM | tensor（int64 dtype，或 int32 dtype 但大 shape 触发 int64 宽度） | `CumSumExclusive<...,int64_t>` → `SyncAll` → `SimtImpl<...,int64_t,false>` |
| 303 | int32 | UB | 小 tensor repeats（int32）或 scalar（int32 宽度；WithDim 的 `[1]` int64 repeats 也归此档，scalar 不读 repeats 数值） | `SimtImpl<...,int32_t,true>` |
| 304 | int64 | UB | 小 tensor repeats（int64 / 大 shape）或 scalar（大 shape 触发 int64 宽度） | `SimtImpl<...,int64_t,true>` |

`GetTilingKey()` 的选择逻辑（`repeat_interleave_tiling_simt.cpp:40`）：

```cpp
if (isRepeatScalar_ != 0 || prefixInUb_ != 0) {
    return useInt64_ ? 304 : 303;
}
return useInt64_ ? 302 : 301;
```

标量 repeats 归入 UB 档的原因是它完全不需要前缀和，apt 侧不需要前置 `CumSumExclusive` 相位；tiling key 只表达“宽度 + 路由”，scalar 与 tensor-UB 的区分留给 kernel 的运行时字段 `isRepeatScalar`。

### 4.9 PostTiling

`repeat_interleave_tiling_simt.cpp:301`：

- `blockDim = usedCoreNum`；
- GM 档（tensor repeats 且 `prefixInUb == 0`）若 `cumSumCoreNum > usedCoreNum`，`blockDim = cumSumCoreNum`：多出来的扫描核只参与前缀和相位，主拷贝相位空转；
- `SetLocalMemorySize(ubSize_)`（已扣 128KB DCache）；
- 写入 tiling data：`cumSum*`、`mergedDims`、`usedCoreNum`、`rank`、`axis`、`repeatAxisSize`、`totalRepeatSum`、`totalOutSize`、`isRepeatScalar`、`srcRowTabOffset`、`outStrides`、`xStrides`；`formerCoreOutNum/tailCoreOutNum/repeatsCount` 由 kernel `Init` 推导，不下发。

### 4.10 tiling 层源码索引

| 功能 | 位置 |
|---|---|
| tiling 入口 | `op_host/arch35/repeat_interleave_tiling_arch35.cpp:36` |
| 视图感知 GetShapeAttrsInfo | `op_host/arch35/repeat_interleave_tiling_base.cpp:131` |
| CumSumTiling | `op_host/arch35/repeat_interleave_tiling_base.cpp:246` |
| Simt IsCapable | `op_host/arch35/repeat_interleave_tiling_simt.cpp:35` |
| key 选择 | `op_host/arch35/repeat_interleave_tiling_simt.cpp:40` |
| workspace | `op_host/arch35/repeat_interleave_tiling_simt.cpp:52` |
| 输出 strides | `op_host/arch35/repeat_interleave_tiling_simt.cpp:91` |
| 宽度决策 | `op_host/arch35/repeat_interleave_tiling_simt.cpp:104` |
| 连续轴合并 | `op_host/arch35/repeat_interleave_tiling_simt.cpp:129` |
| DoOpTiling | `op_host/arch35/repeat_interleave_tiling_simt.cpp:230` |
| PostTiling | `op_host/arch35/repeat_interleave_tiling_simt.cpp:301` |
| 模板注册（priority 0） | `op_host/arch35/repeat_interleave_tiling_simt.cpp:376` |

---

## 5. kernel 层

### 5.1 apt 分派

`index/repeat_interleave/op_kernel/repeat_interleave_apt.cpp:222-266`：

| key | 分支 | 执行的类模板 |
|---|---|---|
| 301 | `BATCH_TILING_SIMT_NON_CONTIGUOUS_INT32` | `CumSumExclusive<T, U, int32_t, SimtTiling>` → `SyncAll` → `SimtImpl<T, U, int32_t, false>` |
| 302 | `BATCH_TILING_SIMT_NON_CONTIGUOUS_INT64` | `CumSumExclusive<T, U, int64_t, SimtTiling>` → `SyncAll` → `SimtImpl<T, U, int64_t, false>` |
| 303 | `BATCH_TILING_SIMT_NON_CONTIGUOUS_UB_INT32` | `SimtImpl<T, U, int32_t, true>` |
| 304 | `BATCH_TILING_SIMT_NON_CONTIGUOUS_UB_INT64` | `SimtImpl<T, U, int64_t, true>` |

四个分支都先 `KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY)`（SIMT 参考实现统一使用 AIV_ONLY）；`T` 是 `DTYPE_X`（按字节拷贝，BOOL 也走这里），`U` 是 `DTYPE_REPEATS`（int32/int64），`IdxT` 由 key 决定。

### 5.2 GM 档（301/302）：多核前缀和

```text
apt
 ├─ CumSumExclusive<T, U, V, SimtTiling>::Process()
 │    ├─ 每个核处理 repeats 的一段：
 │    │    DataCopyPad 进 UB → 本段前缀和 → 写回 GM（排他前缀，整体右移一位）
 │    │    在最后一个 chunk 把本段 total 写入 coreSum[blockIdx]
 │    ├─ cumSumCoreNum > 1 时：SyncAll
 │    │    核 k>0 读取 coreSum[0..k-1] 求和，给本段前缀整体加上前置和
 │    └─ 结果：prefix[i] = Σ_{j<i} repeats[j]，prefix[0] = 0，长度 M
 ├─ SyncAll()
 ├─ pipe.Reset()
 └─ SimtImpl<T, U, V, false>::Process()
      ├─ ExpandSrcRowTab：直接用 GM 中的 prefix 展开 srcRowTab（本核不再扫描）
      ├─ SyncAll()
      └─ CopyTable：查 srcRowTab 主拷贝
```

`CumSumExclusive` 的 `Init`（`cum_sum_exclusive.h:96`）把 `prefixSumGm_` 定位到 `workspace + blockIdx * cumSumNormalCoreRepeatsCount`，把 `coreSumGm_` 定位到 `workspace + mergedDims[1]`（即 `M` 个元素之后）；`prefixSumGmTmp_ = prefixSumGm_[1]` 是“右移一位”写排他前缀的实现技巧。多核时 `ComputePreCoreMaskSum`（`:411`）负责把前置核的 coreSum 累加进来。

### 5.3 UB 档（303/304）：本核冗余扫描

UB 档没有 apt 侧前置相位，直接进入 `SimtImpl<..., true>::Process`。tensor repeats 时：

```text
每个核：
  DataCopyPad 把整个 repeats（M 个元素）搬进 UB
  ComputeSingleLoopPrefixSumVf<U, V> 做一次矩阵双扫描（列扫 + 行扫）
  → 得到本核的包容式前缀 incl[i] = Σ_{j≤i} repeats[j]
  → 用 incl 展开 srcRowTab 的分配行
SyncAll
每个核 CopyTable
```

`ComputeSingleLoopPrefixSumVf`（`cum_sum_exclusive.h:258`）把 M 个元素排成 `rows × cols` 矩阵（`rows = vfLen`，`cols = ceil(M / vfLen)`），先做列前缀和、再做行前缀和，单次完成整段扫描。`U != V`（int32 repeats 命中 int64 宽度）时先 `CopyRepeatsToPrefixSumVf` 扩宽到独立前缀缓冲，再扫描。

每个核都完整算一遍前缀，核间零依赖，代价是重复计算；换来的是不需要 `CumSumExclusive` 的多核分片和同步。`prefixInUb` 的门槛（repeats 小于 8KB 且 UB 预算足够）保证这个冗余计算是划算的。

### 5.4 SimtImpl::Init

`repeat_interleave_simt.h:176`：

- 设置 `xGm_`、`repeatsGm_`、`yGm_` 的 GlobalTensor；
- `outBase_ = coreIdx * formerCoreOutNum_`：`formerCoreOutNum_` 由 `totalOutSize/usedCoreNum` 在 `Init` 推导；主拷贝的核偏移直接烘焙进 VF 的循环起点，`y` 基址不做核偏移；
- `prefixAddr_ = userWs`（GM 档，`CumSumExclusive` 约定偏移 0）；`srcRowTabAddr_ = userWs + srcRowTabOffset`；
- 把 `outStrides`、`outMagic`、`outShift`、`xStrides` 分别装进 4 个 UB buffer（各 `SIMT_MAX_DIM_NUM` 个元素）；
- 对 `k + 1 < rank` 的每一维，用 `GetUintDivMagicAndShift` 预计算 `outStrides[k]` 的魔数除参数（magic/shift），存入 UB；
- `kPrefixInUb == true` 且 `isRepeatScalar == 0` 时，按 `M × sizeof(U)`、`M × sizeof(V)` 分配 `repeatsUbBuf_`、`scanTmpUbBuf_`；`U != V` 时再分配 `prefixUbBuf_`。标量 repeats 不分配扫描 buffer。

### 5.5 Process 三相位

`repeat_interleave_simt.h:367`：

```text
Process()
 ├─ if (totalOutSize == 0) return;                 // 空输出，整核空跑
 ├─ if (isRepeatScalar != 0) { CopyScalar(); return; }
 ├─ ExpandSrcRowTab(coreIdx, coreNum);             // 前缀和 + srcRowTab 展开 + SyncAll
 ├─ if (coreIdx >= usedCoreNum) return;            // GM 档多出的扫描核在此退出
 └─ CopyTable(coreIdx, coreNum);                   // 查表主拷贝
```

运行时分支只剩 `totalOutSize == 0`、`isRepeatScalar`、`coreIdx < coreNum`、`coreOutNum <= 0`；宽度（`IdxT`）和路由（`kPrefixInUb`）都在编译期由 key 定死。

### 5.6 主拷贝的寻址公式

`repeat_interleave_simt.h:97` 的 `RepeatInterleaveSimtCopy<T, IdxT, kScalarRepeat, kRank>`：

```cpp
for (UDivT out = coreOffset + threadIdx.x; out < outEnd; out += blockDim.x) {
    UDivT rem = out;
    UDivT srcOffset = 0;
    for (uint32_t k = 0; k + 1 < rank; k++) {
        UDivT dimIdx = Simt::UintDiv(rem, outMagic[k], outShift[k]);  // 坐标 = rem / outStrides[k]
        rem -= dimIdx * outStrides[k];
        if (k == axis) {
            if constexpr (kScalarRepeat) {
                srcOffset += Simt::UintDiv(dimIdx, r0Magic, r0Shift) * xStrides[k];
            } else {
                srcOffset += static_cast<UDivT>(srcRowTab[dimIdx]) * xStrides[k];
            }
        } else {
            srcOffset += dimIdx * xStrides[k];
        }
    }
    if (rank - 1 == axis) {
        if constexpr (kScalarRepeat) {
            srcOffset += Simt::UintDiv(rem, r0Magic, r0Shift) * xStrides[rank - 1];
        } else {
            srcOffset += static_cast<UDivT>(srcRowTab[rem]) * xStrides[rank - 1];
        }
    } else {
        srcOffset += rem * xStrides[rank - 1];
    }
    yGm[out] = xGm[srcOffset];
}
```

对应公式：

```text
输出线性下标 out ∈ [0, totalOutSize)
  → 行主序坐标 (c0, c1, ..., c_{r-1})：
      c_k = rem / outStrides[k],  rem ← rem - c_k * outStrides[k]   (k < r-1)
      c_{r-1} = rem
  → 源偏移：
      srcOffset = Σ_k srcCoord_k * xStrides[k]
      其中 srcCoord_k = c_k（k != axis）
           srcCoord_axis = c_axis / r0            （标量 repeats）
           srcCoord_axis = srcRowTab[c_axis]      （tensor repeats）
  → y[out] = x[srcOffset]
```

关键点：

- **坐标分解用魔数除法**：`Simt::UintDiv(rem, magic, shift)` 把整数除法换成乘加+移位；被除数、坐标、偏移都恒非负，所以统一用 `make_unsigned<IdxT>` 的无符号域。
- **末维不做除法**：`outStrides[rank-1] = 1`，最后一维坐标就是 `rem`，省一次除法。
- **重复轴换源行**：标量 `q / r0`；tensor `srcRowTab[q]`。`q` 是输出在 `axis` 维上的坐标，范围 `[0, R)`。
- **其余轴坐标直用**：非 repeat 轴的坐标就是视图坐标，直接乘 `xStrides[k]`。
- `M == 1` 广播：标量路径 `r0 = R / 1 = R`，`q / R` 恒为 0，不需要额外特判；tensor 路径不可能出现 `M == 1`（见 5.9）。

> **rank 实例化**：`rank` 已提升为 VF 的编译期模板参数 `kRank`，`k+1<kRank` 的循环边界和末维判断均为编译期常量；`axis` 仍是运行时参数。`CopyScalar` / `CopyTable` 通过 `DispatchCopy` 按运行时 `rank_` 选择 rank 1~4 的实例（`repeat_interleave_simt.h:341`）。

### 5.7 srcRowTab 展开

tensor repeats 需要把“输出行 → 源行”的映射物化成 `srcRowTab`，两种前缀写法对应两个 VF：

| 路由 | 前缀形态 | 区间公式 | 函数 |
|---|---|---|---|
| GM | 排他前缀 `prefix[i] = Σ_{j<i} repeats[j]` | 行 i：`[prefix[i], prefix[i+1])`；末行右端取 `totalRepeatSum` | `RepeatInterleaveExpandSrcRowTabGm`（`:50`） |
| UB | 包容前缀 `incl[i] = Σ_{j≤i} repeats[j]` | 行 0：`[0, incl[0])`；行 i：`[incl[i-1], incl[i])` | `RepeatInterleaveExpandSrcRowTabUb`（`:72`） |

排他前缀只存 `[0, M-1]`，所以最后一个区间的右端要用 `totalRepeatSum` 收尾，不依赖 `prefix[M]`。`repeats[i] == 0` 时区间为空，循环自然跳过。

展开的工作分配是“发牌式”的：

```text
gid    = threadIdx.x * coreNum + coreIdx
stride = coreNum * threadNum
for (i = gid; i < M; i += stride) { ... }
```

每个核的同一线程号负责不同的行，所有参与展开的 `(coreIdx, threadIdx)` 组合恰好覆盖 `[0, M)` 一次，避免某个核/线程承担全部展开负载。展开完成后 `SyncAll`，保证所有核都能读到完整的 `srcRowTab`。

### 5.8 标量路径

`repeat_interleave_simt.h:362` 的 `CopyScalar`：

- `r0_ = tilingData_.totalRepeatSum / tilingData_.repeatAxisSize`（`Init` 推导，不需要每核 `DataCopyPad` 搬 `repeats[0]`）；
- 用 `GetUintDivMagicAndShift` 对 `r0` 预计算魔数；
- 本核输出范围 `[outBase_, outBase_ + coreOutNum)`，尾核用 `tailCoreOutNum_`（`Init` 推导）；
- 通过 `DispatchCopy<true>` 按 rank 选择 `RepeatInterleaveSimtCopy<T, IdxT, true, kRank>`，源行 `q / r0` 现算；
- 不做前缀和、不建表、不调用 `SyncAll`，核间零依赖；`M == 1` 时商恒 0，也不需要特判。

`r0 == 0`（空输出）时 `coreOutNum == 0`，不会进入 VF；魔数占位 0 不会被使用。

### 5.9 关键不变量

1. `totalOutSize == 0` 时所有核在 `Process` 开头直接返回，不参与任何 `SyncAll`；tiling 给所有核一致的 `totalOutSize`，因此不会出现部分核等待的死锁。
2. tensor repeats 路径必然 `M > 1`：`CheckShape` 只允许 repeats 形状为 0D、`[1]` 或 `[M]`；`isRepeatScalar_` 把 0D 和 `GetShapeSize() <= 1`（即 `[1]`、`M == 1`；空 repeats 的边界由空输出提前返回）都归为标量。因此查表路径不需要处理 `M == 1`。
3. `R = yShape[axis]`；标量路径 `R = M * r0`，`r0 = R / M` 整除。
4. `srcRowTab` 长度 `R`，值域 `[0, M)`；展开区间互不重叠且并集为 `[0, R)`。
5. `outStrides[rank-1] = 1`；`outStrides` 与输出行主序严格一致。
6. `xSpan = 1 + Σ (dim_k - 1) * xStride_k` 是视图在底层 storage 中覆盖范围的上界（元素数，相对 view 起点，不含 `viewOffset`）：非负 stride 时等于“最大源偏移 + 1”，不是 storage 的总大小；负 stride 时该公式不再保证是真实跨度。它用于宽度决策。
7. GM 档 `blockDim` 可能大于 `usedCoreNum`（当 `cumSumCoreNum` 更大）；多出的核只参加前缀和相位的 `SyncAll`，主拷贝相位不执行。
8. `prefix`、`coreSum`、`srcRowTab` 的偏移在 tiling 和 kernel 两侧使用同一约定（元素偏移）：GM 档 `prefix @ 0`、`coreSum @ M`、`srcRowTab @ M + cumSumCoreNum`；UB 档 `srcRowTab @ 0`。对应字节偏移由 tiling 的 `srcRowTabOffset` 下发。
9. 主拷贝的 `y` 基址不做核偏移，核偏移通过 `coreOffset` 参数传入 VF，避免每核额外算地址。

### 5.10 kernel 层源码索引

| 功能 | 位置 |
|---|---|
| apt 分派 | `op_kernel/repeat_interleave_apt.cpp:222-266` |
| key 宏定义 | `op_kernel/repeat_interleave_apt.cpp:44-47` |
| GM 前缀和 | `op_kernel/arch35/cum_sum_exclusive.h:437` |
| 前缀和 Init | `op_kernel/arch35/cum_sum_exclusive.h:96` |
| 单循环前缀和 VF | `op_kernel/arch35/cum_sum_exclusive.h:258` |
| coreSum 前置和 | `op_kernel/arch35/cum_sum_exclusive.h:411` |
| 排他前缀写回 | `op_kernel/arch35/cum_sum_exclusive.h:328` |
| GM 表展开 | `op_kernel/arch35/repeat_interleave_simt.h:50` |
| UB 表展开 | `op_kernel/arch35/repeat_interleave_simt.h:72` |
| 主拷贝 VF | `op_kernel/arch35/repeat_interleave_simt.h:97` |
| LaunchCopy | `op_kernel/arch35/repeat_interleave_simt.h:330` |
| DispatchCopy | `op_kernel/arch35/repeat_interleave_simt.h:341` |
| SimtImpl 类 | `op_kernel/arch35/repeat_interleave_simt.h:137` |
| SimtImpl Init | `op_kernel/arch35/repeat_interleave_simt.h:183` |
| UB 前缀扫描 | `op_kernel/arch35/repeat_interleave_simt.h:247` |
| 表展开调度 | `op_kernel/arch35/repeat_interleave_simt.h:302` |
| 标量拷贝 | `op_kernel/arch35/repeat_interleave_simt.h:362` |
| 查表拷贝 | `op_kernel/arch35/repeat_interleave_simt.h:388` |
| Process | `op_kernel/arch35/repeat_interleave_simt.h:402` |

---

## 6. TilingData 字段说明

`RepeatInterleaveTilingKernelDataSimt`（`op_host/arch35/repeat_interleave_tiling_simt.h:30`）全部字段为 `int64_t`，小值字段也同宽直传，避免 kernel 转换：

| 字段 | 含义 | 消费方 |
|---|---|---|
| `cumSumCoreNum` | 前缀和使用的核数 | `CumSumExclusive`、`GetWorkspaceSize`、`PostTiling` |
| `cumSumNormalCoreRepeatsCount` | 正常核处理的 repeats 个数 | `CumSumExclusive` |
| `cumSumNormalCoreLoops` | 正常核循环次数 | `CumSumExclusive` |
| `cumSumTailCoreLoops` | 尾核循环次数 | `CumSumExclusive` |
| `cumSumNormalUbFactors` | 正常循环每趟处理的 repeats 个数 | `CumSumExclusive` |
| `cumSumNormalCoreTailUbFactors` | 正常核尾循环个数 | `CumSumExclusive` |
| `cumSumTailCoreTailUbFactors` | 尾核尾循环个数 | `CumSumExclusive` |
| `mergedDims[3]` | `[0]=0, [1]=M, [2]=0`；`[1]` 复用为 coreSum 元素偏移 | `CumSumExclusive::Init` |
| `usedCoreNum` | 主拷贝核数 | `SimtImpl` |
| `rank` | 连续轴合并后的内部 rank（kernel 视角） | `SimtImpl` |
| `axis` | 合并后的 repeat 轴下标 | `SimtImpl` |
| `repeatAxisSize` | `M = x.shape[axis]` | `SimtImpl` |
| `totalRepeatSum` | `R = y.shape[axis]` | `SimtImpl` |
| `totalOutSize` | 输出元素总数 | `SimtImpl` |
| `isRepeatScalar` | 是否标量 repeats | `SimtImpl` |
| `srcRowTabOffset` | `srcRowTab` 相对 user workspace 的字节偏移 | `SimtImpl` |
| `outStrides[4]` | 合并后输出行主序 strides | `SimtImpl` |
| `xStrides[4]` | 合并后输入视图 strides | `SimtImpl` |

> `formerCoreOutNum`、`tailCoreOutNum`、`repeatsCount` 不再下发 tiling data：kernel `Init` 分别由 `totalOutSize/usedCoreNum`、`R/M` 推导。

---

## 7. 性能设计点

1. **免物化**：非连续 `self` 不再 `Contiguous`，省掉一次 GM→GM 拷贝；对只读的 `repeat_interleave`，视图直接作为源是天然安全的。
2. **免 BOOL cast**：NC 路径按原始字节拷贝，`T` 可以是 BOOL/int8 等任意 dtype，不需要 `BOOL → INT8 → BOOL`。
3. **免每核读 repeats[0]**：标量路径的 `r0` 由 kernel `Init` 从 `R / M` 推得，不再每核搬 `repeats[0]`。
4. **标量路径免表免同步**：源行 `q / r0` 现算，不建 `srcRowTab`，不调用 `SyncAll`，核间完全独立。
5. **魔数除法**：把逐元素的整数除法换成 `UintDiv(magic, shift)`；末维用 remainder，少一次除法。
6. **输出均匀切核**：按 `totalOutSize` 均分，而非按 `M`/batch 切分；对“输出远大于输入”的 repeat 场景负载更均衡。
7. **GM/UB 自适应**：小 repeats 每核冗余扫描，避免 `CumSumExclusive` 的多核同步；大 repeats 用多核分片前缀和，避免单核扫描过长。
8. **表展开负载分散**：发牌式行分配让展开负载均匀落到所有核/线程。
9. **单 VF 双模式**：`kScalarRepeat` 编译期分叉，标量和 tensor 共用一套主拷贝 VF，避免实例膨胀的同时保持热循环无运行时分支。

---

## 8. 边界与风险

| # | 事项 | 结论/影响 | 建议 |
|---|---|---|---|
| 1 | rank > 4 的非连续视图 | aclnn 会先 `Contiguous` 物化，因此 aclnn 路径正确；GE 图模式若直接把 rank > 4 视图喂给算子，Simt `IsCapable` 为 false，会落到 Repeat/Norm，而它们按连续布局读 `inputShape_`，存在忽略 stride 的风险 | 确认 GE 图模式是否保证视图先物化；或在 Base tiling 对 `isView_ && rank > 4` 明确拒绝/物化 |
| 2 | 负 stride | 门控只检查 `stride != 0`，未检查 `< 0`；kernel 把 stride cast 到无符号域，负值会变成巨大正数 | 在 `isSupportNCNonContiguousPath` 增加 `stride >= 0` 检查；若 ACL 视图不支持负 stride，可补注释 |
| 3 | 零 stride | 已在 aclnn 门控排除（broadcast/expand 视图走物化路径） | 保持；若未来要支持 `stride == 0`，需要专门的地址映射 |
| 4 | `IntWithDim` 的 int64 → int32 窄化 | 当前 scalar 路径不读 repeats[0]（`r0` 由 `R/M` 推得），不会截断；但该 cast 对 scalar 路径是冗余的 | 若后续 scalar 路径改为读 repeats，需加 `repeats <= INT32_MAX` 校验或保持 int64 |
| 5 | `isSupportNCNonContiguousPath` 的 `axis`/`outputSize` | 未使用，属预留参数 | 可删除或标注 `[[maybe_unused]]` |
| 6 | 视图 stride 指针为空 | Base 会退化为 `isView_ = false` 并按 storage shape 处理；对非连续视图会算错 | 确认框架对 view 一定会给 stride；否则在 Base 加告警/拒绝 |
| 7 | GM workspace 无 32B 对齐 | prefix/coreSum 用 `DataCopyPad`，srcRowTab 用标量逐元素读写，当前不需要对齐 | 保持；若未来改成向量化读写，需要重新引入对齐 |
| 8 | tilingdata 冗余字段 | `threadNum`、`cumSumTailCoreRepeatsCount` 已从 Simt 结构体删除（kernel 未消费） | — |
| 9 | `prefixAddr_` 声明为 `uint32_t*` | int64 key 下实际是 `int64_t*`，使用处做了 `reinterpret_cast`，仅类型声明不严谨 | 可改成 `uint8_t*` 或 `void*`，减少误导 |
| 10 | 空输出仍计算前缀和 tiling/分配 workspace | kernel 整核空跑，功能正确；有少量 host 计算和 workspace 浪费 | 可在 tiling 提前置零 prefix 相关字段，非必须 |
| 11 | `isCumSumCast_` 的双重设置 | `DoOpTiling` 先按 `useInt64_` 设置，`CumSumTiling` 又按 `R > INT32_MAX` 设置；正常路径两者一致。边界上，若某个非 axis 维为 0 导致 `totalOutSize == 0` 而 `R > INT32_MAX`，`isCumSumCast_` 可能为 true 但 key 仍为 int32；此时 ubFactor 按 cast 预算计算，偏保守，且空输出 kernel 整核空跑，不影响正确性 | 保持；可在注释中说明该边界 |
| 12 | GE 图模式下的非连续 `repeats` | aclnn 路径会先物化 `repeats`；但 tiling 对 `repeats` 直接取 `GetStorageShape()`，未检查 `InputIsView(1)`。若 GE 图模式未物化非连续 repeats，可能 shape 校验失败或按连续布局读错 | 确认 GE 是否保证物化；或在 Base 对 `repeats` 的视图输入做显式处理/拒绝 |

---

## 9. 测试现状与建议

### 9.1 现状

- `index/repeat_interleave/tests/ut/op_api` 有若干 `self not contiguous` 用例（如 `test_aclnn_repeat_interleave_with_dim.cpp`、`test_aclnn_repeat_interleave_int_with_dim.cpp`），但若 UT 运行的平台不是 RegBase，实际走的是物化路径，未覆盖 SIMT 门控。
- `index/repeat_interleave/tests/ut/op_host/arch35/test_repeat_interleave_tiling.cpp` 只引用了 `repeat_interleave_tiling_normal.h`，未构造 `isView_`/stride，也没有断言 key 301~304。
- `tests/st/arch35/*.csv` 的输入都是连续 shape，没有非连续 stride 用例。
- 按提交说明，当时验证为：ophost UT 29/29、opkernel ascend950 构建 SUCCESS、opapi UT 48/50（2 例环境基线失败）。这些结果不覆盖上表的 NC 分支。

### 9.2 建议补充的用例

| 用例 | 目的 |
|---|---|
| 4 个 key 各一例（301/302/303/304） | 覆盖宽度 × 路由矩阵 |
| rank 1/2/3/4 × axis 首/中/尾 | 覆盖坐标分解与 `axis == rank-1` 分支 |
| scalar repeats（含 `M == 1` 广播） | 覆盖 `q / r0` 与商恒 0 |
| tensor repeats（含 0 repeats、单元素 `[1]`） | 覆盖 `srcRowTab` 空区间与标量归类 |
| BOOL self | 验证 NC 路径不做 cast |
| int32 repeats + 大 output（触发 `isCumSumCast_`） | 覆盖 U=int32 / V=int64 扩宽扫描 |
| int64 repeats + 小 M（UB 档） | 覆盖 UB 档 int64 |
| 空输出（所有 repeats 为 0 / 某个非 axis 维为 0） | 覆盖整核空跑 |
| rank > 4 视图、零 stride 视图 | 验证回退物化路径 |

---

## 10. 附录

### 10.1 数值示例

**示例 A：tensor repeats**

```text
x: viewShape = (2, 3), viewStrides = (1, 2), axis = 1
repeats = [2, 1, 3]（int32）
M = 3, R = 6, totalOutSize = 12
outStrides = [6, 1]
xStrides   = [1, 2]
prefix     = [0, 2, 3]          // 排他前缀
srcRowTab  = [0, 0, 1, 2, 2, 2]
```

输出下标 `out = 4`：

```text
dim0 = 4 / 6 = 0, rem = 4
axis 是最后一维：q = rem = 4
srcRow = srcRowTab[4] = 2
srcOffset = 0 * 1 + 2 * 2 = 4
y[4] = x[4]
```

再验证 `out = 2`：`q = 2`，`srcRow = srcRowTab[2] = 1`，`srcOffset = 1 * 2 = 2`，`y[2] = x[2]`；`out = 5`：`q = 5`，`srcRow = srcRowTab[5] = 2`，`srcOffset = 4`，`y[5] = x[4]`。可见源行 2 被连续写到输出行 3、4、5。

**示例 B：scalar repeats**

```text
x: viewShape = (2, 3), viewStrides = (1, 2), axis = 1
repeats = 2
M = 3, R = 6, totalOutSize = 12
r0 = R / M = 2
```

输出下标 `out = 4`：

```text
dim0 = 4 / 6 = 0, rem = 4
q = rem = 4
srcRow = q / r0 = 4 / 2 = 2
srcOffset = 0 * 1 + 2 * 2 = 4
y[4] = x[4]
```

### 10.2 术语表

| 术语 | 含义 |
|---|---|
| NC | Non-Contiguous，非连续视图输入 |
| `M` | `x.shape[axis]`，repeat 轴源行数；也是 `repeats` 为 1D 时的长度 |
| `R` | `y.shape[axis]`，repeat 轴输出行数 |
| `r0` | scalar repeats 的重复次数，`R / M` |
| `IdxT` | SIMT 路径统一宽度（int32 或 int64），用于输出下标、坐标、偏移 |
| `U` / `V` | repeats 输入 dtype / 前缀和与行表的统一宽度 |
| `srcRowTab` | 输出行到源行的映射表，长度 `R` |
| `prefix` | repeats 的前缀和，长度 `M` |
| `xSpan` | 源视图在底层 storage 中的地址跨度（元素数，相对 view 起点，不含 `viewOffset`），用于宽度决策 |
| `DCache` | SIMT 占用的 128KB UB 缓存 |

### 10.3 快速定位

```text
aclnn：
  op_api/aclnn_repeat_interleave.cpp        门控 + 视图直传 + API 分派
  op_api/repeat_interleave.cpp              l0op 封装 + 输出 shape

tiling：
  op_host/arch35/repeat_interleave_tiling_arch35.cpp   注册入口
  op_host/arch35/repeat_interleave_tiling_base.{h,cpp} 视图感知 + 公共字段 + CumSumTiling
  op_host/arch35/repeat_interleave_tiling_simt.{h,cpp} SIMT 模板 + key + workspace
  op_host/arch35/repeat_interleave_tiling_repeat.cpp   priority 1
  op_host/arch35/repeat_interleave_tiling_normal.cpp   priority 2

kernel：
  op_kernel/repeat_interleave_apt.cpp                   key 分派
  op_kernel/arch35/repeat_interleave_simt.h            SIMT 主拷贝
  op_kernel/arch35/cum_sum_exclusive.h                 GM 档前缀和
```
