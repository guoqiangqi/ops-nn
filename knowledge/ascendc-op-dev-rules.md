---
name: ascendc-op-dev-rules
description: Generic rules for AscendC operator development — tiling, kernel, VF, API patterns, and pitfalls
type: reference
---

# AscendC 算子开发通用规则

## 一、代码目录结构

```
op_host/arch35/*_tiling_arch35.cpp   — Tiling 策略计算（实现）
op_host/arch35/*_tiling_arch35.h     — Tiling 常量/结构体声明
op_kernel/arch35/*_tiling_data.h     — TilingData 结构体定义
op_kernel/arch35/*_tiling_key.h      — TilingKey 模板参数声明
op_kernel/arch35/*.h                 — 各模板的具体实现
op_kernel/*_apt.cpp                  — Kernel 入口分发
```

- TilingData 和 TilingKey 是与 kernel 共享的接口定义，修改需要同步

---

## 二、Tiling 规则

### 2.1 硬件参数

| 参数 | 获取方式 | 禁止写死 |
|------|---------|---------|
| ubSize | `GetCoreMemSize(UB)` | ✓ |
| coreNum | `GetCoreNumAiv()` | ✓ |
| blockSize | `GetUbBlockSize()` | ✓ |
| cacheLineSize | `GetCacheLineSize()` | ✓ |

### 2.2 处理流程

```
GetPlatformInfo() → GetShapeAttrsInfo() → FusedAxis() → CalcTilingInfo()
→ SetAndPrintTilingData() → SetWorkspaceSize() → SetBlockDim() + SetTilingKey()
```

### 2.3 约束

- shape/dtype 校验必须做
- 每个函数有效代码行数 ≤ 50（不含空行和注释）
- Attr 按 REG_OP 中定义顺序用**索引**访问，不按名称

### 2.4 UB 分配约束

- reduce_sum类算子，预留二分累加缓存（cacheBuf）
- 所有 buffer 计入 double buffer 开销后，总和不超过 `ubSize - cacheBuf`
- 各 buffer 的使用和复用关系在 kernel 设计阶段明确

### 2.5 所有 InitBuffer 大小必须 blockSize(32B) 对齐

```cpp
preReduceUbSize  = CeilAlign(rUF * aUF * sizeof(D_T), blockSize)
postReduceUbSize = CeilAlign(aUF * sizeof(D_T), blockSize)
tmpBufUbSize     = CeilAlign(rUF * aUF * sizeof(float), blockSize)
```

---

## 三、APT 入口规则

### 3.1 模板参数

```cpp
// TPL 声明的 bool 参数直接展开为模板参数
template <bool isGroup, bool isRA>
__global__ __aicore__ void kernel_entry(
    GM_ADDR input0, GM_ADDR input1, ...,  // 按 REG_OP 定义顺序
    GM_ADDR output0, GM_ADDR output1, ...,
    GM_ADDR workspace, GM_ADDR tiling)     // 最后固定加 workspace 和 tiling
```

- 模板参数与 `*_tiling_key.h` 保持一致
- 入参顺序 = REG_OP 定义顺序，最后固定加 `workspace` 和 `tiling`

### 3.2 dtype 获取

用 `DTYPE_<INPUT_NAME>` 获取INPUT_NAME输入数据类型（框架按 REG_OP 首个输入命名）：
假设第一个输入叫 mean_all，则框架自动定义 DTYPE_MEAN_ALL

- 框架按 REG_OP 中注册的 dtype 列表为每种类型生成独立编译实例
- 不需要手动 `if constexpr (dtype == ...)` 分支

### 3.3 TilingData 获取与传递

```cpp
REGISTER_TILING_DEFAULT(TilingDataStructName);
GET_TILING_DATA_WITH_STRUCT(TilingDataStructName, tilingData, tiling);
// 传入 &tilingData 指针
op.Init(..., &tilingData);
```

- Kernel 的 Init 接收 `TilingData*` 指针，**不是** `GM_ADDR tiling`

---

## 四、VF（Vector Function）规则

### 4.1 语法约束

| 规则 | 说明 |
|------|------|
| for 起始 | 必须从 0 开始 |
| 循环控制类型 | 必须是 `uint16_t` |
| 最大嵌套 | ≤ 4 层 |
| 数组 | VF 内不支持 |
| 类成员变量 | VF 内禁止使用，在 VF 外赋值给局部变量再传入 |
| if else | 用 `if constexpr()` 代替运行时的 `if else` |

### 4.2 循环范式

```cpp
uint16_t repeatTime = static_cast<uint16_t>(
    (static_cast<uint32_t>(totalElems) + kRepF32U - 1) / kRepF32U);
for (uint16_t i = 0; i < repeatTime; ++i) {
    int32_t offset = static_cast<int32_t>(i) * kRepF32;
    // ...
}
```

- `kRepF32 = 256 / sizeof(float) = 64`, `kRepF32U = static_cast<uint16_t>(64)`
- `offset` 用 `static_cast<int32_t>(i) * kRepF32`，避免 `uint16_t` × `int32_t` 隐式转换

### 4.3 成员变量提取

```cpp
// VF 外提取 tiling 数据到局部变量
float scalarVal = static_cast<float>(tilingData_->someAttr);
int32_t dimVal = static_cast<int32_t>(tilingData_->someAlignField);

__VEC_SCOPE__ {
    // 使用 scalarVal, dimVal（局部变量，非类成员）
}
```

### 4.4 性能规则 (arch35)

连续超过 1 个 vector 计算必须放进同一个 VF 内，减少 UB↔寄存器读写次数。例如 elewise 链式操作 `a → f(a) → g(f(a)) → h(g(f(a)))` 应融合在一个 VF 内完成。

---

## 五、Regbase VF API 速查

### 5.1 命名空间: `AscendC::Reg::`

```cpp
// 寄存器声明
AscendC::Reg::RegTensor<float> f32Reg;
AscendC::Reg::RegTensor<half>  tReg;
AscendC::Reg::MaskReg maskReg;

// UB 指针
__ubuf__ float* f32Ptr = (__ubuf__ float*)localTensor.GetPhyAddr();
```

### 5.2 DataCopy (Load/Store)

```cpp
// Load: UB → 寄存器 (2 参数, 无 mask)
Reg::DataCopy(reg, ubPtr + offset);

// Load b16→f32: DIST_UNPACK_B16 只加载 VL/2 字节 (64 half = 128B)
Reg::DataCopy<T, Reg::LoadDist::DIST_UNPACK_B16>(tReg, tPtr + offset);

// Store: 寄存器 → UB (3 参数, 带 mask)
Reg::DataCopy(ubPtr + offset, reg, maskReg);
```

### 5.3 UpdateMask

```cpp
// 函数签名: 参数为 uint32_t& 引用传递
template <typename T>
__simd_callee__ inline MaskReg UpdateMask(uint32_t& scalarValue);
```

**关键**: `scalarValue` 在函数内部自动递减 VL_T (float:64, half:128)。
调用后不可再手动递减 `remaining`。

```cpp
uint32_t remaining = static_cast<uint32_t>(totalElems);
for (uint16_t i = 0; i < repeatTime; ++i) {
    maskReg = Reg::UpdateMask<float>(remaining);
    // remaining 已被自动递减，不可再写 remaining -= 64
}
```

### 5.4 计算操作

```cpp
// Binary: dst = src0 op src1
Reg::Add/Sub/Mul/Div(dst, src0, src1, mask);

// 带 MaskMergeMode:
Reg::Add<T, Reg::MaskMergeMode::ZEROING>(dst, src0, src1, mask);

// Scalar: dst = src op scalar（无 Subs，用 Adds 负值代替）
Reg::Adds/Muls(dst, src, scalar, mask);

// Unary
Reg::Sqrt/Abs/Exp/Ln/Neg(dst, src, mask);

// Fill register
Reg::Duplicate(dst, scalarValue);

// Cast between register types
static constexpr Reg::CastTrait kCastTrait = {
    Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
    Reg::MaskMergeMode::ZEROING, Reg::RoundMode::CAST_NONE
};
Reg::Cast<DstT, SrcT, kCastTrait>(dstReg, srcReg, mask);
```

### 5.5 MaskMergeMode

| 模式 | 说明 |
|------|------|
| `ZEROING` | mask 外元素置零 |
| `MERGING` | mask 外元素保持原值 |

---

## 六、ReduceSum API

### 6.1 多维归约（Level 2, `adv_api/reduce/reduce.h`）

```cpp
// 重载1: 调用者提供 sharedTmpBuffer
template <class T, class pattern, bool isReuseSource = false>
__aicore__ inline void ReduceSum(
    const LocalTensor<T>& dst, const LocalTensor<T>& src,
    const LocalTensor<uint8_t>& sharedTmpBuffer,
    const uint32_t srcShape[], bool srcInnerPad);

// 重载2: 内部 PopStackBuffer 自动分配
template <class T, class pattern, bool isReuseSource = false>
__aicore__ inline void ReduceSum(
    const LocalTensor<T>& dst, const LocalTensor<T>& src,
    const uint32_t srcShape[], bool srcInnerPad);
```

### 6.2 参数

| 参数 | 说明 |
|------|------|
| `Pattern::Reduce::RA` | R轴归约，保留A轴。srcShape={R,A}，输出 (1,A) |
| `Pattern::Reduce::AR` | A轴归约，保留R轴。srcShape={R,A}，输出 (R,1) |
| `isReuseSource` | true=API 可修改 src 内存作临时空间（调用后不再读 src） |
| `srcShape` | `uint32_t[2] = {R, A}` |
| `srcInnerPad` | Ascend950 下该参数预留，传 true 即可 |

### 6.3 用法

```cpp
// ReduceSum 之后不再需要 src → isReuseSource=true
uint32_t shape[] = {R, A};
ReduceSum<ComputeT, Pattern::Reduce::RA, true>(
    dst, src, shape, true);
```

### 6.4 约束

- **不支持 src 与 dst 地址重叠**
- **不支持 sharedTmpBuffer 与 src 或 dst 地址重叠**
- 内部算法不处理累加计算时的数据溢出
- src 起始地址需 32B 对齐
- 只支持二维 shape

---

## 七、UB Buffer 分配规则

### 7.1 通用原则

- 输入 buffer 按实际 dtype 分配，中间计算 buffer 按 float32 分配
- 需要 MTE/Vector 流水并行时开 double buffer（bufNum=2），否则 bufNum=1
- 生命周期不重叠的 buffer 可复用同一块 UB 空间
- 输出 buffer（MTE3）与输入/计算 buffer 分离，单独分配

### 7.2 InitBuffer 对齐

所有 `InitBuffer` 的大小必须 blockSize(32B) 对齐。Tiling 侧通过 `CeilAlign(..., blockSize)` 保证。

### 7.3 临时计算 Buffer 布局

- compute 区：承载 R×A 维度的中间计算结果，作为 ReduceSum 的 src
- reduce 输出区：与 compute 区分离（ReduceSum 不支持 src/dst 地址重叠）
- 如有多轮累加需求（非二分路径），额外预留累加器区

---

## 八、二分累加规则

### 8.1 触发条件

- `rLoopCnt = CeilDiv(R, rUF)`

### 8.2 核心变量

```cpp
bisectionPos  = FindNearestPower2(rLoopCnt);  // ≤ rLoopCnt 的最大 2 的幂
bisectionTail = rLoopCnt - bisectionPos;
treeDepth     = CalLog2(bisectionPos) + 1;
```

### 8.3 Phase A (ri < bisectionTail)

头尾配对: iter[ri] ↔ iter[ri+bisectionPos]

每对: CopyIn(ri) → Compute → CopyIn(ri+bisectionPos) → Compute+Add → MergeTmpBuf → ReduceSum → UpdateCache

### 8.4 Phase B (bisectionTail ≤ ri < bisectionPos)

独立处理: CopyIn → Compute → ReduceSum → UpdateCache

### 8.5 最终读取

```cpp
cache[(treeDepth - 1) * dimAAlign]  // dimAAlign: A 轴对齐后的元素数
```

### 8.6 GetCacheID

```cpp
__aicore__ inline uint64_t GetCacheID(int64_t idx) {
    return AscendC::ScalarGetCountOfValue<1>(idx ^ (idx + 1)) - 1;
}
```

---

## 九、常见陷阱

| # | 陷阱 | 正确做法 |
|---|------|---------|
| 1 | `ReduceSum` 输入输出同地址 | src 和 dst 必须分开（不支持地址重叠） |
| 2 | `UpdateMask` 后手动递减 `remaining` | `remaining` 已自动递减，不可再手动减 |
| 3 | VF 内用 `int32_t i` 做循环控制 | 必须用 `uint16_t i` |
| 4 | VF 内直接访问 `tilingData_->xxx` | VF 外提取到局部变量 |
| 5 | `DataCopy` 做 MTE 搬运 | 必须用 `DataCopyPad` |
| 6 | 非二分路径跨 R 迭代 ReduceSum 结果覆盖 | 需要累加器保存跨迭代的中间结果 |
| 7 | `InitBuffer` 大小非 blockSize 对齐 | Tiling 侧 `CeilAlign(..., blockSize)` |
| 8 | VF 内用运行时 `if (needCast)` | 必须用 `if constexpr (kNeedCast)` |
| 9 | DB=2 是否开启取决于二分 | DB=2 用于 MTE/Vector 流水并行，与是否二分无关，应始终启用 |

---

## 十、编译与代码规范

### 10.1 Ops::Base 命名空间 API 白名单

`Ops::Base` **只提供以下 4 个函数**，不存在 `Max`/`Min`/`Clamp` 等：

| 函数 | 签名 |
|------|------|
| `CeilDiv(T a, T b)` | `(a + b - 1) / b` |
| `FloorDiv(T a, T b)` | `a / b` |
| `CeilAlign(T a, T b)` | `((a + b - 1) / b) * b` |
| `FloorAlign(T a, T b)` | `(a / b) * b` |

- 需要 `min`/`max` 时使用 `std::min`/`std::max`，必须 `#include <algorithm>`
- **禁止类推**：不能因为 `CeilDiv` 存在就假设 `Max` 也存在。

验证命令：
```bash
grep -n "函数名" $(find build/third_party/opbase/pkg_inc -name "math_util.h")
```

### 10.2 整数类型严格匹配

| API 返回值 | 返回类型 | 比较/赋值时注意 |
|-----------|---------|---------------|
| `GetDimNum()` | `size_t`（无符号） | 不要直接用 `int64_t` 变量比较 |
| `GetShapeSize()` | `int64_t` | — |
| `GetUbBlockSize()` | `uint64_t` | — |
| `GetCoreNumAiv()` | `int64_t` | — |

```cpp
// ✅ 对: 用 auto 接收
auto rank = shape.GetDimNum();

// ✅ 对: 显式转换
OP_CHECK_IF(static_cast<int64_t>(shapeI.GetDimNum()) != rank, ...);

// ❌ 错: size_t vs int64_t 直接比较产生 -Wsign-compare
OP_CHECK_IF(shapeI.GetDimNum() != rank, ...);
```

### 10.3 禁止死代码（-Werror=unused-variable）

```cpp
// ❌ 错: 变量被计算但从未使用
int64_t unusedVal = static_cast<int64_t>(platInfo.blockSize) / someSize;

// ✅ 对: 不用的变量不要声明
```

写完 tiling 函数后自查：每个局部变量是否都有对应的使用点。

### 10.4 模板参数不能用于非模板作用域

```cpp
// ❌ 错: 模板参数 D_T 在匿名 namespace 中不可见
namespace {
constexpr int32_t kDTypeSize = sizeof(D_T);  // error: 'D_T' not declared
}

// ✅ 对: 放在模板类内部
template <typename D_T>
class Kernel {
    static constexpr int32_t kDTypeSize = sizeof(D_T);
};
```

### 10.5 Builder 模式禁止值拷贝

AscendC UT 框架的 `TilingContextFaker` 禁用了拷贝构造函数。链式调用返回的引用不能用 `auto` 保存：

```cpp
// ❌ 错: auto 推导为值类型，触发已删除的拷贝构造
auto builder = gert::TilingContextFaker().SetOpType(...);

// ✅ 对: auto& 绑定引用
auto& builder = gert::TilingContextFaker().SetOpType(...);

// ✅ 更好: 全程链式调用，不保存中间变量
auto holder = gert::TilingContextFaker()
    .SetOpType(...)
    .NodeIoNum(...)
    ...
    .Build();
```

### 10.6 增量编译原则

写成一段就编译一段，不要等全部写完再一次性编译：

1. 写完 tiling → `bash build.sh --ophost --soc=ascend950`
2. 编译通过 → 写 kernel
3. 写完 kernel → `bash build.sh --opkernel --ops=xxx --soc=ascend950`（kernel 编译）
4. 写完 UT → `bash build.sh -u --ophost --ops=xxx --soc=ascend950`
5. UT 通过 → 完成
