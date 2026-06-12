## avg_pool `__VEC_SCOPE__` 整改精度问题分析报告

### 1. 原始整改（产生精度问题）

提交 `96deb45b0` 将 avg_pool 的 `__VEC_SCOPE__` 代码块提取为 `__simd_vf__` 函数，其中数据指针参数使用了 `__ubuf__` 类型。以 `avg_pool_nhwc_small_kernel.h` 中的 `NhwcSmallComputeMultiBatchVf` 为例：

**原版（有问题）**：

```cpp
__simd_vf__ inline void NhwcSmallComputeMultiBatchVf(
    __ubuf__ T* dstAddr, __ubuf__ T* srcAddr, __ubuf__ U* indexAddr,  // ← dstAddr, srcAddr 是 __ubuf__
    ...)
{
    ...
    AvgPoolSplitBatch<T, U, T, false>(
        dstAddr, srcAddr, v0, ...);   // ← 隐式传给 __local_mem__ 参数的 callee
}
```

而 `AvgPoolSplitBatch` 的声明是：

```cpp
__simd_callee__ inline void AvgPoolSplitBatch(
    __local_mem__ Z* dstLocalAddr, __local_mem__ T* srcAddr, ...);  // ← 期望 __local_mem__
```

这里 `__ubuf__` 被**隐式转换**为 `__local_mem__` 传入 callee。编译器对 `__ubuf__` 指针施加 `restrict`（无别名）假设，会激进重排访存指令；而原始 `__VEC_SCOPE__` 代码直接使用 `__local_mem__` 指针，不存在此优化。

### 2. 为什么 ST 单算子测试没发现

精度问题仅在网络端到端测试中出现，ST 单算子测试通过。原因：

- ST 测试的输入数据为正常浮点数，**不含 NaN/Inf**
- 正常数据下，`restrict` 重排访存的**计算结果不变**（加法和除法的交换律保证相同结果）
- 网络场景中，**上游算子产生了 NaN/Inf 极端值**，这些值进入 avg_pool 后，访存顺序差异导致 NaN 传播到不同输出位置，表现为余弦相似度 `nan`

简单说：编译器的指令重排在正常数据下无影响，在异常数据下会改变 NaN 的"污染范围"。

### 3. 库上同类整改的参考

库中已有两种安全的 `__VEC_SCOPE__` → VF 整改模式：

**模式 A — `__local_mem__` 直通（scatter_add、bucketize_v2）**：

```cpp
__simd_vf__ inline void ComputeUniqueIdNumVf(
    __local_mem__ IDX_T* indicesAddr, __local_mem__ int32_t* uniqueIdCountsAddr, ...)
{
    ComputeUniqueIdNumInt64<IDX_T>(indicesAddr, uniqueIdCountsAddr, ...);
    // __local_mem__ → __local_mem__，无转换，与 __VEC_SCOPE__ 语义一致
}
```

**模式 B — `__ubuf__` + 显式强转回 `__local_mem__`（max_pool_grad）**：

```cpp
__simd_vf__ inline void ProcessSingleNcBatch(
    __ubuf__ TYPE_ORIG_X* computeAddr, ...)
{
    ProcessW(
        (__local_mem__ TYPE_ORIG_X*)computeAddr, ...);  // ← 显式强转
}
```

原版 avg_pool 的问题在于：**既没有像模式 A 那样直接用 `__local_mem__`，也没有像模式 B 那样显式强转回 `__local_mem__`**，而是依赖编译器隐式转换——这是库上所有已整改算子中都**不存在的写法**。

### 4. 本次修复

采用**模式 A（`__local_mem__` 直通）**，与 `scatter_add` / `bucketize_v2` 完全一致：

**新版（安全）**：

```cpp
__simd_vf__ inline void NhwcSmallComputeMultiBatchVf(
    __local_mem__ T* dstAddr, __local_mem__ T* srcAddr, __ubuf__ U* indexAddr,  // ← dstAddr, srcAddr 改为 __local_mem__
    ...)
{
    ...
    AvgPoolSplitBatch<T, U, T, false>(
        dstAddr, srcAddr, v0, ...);   // ← __local_mem__ → __local_mem__，零地址空间转换
}
```

### 5. 总结

|                       | 原版（有问题） | scatter_add（成功） | max_pool_grad（成功） | 本次修复 |
|-----------------------|:---------:|:---------------:|:------------------:|:----:|
| VF 数据指针             | `__ubuf__` | `__local_mem__` | `__ubuf__`      | `__local_mem__` |
| VF → callee 方式       | 隐式转换    | 直通              | 显式强转           | 直通 |
| restrict 语义          | 有（引入风险）| 无               | 有（显式cast消除歧义）| 无 |

本次修复消除了 `__ubuf__` 引入的额外 `restrict` 语义，使编译器对 VF 函数的处理与原始 `__VEC_SCOPE__` 代码块保持一致。
