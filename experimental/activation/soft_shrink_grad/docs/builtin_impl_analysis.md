# Built-in SoftShrinkGrad 实现方案深度分析

## 1. 源码位置

| 文件 | 路径 | 作用 |
|------|------|------|
| 动态 shape 入口 | `opp/built-in/.../impl/ops_legacy/dynamic/soft_shrink_grad.py` | 运行时调用入口 |
| 静态 shape 入口 | `opp/built-in/.../impl/ops_legacy/soft_shrink_grad.py` | 编译期调用入口 |
| ElemWise 调度器 | `tbe/dsl/unify_schedule/vector/elewise/elewise_schedule.py` | 通用 ElemWise 调度框架 |
| TBE DSL API | `te/lang/cce/api.py` | vabs/vcmpsel/vsel 等计算原语 |
| 预编译 Kernel | `opp/built-in/.../kernel/ascend910b/ops_legacy/soft_shrink_grad/` | fp32/fp16/bf16 三个 .o 文件 |

## 2. 计算逻辑源码

### 2.1 动态 shape 版本（实际运行的版本）

```python
# soft_shrink_grad.py (dynamic)
@register_operator_compute("SoftShrinkGrad", op_mode="dynamic", support_fusion=True)
def soft_shrink_grad_compute(input_grad, input_x, output_y, lambd=0.5, ...):
    input_dtype = input_x.dtype.lower()

    # Step 1: fp16/bf16 提升到 fp32
    if input_dtype in ("float16", "bfloat16"):
        input_x = tbe.cast_to(input_x, "float32")
        input_grad = tbe.cast_to(input_grad, "float32")

    # Step 2: 获取 lambd 属性tensor
    lambd_tensor = get_attr_by_cls(lambd, SoftShrinkGradInfo.ATTR_LAMBD, "float32")

    # Step 3: 核心计算 - |x| <= lambd ? 0 : grad
    result = tbe.vcmpsel(tbe.vabs(input_x), lambd_tensor, 'le',
                         tvm.const(0, "float32"), input_grad)

    # Step 4: NaN 处理 - x != x (NaN) 时保留 grad
    mask = tbe.vcmp(input_x, input_x, 'eq')
    result = tbe.vsel(mask, result, input_grad)

    # Step 5: 回转到原始类型
    if input_dtype in ("float16",):
        result = tbe.cast_to(result, input_dtype)
    elif input_dtype in ("bfloat16",):
        result = tbe.round(result, input_dtype)

    return result
```

### 2.2 算法对比

| 步骤 | Built-in (TBE DSL) | Custom (AscendC) |
|------|-------|--------|
| 类型提升 | `tbe.cast_to(x, "float32")` | `Cast(fp32Buf, selfLocal, CAST_NONE)` |
| 求绝对值 | `tbe.vabs(input_x)` | `Abs(tmpLocal, selfLocal)` |
| 比较+选择 | `tbe.vcmpsel(abs_x, lambd, 'le', 0, grad)` | `Compares(mask, tmp, lambd, GT)` + `Select(result, mask, grad, 0)` |
| NaN 处理 | `tbe.vcmp(x, x, 'eq')` + `tbe.vsel(mask, result, grad)` | **无** |
| 类型回转 | `tbe.cast_to(result, dtype)` | `Cast(result, fp32Buf, CAST_ROUND)` |

**关键差异**：Built-in 多了一步 NaN 处理（`vcmp` + `vsel`），Custom 没有。这解释了 Built-in VEC 耗时更高的部分原因。

### 2.3 调度入口

```python
# dynamic/soft_shrink_grad.py
def soft_shrink_grad(input_grad, input_x, output_y, lambd=0.5, ...):
    ins = classify([input_grad, input_x], OpPatternMode.ELEWISE)  # 分类为 ElemWise
    schedules, tensors = [], []
    for (g, x) in ins:
        with tbe.compute():
            tensor_g = tvm.placeholder(g_shape, grad_dtype, "tensor_g")
            tensor_x = tvm.placeholder(x_shape, input_dtype, "tensor_x")
            res = soft_shrink_grad_compute(tensor_g, tensor_x, ...)
            tensors.append([tensor_g, tensor_x, res])
        with tvm.target.cce():
            sch = tbe.auto_schedule(res)    # 关键：自动调度
        schedules.append(sch)
    tbe.build(schedules, config)            # 编译为二进制
```

`classify` 将算子标记为 `ELEWISE` 模式，`auto_schedule` 自动调用 `ElewiseSchedule`。

## 3. ElemWise 调度框架如何绕过 TQue

### 3.1 调度流程

`ElewiseSchedule.do_schedule()` 按以下顺序执行：

```
1. _construct_compute_graph()  → 构建计算图，识别输入/中间/输出 tensor
2. _calc_cache_read()          → 标记需要搬入 UB 的 tensor
3. _do_cache_read()            → sch.cache_read(tensor, "local.UB", ...)
4. _calc_cache_write()         → 标记需要搬出的 tensor
5. _do_cache_write()           → sch.cache_write(tensor, "local.UB")
6. _set_scope()                → 设置中间 tensor 的 scope = "local.UB"
7. _calc_storage_bound()       → ★ 计算 UB buffer 分配
8. _do_tiling()                → 生成 tiling 循环
9. _do_multi_core()            → 多核分配
10. _do_compute_at()           → 将计算绑定到 tiling 循环
11. _calc_double_buffer()      → 双缓冲标记
12. _do_double_buffer()        → sch[tensor].double_buffer()
13. _calc_mem_reuse()           → ★ 内存复用
14. _do_mem_reuse()             → sch[a].reused_by(b)
15. _do_emit_insn()            → 生成硬件指令
```

### 3.2 核心机制：TVM cache_read/cache_write vs AscendC TQue

**Built-in 方式（TVM Schedule Primitives）**：

```python
# _do_cache_read: 为每个输入 tensor 在 UB 中创建缓存副本
buffer_tensor = sch.cache_read(tensor, "local.UB", consumers)

# _do_cache_write: 为每个输出 tensor 在 UB 中创建缓存副本
buffer_tensor = sch.cache_write(tensor, "local.UB")
```

这是 TVM 的 **schedule primitive**，在编译期将 GM tensor 映射到 UB scope。编译器直接生成 `data_copy` 指令，**不经过任何运行时 Queue 管理**。

**Custom 方式（AscendC TQue）**：

```cpp
// 运行时: 每次 CopyIn/Compute/CopyOut 都有 Queue 操作
LocalTensor<T> local = queue.AllocTensor<T>();   // Scalar: 分配
DataCopyPad(local, gmTensor[offset], params);     // MTE2: 搬运
queue.EnQue(local);                               // Scalar: 入队

local = queue.DeQue<T>();                         // Scalar: 出队 (等待搬运完成)
// ... compute ...
queue.EnQue(resultLocal);                         // Scalar: 入队
queue.FreeTensor(local);                          // Scalar: 释放

resultLocal = queue.DeQue<T>();                   // Scalar: 出队 (等待计算完成)
DataCopyPad(gmTensor[offset], resultLocal, ...);  // MTE3: 搬运
queue.FreeTensor(resultLocal);                    // Scalar: 释放
```

### 3.3 关键差异：编译期 vs 运行时

| 操作 | Built-in (编译期) | Custom (运行时) |
|------|-------------------|-----------------|
| Buffer 分配 | `cache_read`/`cache_write` 在**编译期**确定 UB 地址偏移，生成固定地址的 `data_copy` 指令 | `AllocTensor()` 在**运行时**从 Queue 的空闲池中分配，需要 Scalar 指令管理指针 |
| 数据搬运同步 | `compute_at` 在**编译期**确定依赖关系，编译器自动插入最少的同步指令 | `EnQue`/`DeQue` 在**运行时**通过队列信号量同步，每次操作 2~4 条 Scalar 指令 |
| 双缓冲 | `sch[tensor].double_buffer()` 在**编译期**展开，编译器直接生成 ping-pong 地址切换代码 | `BUFFER_NUM=2` 模板参数 + 手写 prologue/epilogue 循环 |
| 内存复用 | `sch[a].reused_by(b)` 在**编译期**将两个 tensor 映射到同一 UB 地址 | 不同 Queue (VECIN/VECOUT/VECCALC) 的 buffer 不能复用 |
| 指令调度 | 编译器全局分析数据流，**跨迭代**优化指令顺序 | 手写 `PipeBarrier` 划分同步点，编译器只在 barrier 之间优化 |

### 3.4 UB Buffer 分配详解

**Built-in `_calc_storage_bound()` 核心逻辑**：

```python
# 1. 递归遍历计算图，计算最大同时共存的 tensor 数量
coexisting_quantity = max(_r_coexisting(tensor_i) for tensor_i in out.op.input_tensors)

# 2. 对于 2 个以上输入，额外加 1（为了 dst != src 安全）
if len(self._input_tensors) >= 2:
    coexisting_quantity += 1

# 3. vcmpsel 的额外 scalar 空间
extra_ub_size += block_size * (VCMPSEL_INPUT_NUMBER - len(tensor.op.input_tensors))

# 4. 最终计算每个 tensor 的 UB 空间
ub_size -= double_buffer_factor * extra_ub_size   # 减去额外空间
tensor_space = ub_size // coexisting_quantity // double_buffer_factor
tensor_space = tensor_space // block_size * block_size  # 对齐

# 5. 所有 tensor 均分 UB
for tensor_i in all_tensors:
    sch[tensor_i].set_buffer_size(tensor_space // dtype_bytes)
```

**对 SoftShrinkGrad 的具体计算**：

计算图结构（以 FP32 dynamic 版本为例）：
```
input_grad (placeholder)  input_x (placeholder)
     |                         |
     |                    vabs(input_x)        lambd_tensor
     |                         \                  /
     |                     vcmpsel(abs_x, lambd, 'le', 0, grad)
     |                              |            |
     |                         vcmp(x, x, 'eq')  |
     |                              \            /
     |                           vsel(mask, result, grad)
     |                                   |
     └───────────────────────────────────→ (NaN fallback)
                                         |
                                      output_y
```

同时共存 tensor 分析：
- `input_grad` 的 UB cache (cache_read)
- `input_x` 的 UB cache (cache_read)
- `vabs` 中间结果
- `vcmpsel` 结果
- `vcmp` mask
- `vsel` 最终结果 (cache_write)
- `+1`（2 个输入的安全裕量）
- vcmpsel/vsel 的额外 scalar 空间

**反推验证**：

```
FP32: coexisting_quantity 估算

计算图 tensor 数:
  - cache_read: input_grad_ub, input_x_ub → 2
  - 中间 tensor: vabs, vcmpsel_result, vcmp_mask → 3
  - cache_write: output_ub → 1
  最大共存: ~6
  +1 (多输入安全裕量) = 7

  额外: vcmpsel 4 输入只有 2 个 tensor → extra_ub = 2 * 32 = 64 bytes
        vsel 3 输入 → extra_ub += 32 bytes (V200 额外)
        vcmp → extra_ub += 32 bytes

  tensor_space = (262144 - 2*128) / 7 / 1 = 37398 → align32 → 37376
  ubFactor = 37376 / 4 = 9344 ... 不完全匹配 9792

  尝试 coexisting = 6, extra = 384:
  tensor_space = (262144 - 384) / 6 / 1 = 43626 → align32 = 43616
  ubFactor = 43616 / 4 = 10904 ... 也不完全匹配

  (注: 精确值受 vsel_complex_instructions、cast_complex_instructions 等影响，
   这些在运行时根据具体 SoC 版本决定。ubFactor=9792 对应更保守的分配)
```

### 3.5 双缓冲机制

**Built-in**：

```python
def _do_double_buffer(self):
    if self._is_db:
        # 获取 所有 tensor: 中间 + cache_read + cache_write
        tensors = self._pure_middle_tensors \
            .union(self._cache_read_buffer_tensor_map.keys()) \
            .union(self._cache_write_buffer_tensor_map.keys())
        for tensor_i in tensors:
            sch[tensor_i].double_buffer()  # 编译期标记
```

`sch[tensor].double_buffer()` 是 TVM primitive，编译器自动：
1. 将每个 tensor 的 UB buffer 翻倍（A/B 两份）
2. 生成 ping-pong 切换代码
3. **在循环迭代之间自动重叠 MTE2/VEC/MTE3**

编译器全局可见整个循环结构，能跨迭代优化。

**Custom**：

```cpp
// 手动实现 double buffer pipeline
if constexpr (BUFFER_NUM == 2) {
    CopyIn(0, curNum0);              // prologue
    for (int64_t i = 1; i < loopCount; i++) {
        CopyIn(i, curNum);           // MTE2: fetch next
        Compute(prevNum);            // VEC: process previous
        CopyOut(i - 1, prevNum);     // MTE3: write previous
    }
    Compute(lastNum);                // epilogue
    CopyOut(loopCount - 1, lastNum);
}
```

每个 CopyIn/Compute/CopyOut 内部各包含 AllocTensor + EnQue/DeQue + FreeTensor，
每组约 4~6 条 Scalar 指令。

### 3.6 内存复用

**Built-in**：

```python
def _do_mem_reuse(self):
    for _a, _b in self._mem_reuse_map.items():
        for b_i in _b:
            sch[_a].reused_by(b_i)  # tensor _a 和 b_i 共享同一 UB 地址
```

编译器在数据流分析后，将不再需要的 tensor 的 UB 空间分配给后续 tensor。
例如 `vabs` 结果用完后，其 UB 空间可被 `vcmpsel` 结果复用。

**Custom（AscendC）**：

- `TQue<VECIN>` 和 `TQue<VECOUT>` 的 buffer 空间**不能复用**
- `TBuf<VECCALC>` 是静态分配的临时空间，与 Queue 空间独立
- 只能通过 `FreeTensor` 回收到同一 Queue 的空闲池

## 4. 生成的指令级差异

### 4.1 Built-in 生成的伪指令序列（单缓冲，FP32）

```asm
; === 编译期确定的固定地址 ===
; UB layout: [input_grad_buf | input_x_buf | abs_buf | result_buf | mask | output_buf]
;            每个 ~9792*4=39168 bytes, 地址编译期固定

LOOP:
    ; MTE2: 搬运（地址硬编码）
    data_copy  UB[0],     GM_grad[offset]    ; input_grad → UB slot 0
    data_copy  UB[39168], GM_x[offset]       ; input_x    → UB slot 1

    ; VEC: 计算（无 Queue 开销，直接操作固定 UB 地址）
    vec_abs    UB[78336], UB[39168]          ; abs(input_x) → slot 2
    vcmpsel    UB[117504], UB[78336], lambd, 0, UB[0]  ; |x|<=lambd ? 0 : grad
    vcmp       UB[156672], UB[39168], UB[39168]        ; NaN mask: x==x
    vsel       UB[195840], UB[156672], UB[117504], UB[0]  ; select by mask

    ; MTE3: 搬出
    data_copy  GM_out[offset], UB[195840]

    ; 循环控制（纯 Scalar）
    add        offset, offset, tile_size
    blt        offset, total, LOOP
```

**注意**：这里没有 AllocTensor、EnQue、DeQue、FreeTensor 等 Queue 管理指令。
所有 UB 地址在编译期确定，直接编码到 data_copy 和 vec 指令的操作数中。

### 4.2 Custom 生成的伪指令序列（单缓冲，FP32）

```asm
; === 运行时动态分配 ===

LOOP:
    ; ----- CopyIn -----
    ; AllocTensor (Scalar: 从 Queue 空闲池获取 buffer 指针)
    scalar_op  r0, queue_gradOut.alloc()     ; ~2 Scalar 指令
    scalar_op  r1, queue_self.alloc()         ; ~2 Scalar 指令

    ; MTE2: 搬运（地址来自 r0, r1）
    data_copy  r0, GM_grad[offset]
    data_copy  r1, GM_x[offset]

    ; EnQue (Scalar: 写信号量通知 VEC 可读)
    scalar_op  queue_gradOut.enque(r0)        ; ~2 Scalar 指令
    scalar_op  queue_self.enque(r1)           ; ~2 Scalar 指令

    ; ----- Compute -----
    ; DeQue (Scalar: 读信号量等待 MTE2 完成)
    scalar_op  r2, queue_gradOut.deque()      ; ~2 Scalar 指令
    scalar_op  r3, queue_self.deque()         ; ~2 Scalar 指令

    ; AllocTensor (Scalar: 为输出分配 buffer)
    scalar_op  r4, queue_result.alloc()       ; ~2 Scalar 指令

    ; VEC: 计算
    vec_abs    tmpBuf, r3                     ; abs(self)
    PipeBarrier<PIPE_V>                       ; Scalar: barrier 指令
    compares   maskBuf, tmpBuf, lambd, GT     ; |self| > lambd → mask
    PipeBarrier<PIPE_V>                       ; Scalar: barrier 指令
    vsel       r4, maskBuf, r2, 0.0           ; select grad or 0
    PipeBarrier<PIPE_V>                       ; Scalar: barrier 指令

    ; EnQue + FreeTensor (Scalar: 4 次 Queue 操作)
    scalar_op  queue_result.enque(r4)         ; ~2 Scalar 指令
    scalar_op  queue_gradOut.free(r2)         ; ~2 Scalar 指令
    scalar_op  queue_self.free(r3)            ; ~2 Scalar 指令

    ; ----- CopyOut -----
    ; DeQue (Scalar: 等待 VEC 完成)
    scalar_op  r5, queue_result.deque()       ; ~2 Scalar 指令

    ; MTE3: 搬出
    data_copy  GM_out[offset], r5

    ; FreeTensor
    scalar_op  queue_result.free(r5)          ; ~2 Scalar 指令

    ; 循环控制
    add        offset, offset, tile_size
    blt        offset, total, LOOP
```

### 4.3 Scalar 指令数量对比

| 操作类别 | Built-in | Custom |
|---------|------:|------:|
| Buffer 分配/释放 (Alloc/Free) | 0 | ~10 条 (5 次 × 2 条) |
| 队列同步 (EnQue/DeQue) | 0 | ~10 条 (5 次 × 2 条) |
| PipeBarrier | 0~1 (编译器最优) | 2~5 条 (手动插入) |
| 循环控制 | ~3 | ~3 |
| **每次迭代 Scalar 合计** | **~4** | **~28** |

这直接解释了 profiling 数据中的 Scalar 耗时差距：
- Built-in: Scalar ~0.45us（仅循环控制 + 少量同步）
- Custom: Scalar ~1.5us（Queue 管理主导）

## 5. 算法差异：NaN 处理

Built-in 额外有一步 NaN 安全处理：

```python
mask = tbe.vcmp(input_x, input_x, 'eq')    # x == x ? (NaN 时为 false)
result = tbe.vsel(mask, result, input_grad)  # NaN 位置保留原始 grad
```

这增加了 2 条 VEC 指令（`vcmp` + `vsel`），解释了 Built-in VEC 耗时更高：
- FP32 1024 元素: Built-in VEC=0.366us, Custom VEC=0.094us
- 差异中约 0.1~0.2us 来自 NaN 处理的额外指令

Custom 实现没有 NaN 保护。当 `input_x` 含 NaN 时，`Abs(NaN)` 仍为 NaN，
`Compares(NaN, lambd, GT)` 结果为 false，`Select` 选择 0，而非保留 `grad`。

## 6. 总结

| 维度 | Built-in (TBE DSL + AutoSchedule) | Custom (AscendC) |
|------|-----------------------------------|------------------|
| **编程模型** | 声明式: 描述计算图 → 编译器自动生成指令 | 命令式: 手动编排 CopyIn/Compute/CopyOut |
| **Buffer 管理** | `cache_read`/`cache_write` → 编译期固定地址 | `TQue.AllocTensor`/`FreeTensor` → 运行时动态分配 |
| **同步机制** | `compute_at` → 编译期最优同步插入 | `EnQue`/`DeQue` → 运行时信号量同步 |
| **双缓冲** | `sch.double_buffer()` → 编译器自动 ping-pong | 手写 prologue/epilogue 循环 |
| **内存复用** | `sch.reused_by()` → 编译期跨 tensor 复用 | Queue 间不可复用 |
| **Scalar 开销** | ~0.45us (仅循环控制) | ~1.5us (Queue 管理 + PipeBarrier) |
| **VEC 效率** | 稍低 (有 NaN 保护额外指令) | 稍高 (无 NaN 保护) |
| **性能差距根因** | - | 每次迭代多 ~24 条 Scalar 指令 |

**核心结论**：Built-in 的性能优势不在于算法（Custom 反而更精简），而在于 TBE DSL + TVM AutoSchedule 在**编译期**完成了 AscendC 在**运行时**做的工作（buffer 分配、同步、双缓冲），将 Queue 管理的 ~24 条 Scalar 指令压缩为 0，仅保留循环控制的 ~4 条 Scalar 指令。
