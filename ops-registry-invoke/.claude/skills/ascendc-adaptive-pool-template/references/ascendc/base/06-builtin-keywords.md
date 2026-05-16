# 语言扩展与内置关键字

## 函数执行空间限定符（SIMD）

| 限定符 | 说明 |
|--------|------|
| `__global__` | 声明核函数，在 Device 上执行，仅能从 Host 调用 |
| `__aicore__` | 在 Device (AI Core) 上执行，可从 `__global__` 或其他 `__aicore__` 函数调用 |
| `__host__` | 在 Host 上执行（无修饰函数的默认行为） |
| `__aicpu__` | AI CPU 核函数，必须与 `__global__` 配合 |
| `__inline__` | Device 端强制内联（不同于 C++ 的 `inline` 仅作为编译器建议） |
| `__cube__` | 仅在 Cube Core 上执行（分离模式） |
| `__vector__` | 仅在 Vector Core 上执行（分离模式） |
| `__mix__(cube, vec)` | 在 Cube 和 Vector Core 上以指定比例执行 |
| `__schedmode__(mode)` | 0=normal（重叠执行），1=batch（非重叠，防止 SyncAll 死锁） |

## 地址空间限定符

| 限定符 | 物理存储 |
|--------|---------|
| `__gm__` | Global Memory（GM） |
| `__ubuf__` | Unified Buffer（Vector） |
| `__ca__` | L0A Buffer（Cube） |
| `__cb__` | L0B Buffer（Cube） |
| `__cc__` | L0C Buffer（Cube） |
| `__cbuf__` | L1 Buffer（Cube） |
| `__fbuf__` | Fixpipe Buffer |
| `__ssbuf__` | SSBuffer（核间 Scalar 通信） |

## 函数标记宏

| 宏 | 说明 |
|----|------|
| `__simd_vf__` | SIMD Vector Function 入口点（无返回值，通过 `asc_vf_call` 调用） |
| `__simd_callee__` | SIMD 被调用函数（可以有返回值） |
| `__simt_vf__` | SIMT Vector Function 入口点（混合编程用，通过 `asc_vf_call` 调用） |
| `__simt_callee__` | SIMT 被调用函数 |
| `__launch_bounds__(N)` | 编译期最大线程数提示（仅 SIMT，N=1~2048） |

## 预定义宏

- `__NPU_ARCH__`：架构版本号（1001, 2002, 2201, 3002, 3003, 3113, 3510, 5102）
- `ASCEND_IS_AIV` / `ASCEND_IS_AIC`：分离模式下的条件编译
- `ASCENDC_CUBE_ONLY`：使能纯 Cube 模式

## SIMT 专用数据类型

标量类型：`bool`, `int8_t`, `uint8_t`, `int16_t`, `uint16_t`, `int32_t`, `uint32_t`, `int64_t`, `uint64_t`, `half`, `bfloat16_t`, `float`, `float8` 系列

短向量类型（Vector X2, X3, X4）：`float2`, `float3`, `float4`, `half2`, `int2` 等。
