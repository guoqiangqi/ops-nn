# Regbase 核心数据类型

所有类型位于 `namespace AscendC { namespace Reg { ... } }` 中。

## RegTensor<T> — 向量寄存器

定义在 `kernel_reg_compute_struct_intf.h`：

```cpp
template <typename T, const RegTrait& regTrait = RegTraitNumOne>
struct RegTensor {
    using ActualT = T;
    static constexpr int REG_NUM = trait.REG_NUM;
    using RegType = typename TypeGet<T>::T;
    RegType reg[trait.REG_NUM];             // 硬件寄存器数组

    operator RegType& () { return reg[0]; } // 单寄存器的隐式转换
};
```

### 类型映射（TypeGet<T>）

| C++ 类型 | 硬件向量类型 |
|----------|------------|
| `float` | `vector_f32` |
| `half` | `vector_f16` |
| `int32_t` | `vector_s32` |
| `uint32_t` | `vector_u32` |
| `int16_t` | `vector_s16` |
| `uint16_t` | `vector_u16` |
| `int8_t` | `vector_s8` |
| `uint8_t` | `vector_u8` |
| `int64_t` | `vector_s64` |
| `uint64_t` | `vector_u64` |
| `bfloat16_t` | `vector_bf16` |
| `fp8_e4m3fn_t` | `vector_f8e4m3` |
| `fp8_e5m2_t` | `vector_f8e5m2` |
| `fp4x2_e2m1_t` | `vector_f4e2m1x2` |
| `fp4x2_e1m2_t` | `vector_f4e1m2x2` |

### 1 或 2 寄存器模式

- `RegTraitNumOne`：1 个寄存器（默认）
- `RegTraitNumTwo`：2 个寄存器（用于宽乘法 `Mull` 等产生双倍宽度结果的操作）

## MaskReg — 谓词/掩码寄存器

```cpp
using MaskReg = vector_bool;
```

掩码寄存器控制哪些向量 lane 参与计算。**每个 Regbase 操作都是谓词化的**。关键用途：
- 处理**尾部元素**（数据量不是向量长度整数倍时）
- **条件计算**（通过 `Compare` + `Select`）
- Squeeze/Unsqueeze 操作，收集有效元素

## AddrReg — 地址寄存器

```cpp
using AddrReg = vector_address;
```

表示向量地址，用于 Gather/Scatter 和间接寻址。通过 `CreateAddrReg` 创建，最多支持 4 对 index/stride。

```cpp
CreateAddrReg<T>(index0, stride0, index1, stride1, ...);
```

## UnalignReg — 非对齐访问句柄

```cpp
using UnalignRegForLoad = vector_align;
using UnalignRegForStore = vector_align;
using UnalignReg = vector_align;
```

用于非对齐 Load/Store API（`LoadUnAlignPre`、`LoadUnAlign`、`StoreUnAlign`），处理未对齐到向量宽度边界的 UB 数据。
