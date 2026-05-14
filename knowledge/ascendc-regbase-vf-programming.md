---
name: ascendc-regbase-vf-programming
description: AscendC Regbase VF API reference — DataCopy, UpdateMask, DIST_UNPACK_B16, Cast, VF constraints, and common pitfalls
type: reference
---

# AscendC Regbase VF 编程

## 命名空间与核心类型

Regbase 使用 `AscendC::Reg::` 命名空间（非 `MicroAPI::`）：

| 类型 | 说明 |
|------|------|
| `AscendC::Reg::RegTensor<T>` | 向量寄存器，VL=256B。b16→128 元素，b32→64 元素 |
| `AscendC::Reg::MaskReg` | 掩码寄存器，宽度 = VL/8 |
| `__ubuf__ T*` | UB 地址指针，由 `localTensor.GetPhyAddr()` 获取 |

## Load/Store

> **API 选型**：新代码统一走 `LoadAlign` / `StoreAlign`（地址要求 32B 对齐）。地址非 block 对齐时才用 `LoadUnAlign` / `StoreUnAlign`，且需要配套 `UnalignRegFor[Load|Store]` 状态对象。**`Reg::DataCopy` 不建议使用**。

```cpp
// Load 对齐地址：UB → 寄存器（无 mask；srcAddr 必须 32B 对齐）
AscendC::Reg::LoadAlign(vReg, ubPtr + offset);

// 可带 LoadDist 模板，控制加载分布（如 DIST_UNPACK_B16 加载 VL/2 字节并解包）
AscendC::Reg::LoadAlign<T, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(vReg, ubPtr + offset);

// Store 对齐地址：寄存器 → UB（带 mask；dstAddr 必须 32B 对齐）
AscendC::Reg::StoreAlign(ubPtr + offset, vReg, maskReg);

// Load 非对齐地址：UnalignRegForLoad 状态对象配对调用
AscendC::Reg::UnalignRegForLoad uregL;
AscendC::Reg::LoadUnAlignPre(uregL, ubPtr);     // 预备
AscendC::Reg::LoadUnAlign(vReg, uregL, ubPtr);  // 实际 load

// Store 非对齐地址：UnalignRegForStore + StoreUnAlignPost 配对
AscendC::Reg::UnalignRegForStore uregS;
AscendC::Reg::StoreUnAlign(ubPtr, vReg, uregS);    // 实际 store
AscendC::Reg::StoreUnAlignPost(ubPtr, uregS);      // 收尾
```

## DIST_UNPACK_B16：b16→f32 加载

membase `AscendC::Cast()` 在 VEC_SCOPE 外预转换 b16→f32 需要额外 UB 空间。应在 VF 内部用 `DIST_UNPACK_B16` + `Reg::Cast` 完成，中间结果只存在于寄存器中。

```cpp
// DIST_UNPACK_B16 只加载 VL/2 字节（64 个 half = 128B）
// DIST_NORM   会加载 VL   字节（128 个 half = 256B）

if constexpr (kNeedCast) {
    AscendC::Reg::LoadAlign<T, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(
        tReg, tPtr + offset);
    AscendC::Reg::Cast<ComputeT, T, kCastTraitF32>(
        f32Reg, tReg, maskReg);
} else {
    AscendC::Reg::LoadAlign(f32Reg, tPtr + offset);
}
```

指针步长始终为 `kRepF32 = 64`（每轮处理 64 个 f32 元素）。

参考：`impl/basic_api/dav_l311/kernel_operator_vec_binary_impl.h:421-422`

## UpdateMask 自动递减陷阱

函数签名：
```cpp
template <typename T>
__simd_callee__ inline MaskReg UpdateMask(uint32_t& scalarValue);
```

**`scalarValue` 是引用传递，函数内部自动递减 VL_T**：
```
scalarValue = (scalarValue < VL_T) ? 0 : (scalarValue - VL_T)
```

| 类型 | VL_T |
|------|------|
| float (b32) | 64 |
| half/bf16 (b16) | 128 |

```cpp
// ✅ 正确：只靠 UpdateMask 自动递减
uint32_t remaining = static_cast<uint32_t>(totalElems);
for (uint16_t i = 0; i < repeatTime; ++i) {
    maskReg = AscendC::Reg::UpdateMask<ComputeT>(remaining);
    // remaining 已自动递减，不要手动 -= kRepF32
}

// ❌ 错误：手动 + 自动 = 每轮减 2×VL_T
for (...) {
    maskReg = UpdateMask(remaining);
    remaining -= kRepF32;  // Bug!
}
```

参考：`docs/api/context/MaskReg.md`

## MaskMergeMode

| 模式 | 说明 |
|------|------|
| `ZEROING` | mask 外元素置零 |
| `MERGING` | mask 外元素保持原值 |

## CastTrait

```cpp
static constexpr AscendC::Reg::CastTrait kCastTraitF32 = {
    AscendC::Reg::RegLayout::ZERO,
    AscendC::Reg::SatMode::UNKNOWN,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::Reg::RoundMode::CAST_NONE
};
```

## 计算操作速查

```cpp
// Binary: dst = src0 op src1
AscendC::Reg::Add/Sub/Mul/Div/Max/Min(dstReg, src0Reg, src1Reg, maskReg);
// 带 MaskMergeMode:
AscendC::Reg::Add<T, AscendC::Reg::MaskMergeMode::ZEROING>(dst, src0, src1, mask);

// Scalar: dst = src op scalar（无 Subs，用 Adds 负值代替）
AscendC::Reg::Adds/Muls(dstReg, srcReg, scalarVal, maskReg);

// Unary
AscendC::Reg::Sqrt/Abs/Exp/Ln/Neg/Relu(dstReg, srcReg, maskReg);

// Duplicate
AscendC::Reg::Duplicate(dstReg, scalarValue);

// Cast
AscendC::Reg::Cast<DstT, SrcT, castTrait>(dstReg, srcReg, maskReg);
```

## VF 函数约束

来源：`SyncBatchNormGatherStatsWithCounts_design.md` 4.3 节。

| # | 规则 |
|---|------|
| 1 | for 循环必须从 0 开始 |
| 2 | VF 内最多 4 层 for 循环 |
| 3 | 循环控制必须是 `uint16_t` |
| 4 | VF 内不支持数组 |
| 5 | VF 内禁止类成员变量（在 VF 外提取为临时变量） |
| 6 | VF 内用 `if constexpr` 代替运行时 `if else` |

规则 5 实践：
```cpp
// 在 VEC_SCOPE 外提取类成员
ComputeT eps = static_cast<ComputeT>(tilingData_->epsilon);
int32_t dimAlign = static_cast<int32_t>(aUbFactorAlign);

__VEC_SCOPE__ {
    // 使用 eps, dimAlign（局部变量，非类成员）
}
```

## 循环范式

```cpp
// VF 内标准循环：
uint16_t repeatTime = static_cast<uint16_t>(
    (static_cast<uint32_t>(totalElems) + kRepF32U - 1) / kRepF32U);
for (uint16_t i = 0; i < repeatTime; ++i) {
    int32_t offset = static_cast<int32_t>(i) * kRepF32;
    // ... operations using offset ...
}
```

`__VEC_SCOPE__` 和 `__simd_vf__` 两种写法均可。

## LocalMemBar 使用规则

```cpp
AscendC::Reg::LocalMemBar<
    AscendC::Reg::MemType::VEC_STORE,
    AscendC::Reg::MemType::VEC_LOAD>();
```

**原理**：VEC_STORE 和 VEC_LOAD 是独立硬件流水线。barrier 保证之前所有 VEC_STORE 写入的 UB 数据对后续 VEC_LOAD 可见。与 membase 的 `PipeBarrier<PIPE_V>()` 不同，它仅作用于 Vector 单元内部，不涉及 MTE 流水线。

**判定条件**：只有**跨迭代 RAW 依赖**（迭代 N 的 Store 目标地址 = 迭代 N+1 的 Load 源地址）才需要 barrier。

| 场景 | 是否需要 | 理由 |
|------|---------|------|
| 每次迭代读写**不同地址**（如 `off = i * VL`） | **不需要** | 无地址重叠 |
| 同一迭代内 load-modify-store 同一地址 | **不需要** | 单次迭代内硬件保证顺序 |
| 跨不同 buffer（如 src→dst elewise） | **不需要** | 不同 buffer 无依赖 |
| 连续迭代读写**同一地址**（如 in-place reduce） | **需要** | 存在 RAW 依赖 |
| 内层循环写，外层下次循环读同一地址 | **需要** | 跨迭代 RAW |

**常见错误**：在标准 elewise 循环（每次 `off = i * VL`）末尾加 `LocalMemBar` 是多余的——每次迭代的目标地址都不同，store 不会阻塞下轮 load。

```cpp
// ❌ 不需要 barrier：每轮 off = i * VL，地址不重叠
for (uint16_t i = 0; i < reps; ++i) {
    int32_t off = i * vlF;
    LoadAlign(acc, src + off);
    Add(acc, acc, val, mask);
    StoreAlign(dst + off, acc, mask);
    // LocalMemBar 不需要！
}

// ✅ 需要 barrier：tmp[0] 被重复读取/覆写
for (uint16_t i = 0; i < reps; ++i) {
    LoadAlign(acc, tmp);        // 读取 tmp[0]（上轮 store 写入的）
    StoreAlign(tmp, acc, mask);  // 写入 tmp[0]
    LocalMemBar<VEC_STORE, VEC_LOAD>();  // 保证下轮 load 可见
}
```

