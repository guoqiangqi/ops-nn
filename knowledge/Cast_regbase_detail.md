# `AscendC::Reg::Cast` 用法总结（regbase VF）

本文整理 regbase VF 编程中 `Cast` 的调用形式、`CastTrait` 字段含义、
**扩位 / 缩位的严格区分**，以及 b16 输入加载的配套要求。
所有结论均来自实际编译失败 → 修复的经验，错误信息附在每条规则后面，
方便对号入座。

---

## 1. 函数原型

```cpp
template <typename DstT, typename SrcT, AscendC::Reg::CastTrait Trait>
__aicore__ inline void Cast(
    AscendC::Reg::RegTensor<DstT>& dst,
    const AscendC::Reg::RegTensor<SrcT>& src,
    AscendC::Reg::MaskReg mask);
```

- 模板参数：
  - `DstT` / `SrcT`：目标 / 源 lane 类型（fp32 / fp16 / bf16 / int*）
  - `Trait`：编译期常量 `CastTrait`（4 字段，详见 §2）
- 函数参数：均为 VF 寄存器张量与 mask，必须在 `__VEC_SCOPE__` 内调用

---

## 2. `CastTrait` 4 字段

```cpp
struct CastTrait {
    Reg::RegLayout      layout;       // ZERO 即可
    Reg::SatMode        sat;          // UNKNOWN / NO_SAT / SAT
    Reg::MaskMergeMode  maskMerge;    // ZEROING / KEEP（常用 ZEROING）
    RoundMode           round;        // ⚠ 顶层命名空间，不在 Reg 下
};
```

> ⚠ **`RoundMode` 不在 `AscendC::Reg::` 命名空间下，是顶层 `AscendC::RoundMode`。**
> 其余三个字段都在 `Reg::` 下，唯独 `RoundMode` 不是。
>
> ```text
> error: no member named 'RoundMode' in namespace 'AscendC::Reg'; did you mean simply 'RoundMode'?
> ```

正确写法：

```cpp
static constexpr AscendC::Reg::CastTrait kTrait = {
    AscendC::Reg::RegLayout::ZERO,
    AscendC::Reg::SatMode::UNKNOWN,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_NONE,        // ← 顶层
};
```

---

## 3. 扩位 vs 缩位：**必须用不同的 CastTrait**

CANN 自带的参考写法（`asc/impl/adv_api/detail/common/common.h`）就把两个方向拆成两份：

```cpp
constexpr Reg::CastTrait castTraitB16ToB32 = {
    Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
    Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
constexpr Reg::CastTrait castTraitB32ToB16 = {
    Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT,
    Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
```

### 3.1 b16 → fp32（扩位，安全）

无精度损失，硬件不需要 round / sat 配置：

| 字段 | 值 |
|------|----|
| `sat` | `UNKNOWN`（不用） |
| `round` | `CAST_NONE`（不用） |

### 3.2 fp32 → b16 (fp16/bf16)（缩位，严格）

精度可能丢失 + 可能上溢，硬件强制要求两个字段：

| 字段 | 合法值 |
|------|--------|
| `sat` | `NO_SAT` 或 `SAT` — ❌ `UNKNOWN` |
| `round` | `CAST_RINT/ROUND/FLOOR/CEIL/TRUNC` 之一（对应 R/A/F/C/Z）— ❌ `CAST_NONE` |

#### 失败示例 & 错误信息

```text
# sat = UNKNOWN：
error: static assertion failed ... 'std::is_same<...RS_DISABLE_VALUE>>::value
       || ...RS_ENABLE_VALUE>>::value':
  The 5th argument of this vcvt (f322f16) can only be: RS_DISABLE, RS_ENABLE

# round = CAST_NONE（fp32 → bf16 路径，bf16 比 fp16 更严）：
error: static assertion failed ... '!(SupportEnum<...RoundMode::CAST_NONE>())':
  roundMode can't be CAST_NONE when float to bfloat16_t!

# round = CAST_NONE（fp32 → fp16）：
error: ... 'std::is_same<...ROUND::H>, ROUND::R/A/F/C/Z>::value':
  The 4th argument of this vcvt (f322bf16) can only be: ROUND_R, ROUND_A, ROUND_F, ROUND_C, ROUND_Z
```

> ⚠ **bf16 的限制比 fp16 更严格**：fp16 还允许在某些硬件支持的"近似 round 模式"
> 下编译过，但 bf16 必须显式 round。所以最安全的做法是统一用 `CAST_RINT`。

### 3.3 推荐模板（直接拷贝即可）

```cpp
// 扩位
static constexpr AscendC::Reg::CastTrait kCastTraitB16ToF32 = {
    AscendC::Reg::RegLayout::ZERO,
    AscendC::Reg::SatMode::UNKNOWN,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_NONE};

// 缩位（fp32 → fp16 / bf16 统一）
static constexpr AscendC::Reg::CastTrait kCastTraitF32ToB16 = {
    AscendC::Reg::RegLayout::ZERO,
    AscendC::Reg::SatMode::NO_SAT,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT};
```

---

## 4. b16 输入加载：必须用 `DIST_UNPACK_B16`

`Cast<float, half/bf16>` 的源 `RegTensor<half/bf16>` 必须先用
**`LoadDist::DIST_UNPACK_B16`** 模式从 UB 加载进来——这是 b16 在 VF 寄存器里的
"分布到 32-bit lane"的载入方式。fp32 不需要 dist。

```cpp
AscendC::Reg::RegTensor<D_T>   srcReg;   // D_T = half/bf16
AscendC::Reg::RegTensor<float> f32Reg;

if constexpr (!std::is_same_v<D_T, float>) {
    AscendC::Reg::DataCopy<D_T, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(
        srcReg, ubAddr + offset);
    AscendC::Reg::Cast<float, D_T, kCastTraitB16ToF32>(f32Reg, srcReg, mask);
} else {
    // fp32：直接以 fp32* 读，不走 Cast
    AscendC::Reg::DataCopy(f32Reg, reinterpret_cast<__ubuf__ float*>(ubAddr) + offset);
}
```

写出 b16 **必须用 `StoreDist::DIST_PACK_B32`**——这是 `LoadDist::DIST_UNPACK_B16` 的对称配对：

```cpp
AscendC::Reg::Cast<D_T, float, kCastTraitF32ToB16>(dstReg, f32Reg, mask);
AscendC::Reg::DataCopy<D_T, AscendC::Reg::StoreDist::DIST_PACK_B32>(
    ubAddr + offset, dstReg, mask);
```

**为什么必须 PACK_B32**：`Cast<b16, float, RegLayout::ZERO>` 在硬件 `Part::ZERO` 模式下，把 64 个 b16 结果放在每个 fp32 lane 的低 16 位（即 b16 寄存器视图下的偶数 lane 0/2/4/.../126，奇数 lane 是 0）。这跟 `DIST_UNPACK_B16` load 完后的寄存器布局完全对称。

- ✅ 用 `StoreDist::DIST_PACK_B32`：从 fp32-slot 的低 16 位提取 b16，打包成 dense b16 写到 UB → UB 上得到密集排列的 64 个 b16 元素
- ❌ 用 `StoreDist::DIST_NORM`（默认）：把寄存器当成 dense 128-lane b16 读，把"奇数 lane 的 0"也写到 UB —— UB 上变成 `[valid_0, 0, valid_1, 0, valid_2, 0, ...]`，下游按 dense 读取时只有 output[0] = valid_0 正确，其他全错（典型现象："只有第一个元素对"）。

参考实现：`asc/impl/adv_api/detail/activation/swiglu/swiglu_3510_impl.h:61-64`、`asc/impl/adv_api/detail/quantization/antiquant/ascend_antiquant_l300_impl.h:75,689`。

---

## 5. 调用模板（完整循环范式）

```cpp
__VEC_SCOPE__ {
    AscendC::Reg::RegTensor<float> f32Reg;
    AscendC::Reg::RegTensor<D_T>   b16Reg;
    AscendC::Reg::MaskReg          mask;

    uint32_t remaining = totalElems;
    uint16_t repeat = (totalElems + VL_F32 - 1) / VL_F32;
    for (uint16_t i = 0; i < repeat; ++i) {
        int32_t off = i * VL_F32;
        mask = AscendC::Reg::UpdateMask<float>(remaining);  // 自动递减

        // 1) 加载
        if constexpr (NeedCast<D_T>()) {
            AscendC::Reg::DataCopy<D_T, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(
                b16Reg, srcUb + off);
            AscendC::Reg::Cast<float, D_T, kCastTraitB16ToF32>(f32Reg, b16Reg, mask);
        } else {
            AscendC::Reg::DataCopy(f32Reg, reinterpret_cast<__ubuf__ float*>(srcUb) + off);
        }

        // 2) 计算（fp32）
        AscendC::Reg::Mul(f32Reg, f32Reg, f32Reg, mask);

        // 3) 写出
        if constexpr (NeedCast<D_T>()) {
            AscendC::Reg::Cast<D_T, float, kCastTraitF32ToB16>(b16Reg, f32Reg, mask);
            AscendC::Reg::DataCopy<D_T, AscendC::Reg::StoreDist::DIST_PACK_B32>(
                dstUb + off, b16Reg, mask);
        } else {
            AscendC::Reg::DataCopy(reinterpret_cast<__ubuf__ float*>(dstUb) + off,
                                   f32Reg, mask);
        }
    }
}
```

`NeedCast<D_T>()` 用 `constexpr` 判断：

```cpp
template <typename D_T>
__aicore__ inline constexpr bool NeedCast() {
    return !AscendC::IsSameType<D_T, float>::value;
}
```

---

## 6. 常见踩坑清单

| # | 现象 | 根因 | 修复 |
|---|------|------|------|
| 1 | `no member named 'RoundMode' in namespace 'AscendC::Reg'` | 写成 `Reg::RoundMode::...` | 改成顶层 `AscendC::RoundMode::...` |
| 2 | `vcvt (f322f16) can only be: RS_DISABLE, RS_ENABLE` | `SatMode::UNKNOWN` 用在缩位 | 缩位 trait 改 `NO_SAT` |
| 3 | `roundMode can't be CAST_NONE when float to bfloat16_t` | `CAST_NONE` 用在 fp32→bf16 | 改 `CAST_RINT` |
| 4 | `vcvt (f322bf16) can only be: ROUND_R/A/F/C/Z` | 同上（fp16 路径也会触发） | 改 `CAST_RINT` |
| 5 | 同一份 trait 用于两个方向 → 必有一边违规 | 扩位与缩位需求矛盾 | **必须拆成两份 constexpr trait** |
| 6 | b16 加载报 lane 不匹配 | 漏了 `DIST_UNPACK_B16` | b16 加载加 `LoadDist::DIST_UNPACK_B16` |
| 7 | fp32 D_T 路径多走一次 Cast | 没走 `if constexpr` 分支 | fp32 直接 `reinterpret_cast<__ubuf__ float*>` + `DataCopy` |
| 8 | **b16 输出 only-first-element-correct**：output[0] 正确，output[1..] 全错（往往是 0 或错位的下一个 valid 值） | b16 写出漏 `StoreDist::DIST_PACK_B32`，默认 DIST_NORM 把寄存器当成 dense 128-lane b16 读，把 fp32-slot 的奇数 lane "0" 混入 UB | b16 写出加 `StoreDist::DIST_PACK_B32`，与 `LoadDist::DIST_UNPACK_B16` 对称 |

---

## 7. 与 `AscendC::Cast`（非 regbase 版本）的对比

| | regbase `Reg::Cast` | 普通 `AscendC::Cast` |
|---|---|---|
| 调用作用域 | 必须在 `__VEC_SCOPE__` 内 | 任意 V pipe 位置 |
| 数据载体 | `RegTensor<T>`（寄存器） | `LocalTensor<T>`（UB） |
| Round 模式 | 通过 `CastTrait` 模板参数 | 函数参数 `RoundMode mode` |
| Sat 模式 | 通过 `CastTrait` 模板参数 | 隐式（部分 API） |
| b16 加载 | 需要配合 `DataCopy<..., DIST_UNPACK_B16>` | API 内部处理 |

regbase 优点：寄存器级流水、链式融合；缺点：约束更严，trait 必须分方向。

---

## 8. 参考实现位置（CANN 9.0.0）

- `asc/impl/basic_api/utils/kernel_utils_mode.h:105` — `enum class RoundMode`
- `asc/impl/adv_api/detail/common/common.h:24-27` — `castTraitB16ToB32 / castTraitB32ToB16`（官方双向 trait 范本）
- `asc/impl/adv_api/detail/math/erf/erf_c310_impl.h:32-35` — 另一处双向 trait 示例
- `asc/impl/basic_api/reg_compute/.../kernel_reg_compute_vec_vconv_impl.h` — `Reg::Cast` 模板的静态断言定义（错误信息源头）

如果硬件后续放宽了某些约束（例如 fp16 允许 `CAST_NONE`），优先核对 vconv impl 头文件里的 `static_assert` 列表。
