# 归约、比较、选择与转换

## 归约操作（kernel_reg_compute_vec_reduce_intf.h）

```cpp
// 寄存器内水平归约 → 标量
template <ReduceType type, typename T, typename U,
          MaskMergeMode mode, typename S, typename V>
void Reduce(S& dst, V srcReg, MaskReg mask);

// 数据块内归约（部分归约）
template <ReduceType type, typename T, MaskMergeMode mode, typename U>
void ReduceDataBlock(U& dstReg, U srcReg, MaskReg mask);

// 成对归约（寄存器内元素配对归约）
template <PairReduce type, typename T, MaskMergeMode mode, typename U>
void PairReduceElem(U& dstReg, U srcReg, MaskReg mask);
```

`ReduceType` 选项：`SUM`、`MAX`、`MIN`。

## 比较与选择（kernel_reg_compute_vec_cmpsel_intf.h）

```cpp
// 比较：生成掩码（dst = src0 CMP src1）
template <typename T, CMPMODE mode, typename U>
void Compare(MaskReg& dst, U& src0, U& src1, MaskReg& mask);

// 与标量比较
template <typename T, CMPMODE mode, typename U, typename S>
void Compares(MaskReg& dst, U& src, S scalar, MaskReg& mask);

// 选择：mask==1 选 src0，否则选 src1
template <typename T, typename U>
void Select(U& dst, U& src0, U& src1, MaskReg& mask);
```

`CMPMODE`：`EQ`、`NE`、`GT`、`GE`、`LT`、`LE` 等。

## 数据类型转换（kernel_reg_compute_vec_vconv_intf.h）

```cpp
// 类型转换，可配置 CastTrait（布局、饱和、舍入、掩码合并）
template <typename T, typename U, const CastTrait& trait, typename S, typename V>
void Cast(S& dstReg, V& srcReg, MaskReg& mask);

// 截断（如 f32→f16、bf16→bf16 低半部分）
template <typename T, RoundMode roundMode, MaskMergeMode mode, typename S>
void Truncate(S& dstReg, S& srcReg, MaskReg& mask);
```

`CastTrait` 结构体控制：
- `layoutMode`：寄存器布局（ZERO, ONE, TWO, THREE）
- `satMode`：饱和模式（NO_SAT, SAT）
- `mrgMode`：掩码合并模式
- `roundMode`：舍入模式

## 拷贝/移动（kernel_reg_compute_copy_intf.h）

```cpp
// 带掩码的寄存器间拷贝
template <typename T, MaskMergeMode mode, typename U>
void Move(U& dst, U& src, MaskReg mask);

// 无条件拷贝
template <typename T, typename U>
void Move(U& dst, U& src);
```

## 重复/交错操作（kernel_reg_compute_vec_duplicate_intf.h）

```cpp
// 标量广播到所有 lane
template <typename T, typename U, typename S>
void Duplicate(S& dst, U scalar);

// 带掩码广播
template <typename T, MaskMergeMode mode, typename U, typename S>
void Duplicate(S& dst, U scalar, MaskReg& mask);

// 复制源寄存器的低/高部分
template <typename T, HighLowPart pos, MaskMergeMode mode, typename S>
void Duplicate(S& dst, S& src, MaskReg& mask);

// 两个寄存器交错：(a0,b0,a1,b1,...), (a2,b2,a3,b3,...)
template <typename T, typename U>
void Interleave(U& dst0, U& dst1, U& src0, U& src1);

// 反交错：交错的逆操作
template <typename T, typename U>
void DeInterleave(U& dst0, U& dst1, U& src0, U& src1);
```

## 融合操作（kernel_reg_compute_vec_fused_intf.h）

```cpp
// Muls + Cast（融合乘标量和类型转换）
template <typename T0, typename T1, typename T2, RegLayout layout,
          typename T3, typename T4>
void MulsCast(T3& dst, T4& src, T2 scalar, MaskReg& mask);

// Abs + Sub（绝对差）
template <typename T, MaskMergeMode mode, typename U>
void AbsSub(U& dst, U& src0, U& src1, MaskReg& mask);

// Exp + Sub
template <typename T, typename U, RegLayout layout,
          MaskMergeMode mode, typename S, typename V>
void ExpSub(S& dst, V& src0, V& src1, MaskReg& mask);

// Mul + Dst + Add: dst = dst + src0 * src1
template <typename T, MaskMergeMode mode, typename U>
void MulDstAdd(U& dst, U& src0, U& src1, MaskReg& mask);
```

## 索引生成（kernel_reg_compute_vec_arange_intf.h）

```cpp
template <typename T, IndexOrder order, typename U, typename S>
void Arange(S& dst, U scalar);  // 生成 0,1,2,...,N-1 或 N-1,N-2,...,0
```

`IndexOrder`：`INCREASE_ORDER`（递增）、`DECREASE_ORDER`（递减）。

## 打包/解包（kernel_reg_compute_pack_intf.h）

```cpp
template <typename T, typename U, HighLowPart part, typename S, typename V>
void Pack(S& dst, V& src);      // 宽类型打包为窄类型
void UnPack(S& dst, V& src);    // 窄类型解包为宽类型
```

## 直方图（kernel_reg_compute_histograms_intf.h）

```cpp
template <typename T, typename U, HistogramsBinType mode,
          HistogramsType type, typename S, typename V>
void Histograms(V& dst, S& src, MaskReg& mask);
```
