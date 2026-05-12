# 向量计算操作

所有操作位于 `AscendC::Reg::` 命名空间。统一模式：`dst OP src(s)`，由 mask 谓词化。

## 二元操作（kernel_reg_compute_vec_binary_intf.h）

```cpp
template <typename T, MaskMergeMode mode, typename U>
void Add(U& dst, U& src0, U& src1, MaskReg& mask);
void Sub(U& dst, U& src0, U& src1, MaskReg& mask);
void Mul(U& dst, U& src0, U& src1, MaskReg& mask);
void Div(U& dst, U& src0, U& src1, MaskReg& mask);
void Max(U& dst, U& src0, U& src1, MaskReg& mask);
void Min(U& dst, U& src0, U& src1, MaskReg& mask);
void And(U& dst, U& src0, U& src1, MaskReg& mask);
void Or(U& dst, U& src0, U& src1, MaskReg& mask);
void Xor(U& dst, U& src0, U& src1, MaskReg& mask);
void Prelu(U& dst, U& src0, U& src1, MaskReg& mask);
void ShiftLeft(U& dst, U& src0, U& src1, MaskReg& mask);
void ShiftRight(U& dst, U& src0, U& src1, MaskReg& mask);

// 宽乘法（dst0/dst1 为双寄存器接收双倍宽度结果）
void Mull(U& dst0, U& dst1, U& src0, U& src1, MaskReg& mask);

// 融合操作
void MulAddDst(U& dst, U& src0, U& src1, MaskReg& mask);   // dst += src0*src1
void AddC(MaskReg& carry, U& dst, U& src0, U& src1,         // 带进位加法
          MaskReg& carrySrc, MaskReg& mask);
void SubC(MaskReg& carry, U& dst, U& src0, U& src1,         // 带借位减法
          MaskReg& carrySrc, MaskReg& mask);
```

## 一元操作（kernel_reg_compute_vec_unary_intf.h）

```cpp
template <typename T, MaskMergeMode mode, typename U>
void Abs(U& dst, U& src, MaskReg& mask);
void Relu(U& dst, U& src, MaskReg& mask);
void Exp(U& dst, U& src, MaskReg& mask);
void Sqrt(U& dst, U& src, MaskReg& mask);
void Ln(U& dst, U& src, MaskReg& mask);
void Log(U& dst, U& src, MaskReg& mask);
void Log2(U& dst, U& src, MaskReg& mask);
void Log10(U& dst, U& src, MaskReg& mask);
void Neg(U& dst, U& src, MaskReg& mask);
void Not(U& dst, U& src, MaskReg& mask);
```

## 数学精度配置

定义在 `kernel_reg_compute_utils.h`，可调优 `Exp`、`Ln`、`Log`、`Reciprocal`、`Div`、`Sqrt`、`Rsqrt` 的精度：

- `ExpAlgo::INTRINSIC` — 默认硬件指令
- `ExpAlgo::PRECISION_1ULP_FTZ_TRUE` — 更高精度（1 ULP 误差，Flush-to-Zero）
- `ExpAlgo::PRECISION_1ULP_FTZ_FALSE` — 更高精度，不 Flush-to-Zero

## 标量操作（kernel_reg_compute_vec_binary_scalar_intf.h）

向量与标量的逐元素操作：

```cpp
template <typename T, typename U, MaskMergeMode mode, typename S>
void Adds(S& dst, S& src, U scalar, MaskReg& mask);
void Muls(S& dst, S& src, U scalar, MaskReg& mask);
void Maxs(S& dst, S& src, U scalar, MaskReg& mask);
void Mins(S& dst, S& src, U scalar, MaskReg& mask);
void ShiftLefts(S& dst, S& src, U scalar, MaskReg& mask);
void ShiftRights(S& dst, S& src, U scalar, MaskReg& mask);
void LeakyRelu(S& dst, S& src, U scalar, MaskReg& mask);
```

## 三元标量操作（kernel_reg_compute_vec_ternary_scalar_intf.h）

```cpp
// Axpy: dst = dst * scalar + src (a*x + y)
template <typename T, typename U, MaskMergeMode mode, typename S>
void Axpy(S& dst, S& src, const U scalar, MaskReg& mask);
```
