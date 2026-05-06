## 1.0
按照现在的代码框架，帮我完善AntiMxQuant的Kernel代码，写出尾轴的Kernel模板，先写尾轴的反量化：
要求：将调用torch_npu.dynamic_mx_quant量化得到的FP4/FP8的Tensor反量化为FP16/BF16/FP32格式。
整体代码框架可以参考/home/AntiMxQuant/ops-nn/quant/dynamic_mx_quant/op_kernel/arch35/dynamic_mx_quant_tail_axis_fp8.h，主要就是init，搬入，计算，搬出
kernel的cpp文件可以参考/home/AntiMxQuant/ops-nn/activation/leaky_relu/op_kernel/leaky_relu_apt.cpp的实现，实现tiling模板编程
1.当前的尾轴方向反量化数据切分块是1*512：
整体反量化计算分为两部分：先是开一个函数将fp8_e8m0的mxscale转为bf16再转为fp32（这里涉及到寄存器内的数据排布，你需要先理解到一个寄存器里面256字节的数据如何类型转换的，可以参考DynamicMxQuant里面的数据转换，理论上这里一个fp8_e8m0的寄存器会cast到bf16的两个寄存器，到fp32的四个寄存器，然后需要interleave交织将数据排布调整一下），方便第二步获取该结果进行反量化；第二步就是将输入数据和mxscale搬到寄存器，都转为fp32的数据类型，然后再进行相乘，做反量化计算，再cast到需要的目的数据类型。
对于输入数据类型是FP8，mxscale需要使用一个函数单开一个VF，将mxscale的fp8_e8m0的数据类型转为bf16，再转为fp32的数据类型，然后存到UB；额外再起一个函数VF，做实际的反量化计算，双搬512个FP8的数据进入两个寄存器，然后将其cast到fp32的数据类型，得到8个寄存器，再搬两次mxscale，使用DIST_E2B_B32的模式，搬入16个scale与8个寄存器进行相乘得到反量化结果，然后再将反量化的结果cast到目的数据类型，如果是B16的类型，可以采用dynamic_mx_quant_tail_axis_fp8.h里面computedata函数类似的优化方案，将B16的数据类型通过ADD再搬出到UB。
对于输入数据类型是FP8，mxscale需要使用一个函数单开一个VF，将mxscale的fp8_e8m0的数据类型转为bf16，然后存到UB；额外再起一个函数VF，做实际的反量化计算，单搬512个FP4的数据进入一个寄存器，然后将其cast到BF16的数据类型，得到4个寄存器，再搬两次mxscale，使用DIST_E2B_B16的模式，得到两个寄存器，搬入16个scale与4个寄存器进行相乘得到反量化结果，然后再将反量化的结果cast到目的数据类型
初步是这样的思路，你先执行，有不理解或者不确定的我们再讨论，我再把我的思路和你讲

kernel的.cpp文件没有按照实际的模板编程来做，你这里需要理解tiling的模板编程是怎么做的，同时kernel的模板编程需要相对应，可以参考/home/AntiMxQuant/ops-nn/activation/leaky_relu/op_kernel/leaky_relu_apt.cpp的实现

---

## 2.0 ComputeScale & ComputeData 数据顺序修复

### 问题背景

使用 `Reg::Cast` 的 multi-layout 特性（`_0=ZERO`, `_1=ONE`）时，数据会被拆分为偶数索引/奇数索引两部分存入不同寄存器。如果不通过 `Reg::Interleave` 恢复顺序，后续 `DIST_E2B_B32/B16` 广播会匹配到错误的 scale，导致反量化结果错乱。

### 修改1：ComputeScale FP8 path（FP8_E8M0 → BF16 → FP32）

**文件**: `op_kernel/arch35/anti_mx_quant_tail_axis.h`

在 BF16 Cast 后插入 `Interleave` 恢复 BF16 顺序；在 FP32 Cast 后再插入 `Interleave` 恢复 FP32 顺序：

```cpp
// Step 1: 256 FP8_E8M0 -> 2 BF16 registers (ZERO/ONE layout)
Reg::Cast<bfloat16_t, uint8_t, castTraitFp8E8M0ToBf16_0>(vdScaleBf16_0, vdScale, maskAll);
Reg::Cast<bfloat16_t, uint8_t, castTraitFp8E8M0ToBf16_1>(vdScaleBf16_1, vdScale, maskAll);

// Step 2: Interleave恢复BF16顺序
Reg::Interleave(vdScaleBf16_0, vdScaleBf16_1, vdScaleBf16_0, vdScaleBf16_1);

// Step 3: BF16 -> FP32 (each 128-bf16 -> 2x64-fp32)
Reg::Cast<float, bfloat16_t, castTraitBf16ToFp32_0>(vdScaleFp32_0_0, vdScaleBf16_0, maskAll);
Reg::Cast<float, bfloat16_t, castTraitBf16ToFp32_1>(vdScaleFp32_0_1, vdScaleBf16_0, maskAll);
Reg::Cast<float, bfloat16_t, castTraitBf16ToFp32_0>(vdScaleFp32_1_0, vdScaleBf16_1, maskAll);
Reg::Cast<float, bfloat16_t, castTraitBf16ToFp32_1>(vdScaleFp32_1_1, vdScaleBf16_1, maskAll);

// Step 4: Interleave恢复FP32顺序
Reg::Interleave(vdScaleFp32_0_0, vdScaleFp32_0_1, vdScaleFp32_0_0, vdScaleFp32_0_1);
Reg::Interleave(vdScaleFp32_1_0, vdScaleFp32_1_1, vdScaleFp32_1_0, vdScaleFp32_1_1);
```

### 修改2：ComputeScale FP4 path（FP8_E8M0 → BF16）

BF16 Cast 后插入一次 `Interleave`：

```cpp
Reg::Cast<bfloat16_t, uint8_t, castTraitFp8E8M0ToBf16_0>(vdScaleBf16_0, vdScale, maskAll);
Reg::Cast<bfloat16_t, uint8_t, castTraitFp8E8M0ToBf16_1>(vdScaleBf16_1, vdScale, maskAll);
Reg::Interleave(vdScaleBf16_0, vdScaleBf16_1, vdScaleBf16_0, vdScaleBf16_1);
```

### 修改3：ComputeData FP8 path（两级 Interleave 恢复 FP32 顺序）

FP8→FP32 的 4-layout Cast（ZERO/ONE/TWO/THREE）将 256 个 FP8 拆分到 4 个 FP32 寄存器中。仅做一次 `uint32` 粒度的 Interleave 只能把 (0,1) 和 (2,3) 分别合并，得到 `0101…01;2323…23` 的排布，仍不是完全顺序。需要再做一次 `uint64` 粒度的 Interleave，把 (01) 对与 (23) 对合并，才能得到 `01230123…` 的完全顺序。

**第一级 Interleave（uint32 / float 粒度）**：将 layout 对 (0,1) 和 (2,3) 分别合并

```cpp
Reg::Interleave(vdFp32_0_0, vdFp32_0_1, vdFp32_0_0, vdFp32_0_1);  // -> _0_0 含 01 对
Reg::Interleave(vdFp32_0_2, vdFp32_0_3, vdFp32_0_2, vdFp32_0_3);  // -> _0_2 含 23 对
Reg::Interleave(vdFp32_1_0, vdFp32_1_1, vdFp32_1_0, vdFp32_1_1);  // -> _1_0 含 01 对
Reg::Interleave(vdFp32_1_2, vdFp32_1_3, vdFp32_1_2, vdFp32_1_3);  // -> _1_2 含 23 对
```

**第二级 Interleave（uint64 粒度）**：把 01 对与 23 对合并成 0123… 顺序

```cpp
Reg::Interleave((Reg::RegTensor<uint64_t>&)vdFp32_0_0, (Reg::RegTensor<uint64_t>&)vdFp32_0_2,
                (Reg::RegTensor<uint64_t>&)vdFp32_0_0, (Reg::RegTensor<uint64_t>&)vdFp32_0_2);
Reg::Interleave((Reg::RegTensor<uint64_t>&)vdFp32_0_1, (Reg::RegTensor<uint64_t>&)vdFp32_0_3,
                (Reg::RegTensor<uint64_t>&)vdFp32_0_1, (Reg::RegTensor<uint64_t>&)vdFp32_0_3);
Reg::Interleave((Reg::RegTensor<uint64_t>&)vdFp32_1_0, (Reg::RegTensor<uint64_t>&)vdFp32_1_2,
                (Reg::RegTensor<uint64_t>&)vdFp32_1_0, (Reg::RegTensor<uint64_t>&)vdFp32_1_2);
Reg::Interleave((Reg::RegTensor<uint64_t>&)vdFp32_1_1, (Reg::RegTensor<uint64_t>&)vdFp32_1_3,
                (Reg::RegTensor<uint64_t>&)vdFp32_1_1, (Reg::RegTensor<uint64_t>&)vdFp32_1_3);
```

**两级 Interleave 后各寄存器数据分布**：

| 寄存器 | 数据范围（float 索引） |
|--------|----------------------|
| vdFp32_0_0 | 0 .. 63 |
| vdFp32_0_2 | 64 .. 127 |
| vdFp32_0_1 | 128 .. 191 |
| vdFp32_0_3 | 192 .. 255 |
| vdFp32_1_0 | 256 .. 319 |
| vdFp32_1_2 | 320 .. 383 |
| vdFp32_1_1 | 384 .. 447 |
| vdFp32_1_3 | 448 .. 511 |

因此 **Store 顺序** 相应调整为：
`_0_0 → _0_2 → _0_1 → _0_3 → _1_0 → _1_2 → _1_1 → _1_3`

### 修改4：BF16/FP16 输出改用 multi-layout Cast + Add 合并

去掉原 `Pack + Add`（Pack 只取低半部分，会丢失数据），改用 `ZERO Cast + ONE Cast + Add`：

```cpp
// BF16 输出示例（FP16同理，trait换为 castTraitFp32ToFp16_0/_1）
Reg::Cast<bfloat16_t, float, castTraitFp32ToBf16_0>(vdBf16_z, vdFp32_0_0, maskAll);
Reg::Cast<bfloat16_t, float, castTraitFp32ToBf16_1>(vdBf16_o, vdFp32_0_0, maskAll);
Reg::Add(vdBf16_z, vdBf16_z, vdBf16_o, maskAll);
Reg::StoreAlign<bfloat16_t, ..., DIST_NORM_B16>(yLocalAddr, vdBf16_z, vfLen16, maskAll);
```

### 修改5：FP4 path ComputeData 补充完整 interleave+shift 逻辑

目标路径原 FP4 ComputeData 存在严重 bug（vdBf16_1/2/3 未初始化即被 Mul）。重写为完整逻辑：

```cpp
// 循环内：
Reg::LoadAlign<uint8_t>(vdFp4U8, xU8Addr, vfLen8);
Reg::Interleave(vdInter0, vdInter1, vdZero, vdFp4U8);
Reg::Cast<bfloat16_t, uint16_t, castTraitFp4ToBf16>(vdLow0, (uint16_t&)vdInter0, maskBf16);
Reg::Cast<bfloat16_t, uint16_t, castTraitFp4ToBf16>(vdLow1, (uint16_t&)vdInter1, maskBf16);
Reg::ShiftRights((uint16_t&)vdInter0, (uint16_t&)vdInter0, 4, maskAll16);
Reg::ShiftRights((uint16_t&)vdInter1, (uint16_t&)vdInter1, 4, maskAll16);
Reg::Cast<bfloat16_t, uint16_t, castTraitFp4ToBf16>(vdHigh0, (uint16_t&)vdInter0, maskBf16);
Reg::Cast<bfloat16_t, uint16_t, castTraitFp4ToBf16>(vdHigh1, (uint16_t&)vdInter1, maskBf16);
Reg::Interleave(vdMerged0, vdMerged1, vdLow0, vdHigh0);
Reg::Interleave(vdMerged2, vdMerged3, vdLow1, vdHigh1);
// Load scale + Mul + Output
```

### 新增 Cast Trait（common.h）

新增 multi-layout traits：
- `castTraitFp8E8M0ToBf16_0` (ZERO), `_1` (ONE)
- `castTraitBf16ToFp32_0` (ZERO), `_1` (ONE)
- `castTraitFp32ToBf16_0` (ZERO), `_1` (ONE)
- `castTraitFp32ToFp16_0` (ZERO), `_1` (ONE)

保留原单 layout traits 供 FP4 path BF16→FP16 使用。
