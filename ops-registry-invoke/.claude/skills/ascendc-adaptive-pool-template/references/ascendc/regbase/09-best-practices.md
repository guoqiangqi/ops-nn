# Regbase 最佳实践

## 1. VF 循环优化

优化 VF 函数内的循环结构、成员变量访问、指令分布和地址管理。

## 2. VF 双发射（Dual Instruction Issue）

将 VF 循环拆分以打破数据依赖，允许硬件同时发射两条独立指令流。

```cpp
// 示例：在一个循环中计算，在另一个循环中对结果做额外处理
// 循环 1: 独立计算
for (...) {
    AscendC::Reg::LoadAlign(xReg, xAddr + i * oneRepeatSize);
    AscendC::Reg::Mul(yReg, xReg, xReg, mask);
    AscendC::Reg::StoreAlign(yAddr + i * oneRepeatSize, yReg, mask);
}
// 循环 2: 对结果处理（打破与循环 1 的依赖）
for (...) {
    AscendC::Reg::LoadAlign(yReg, yAddr + i * oneRepeatSize);
    AscendC::Reg::Exp(yReg, yReg, mask);
    AscendC::Reg::StoreAlign(yAddr + i * oneRepeatSize, yReg, mask);
}
```

## 3. 连续非对齐访问

使用 `LoadUnAlign` / `StoreUnAlign` 接口高效处理未与向量宽度对齐的数据：

```cpp
AscendC::Reg::UnalignRegForLoad ureg;
AscendC::Reg::LoadUnAlignPre(ureg, srcAddr);
AscendC::Reg::LoadUnAlign(dstReg, ureg, srcAddr);
```

## 4. VF 融合优化（最重要的优化）

在单个 `__simd_vf__` 函数中链接多个寄存器操作，最大化指令融合——这是 Regbase 方式的核心优势。

**整个链条被 VF 融合**：编译器看到 `__simd_vf__` 内所有操作并融合它们，消除不必要到 UB 的读写。

## 5. Membase vs Regbase 选择原则

| 场景 | 推荐 |
|------|------|
| 简单、可维护的 kernel 代码 | Membase（基础 API） |
| 张量操作开销可接受 | Membase |
| 需要 TQue 内置双缓冲 | Membase |
| 向量操作不是瓶颈 | Membase |
| 需要极致 SIMD 性能（VF 指令融合） | Regbase（微 API） |
| 逐元素操作链可融合在寄存器中 | Regbase |
| 愿意手动管理原始 UB 指针 | Regbase |
| 理解硬件流水线和屏障语义 | Regbase |

## 6. 关键枚举与结构体

| 枚举 / 结构体 | 值 / 字段 | 用途 |
|-------------|---------|------|
| `MaskMergeMode` | `MERGING`, `ZEROING` | 掩码对输出的影响方式 |
| `RegLayout` | `UNKNOWN`, `ZERO`, `ONE`, `TWO`, `THREE` | 类型转换的寄存器布局 |
| `SatMode` | `NO_SAT`, `SAT` | 算术饱和模式 |
| `IndexOrder` | `INCREASE_ORDER`, `DECREASE_ORDER` | Arange 索引生成顺序 |
| `HighLowPart` | `LOWEST`, `HIGHEST` | 使用寄存器的哪一半 |
| `GatherMaskMode` | `NO_STORE_REG`, `STORE_REG` | Squeeze 是否存储掩码 |
| `HistogramsBinType` | `BIN0`..`BIN7` | 直方图 bin 配置 |
| `HistogramsType` | `FREQUENCY`, `ACCUMULATE` | 直方图累积模式 |
| `CastTrait` | `layoutMode`, `satMode`, `mrgMode`, `roundMode` | 完整 Cast 配置 |
| `ReduceType` | `SUM`, `MAX`, `MIN` | 归约类型 |

## 头文件包含层级

```
kernel_operator.h (顶层包含)
  └── kernel_operator_intf.h (条件包含 MICRO API)
        └── kernel_reg_compute_intf.h (主 reg_compute 包含)
              ├── kernel_reg_compute_utils.h (枚举、配置、数学算法)
              ├── kernel_reg_compute_common_intf.h (MaskReg, AddrReg, UnalignReg)
              ├── kernel_reg_compute_struct_intf.h (RegTensor<T>, RegTrait)
              ├── kernel_reg_compute_maskreg_intf.h (掩码创建、逻辑、操作)
              ├── kernel_reg_compute_membar_intf.h (内存屏障)
              ├── kernel_reg_compute_addrreg_intf.h (地址寄存器创建)
              ├── kernel_reg_compute_datacopy_intf.h (LoadAlign, StoreAlign, Gather, Scatter)
              ├── kernel_reg_compute_copy_intf.h (Move 寄存器间拷贝)
              ├── kernel_reg_compute_vec_binary_intf.h (Add, Sub, Mul, Div, Max, Min...)
              ├── kernel_reg_compute_vec_binary_scalar_intf.h (Adds, Muls, Maxs, Mins...)
              ├── kernel_reg_compute_vec_unary_intf.h (Abs, Relu, Exp, Sqrt, Ln, Log...)
              ├── kernel_reg_compute_vec_reduce_intf.h (Reduce, ReduceDataBlock, PairReduceElem)
              ├── kernel_reg_compute_vec_cmpsel_intf.h (Compare, Compares, Select)
              ├── kernel_reg_compute_vec_vconv_intf.h (Cast, Truncate)
              ├── kernel_reg_compute_vec_duplicate_intf.h (Duplicate, Interleave, DeInterleave)
              ├── kernel_reg_compute_vec_fused_intf.h (MulsCast, AbsSub, ExpSub, MulDstAdd)
              ├── kernel_reg_compute_vec_arange_intf.h (Arange)
              ├── kernel_reg_compute_vec_ternary_scalar_intf.h (Axpy)
              ├── kernel_reg_compute_gather_mask_intf.h (Squeeze, Unsqueeze, GetSpr)
              ├── kernel_reg_compute_pack_intf.h (Pack, UnPack)
              └── kernel_reg_compute_histograms_intf.h (Histograms)
```
