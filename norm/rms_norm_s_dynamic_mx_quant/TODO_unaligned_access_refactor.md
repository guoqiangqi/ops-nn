# TODO：`ComputeNorm` 非对齐 vector 访问重构

## 背景

`rms_norm_s_dynamic_mx_quant` 在 unaligned shape（例如 `[1, 3, 33]`）下，仿真器（`--1982model` ESL）会报 **31 条独立 `check_addr_aligned` assertion**（`rvec_dec.cc:1086`，ISA: `RV_VLD`/`RV_VST`/`RV_VLDI`）。

**精度目前 PASS**（主要 bug 已在 POSTMORTEM_scale_all_zero.md 记录并修复）。剩余的 31 条非对齐访问是硬件 spec 违反，当前在特定 shape + 硬件行为凑巧下精度没被破坏，但属于**潜在 bug**：

- 换 SoC 代际 / 微码版本，硬件对非对齐 vector load/store 的行为可能变化
- 某些尾轴组合下可能触发与 Bug #2 类似的"硬件把写 mask 回对齐地址、覆盖相邻有效数据"路径
- spec 层面属于 undefined behavior，长期不修是定时炸弹

## 仿真器 assertion 信号

典型一条：
```
[ERROR] rvec_dec.cc:1082 check_addr_aligned 
    ISA: RV_VLD, PC: 0x9004b30c1c 
    Address 0x00000030 is not aligned to 32 bytes
```

跑 ti=13 `fp16_fp16_e4m3_ocp_unalign` (shape `[1,3,33]`) 触发分布（按 PC 聚合）：

| PC | ISA | 地址（UB offset） | 出现次数 |
|---|---|---|---|
| 0x9004b30c1c | RV_VLD | 0x30, 0x90, 0xF0 | 3 |
| 0x9004b30d18 | RV_VLD | 0x270 (×3) | 3 |
| 0x9004b30c3c | RV_VST | 0x424, 0x4A8 | 2 |
| 0x9004b30c40 | RV_VST | 0x484, 0x508 | 2 |
| 0x9004b30c4c | RV_VLD | 0x424, 0x4A8 | 2 |
| 0x9004b30c50 | RV_VLD | 0x484, 0x508 | 2 |
| 0x9004b30c5c | RV_VST | 0x424, 0x4A8 | 2 |
| 0x9004b30cd0 | RV_VLDI | 0x424, 0x4A8 | 2 |
| 0x9004b30d38 | RV_VST | 0x424, 0x4A8 | 2 |
| 0x9004b30d3c | RV_VST | 0x484, 0x508 | 2 |
| 0x9004b30f0c | RV_VLD | 0x424, 0x4A8 | 2 |
| 0x9004b30f10 | RV_VLD | 0x484, 0x508 | 2 |
| 0x9004b30f28 | RV_VST | 0x424, 0x4A8 | 2 |
| 0x9004b30f2c | RV_VST | 0x484, 0x508 | 2 |
| 0x9004b31118 | RV_VST | 0x1E6 | 1 |

地址规律：
- **Group 低地址** (`0x30, 0x90, 0xF0`, stride 96 = `headDimAligned * sizeof(fp16)`)：在 `xLocal` 上做 `subRow * 96 + 48` 访问。48 = `halfDim * sizeof(fp16) = 24 * 2`，48 mod 32 = 16 非对齐
- **Group 高地址** (`0x424, 0x484, 0x4A8, 0x508`)：在 `normedFp32Buf` 上。stride `0x4A8 - 0x424 = 0x84 = 132` 字节 = `headDim * sizeof(fp32) = 33 * 4`。132 mod 32 = 4 非对齐。`0x484 - 0x424 = 0x60 = 96` 字节 = `halfDim * sizeof(fp32) = 24 * 4`，fp32 下 96 本身是 32 的倍数（OK），但叠加上 sub-row 132 stride 的累积偏移后整体非对齐

## 三类根因（均在 ComputeNorm 内）

### 类型 A：`xLocal` 上的 `halfDim` 索引非对齐

源码：`rms_norm_s_dynamic_mx_quant_full_load.h` 约 line 363, 372-373, 534-537

```cpp
uint32_t halfDim = hdAligned / 2;   // hdAligned=48 → halfDim=24
...
__local_mem__ DX* srcA1 = xAddr + xSubRowOffset;
__local_mem__ DX* srcA2 = xAddr + xSubRowOffset + halfDim;   // ← 非对齐
```

- `xAddr` 基址 32B 对齐 ✓
- `xSubRowOffset = subRow * headDimAligned = subRow * 48`（96 字节 stride）✓
- `halfDim = 24` 个 fp16 = 48 字节 → **48 mod 32 = 16，非对齐** ❌

**对齐条件**：`halfDim * sizeof(DX)` 必须是 32 的倍数。即：
- bf16/fp16：`halfDim` 必须是 16 的倍数 → `headDimAligned` 必须是 32 的倍数 → `headDim * sizeof(DX)` 必须是 64 的倍数
- fp32：`halfDim` 必须是 8 的倍数 → `headDimAligned` 必须是 16 的倍数 → `headDim * sizeof(DX)` 必须是 64 的倍数

当前 `headDimAligned = CeilAlign(headDim * xElemSize, 32) / xElemSize`，**只保证 32 字节对齐而不是 64 字节对齐**。所以当 `headDim * xElemSize` mod 64 != 0（例如 `33 * 2 = 66`，`66 mod 64 = 2`）时 `halfDim` 路径就会非对齐。

### 类型 B：`normedFp32Buf` 的 sub-row stride = tight `headDim`

源码：`rms_norm_s_dynamic_mx_quant_full_load.h` 约 line 369, 399-400, 407-410, 420-424, 478-479, 495-505, 520-527

```cpp
uint64_t normedSubRowOffset = subRow * headDim;    // ← tight stride
...
DataCopy(normedAddr + normedSubRowOffset + i * VL_FP32, sqReg1, maskReg);
DataCopy(normedAddr + normedSubRowOffset + halfDim + i * VL_FP32, sqReg2, maskReg);
```

- `normedFp32Buf` 每 sub-row stride = `headDim * sizeof(fp32) = 33 * 4 = 132` 字节
- 132 mod 32 = 4 → **sub_row 1/2 起点非对齐** ❌

**对齐条件**：`headDim * sizeof(fp32) = headDim * 4` 必须是 32 的倍数，即 `headDim` 必须是 8 的倍数。`headDim = 33` 不满足。

### 类型 C（1 条）：`quantDxLocal[quantRowLen]` 尾部 padding Duplicate 非对齐

源码：`rms_norm_s_dynamic_mx_quant_full_load.h` 约 line 695-707

```cpp
// ComputeNorm 末尾，把 normed DX 数据从 quantRowLen 补 0 到 quantRowFp32Aligned
if (quantRowLen % MX_BLOCK_SIZE != 0) {
    uint32_t padStart = static_cast<uint32_t>(quantRowLen);
    uint32_t padEnd = static_cast<uint32_t>(quantRowFp32Aligned);
    if (padEnd > padStart) {
        uint32_t padCount = padEnd - padStart;
        if constexpr (IsSameType<DX, float>::value) {
            LocalTensor<float> normedFp32L = normedFp32Buf.Get<float>();
            Duplicate(normedFp32L[padStart], 0.0f, padCount);
        } else {
            Duplicate(quantDxLocal[padStart], static_cast<DX>(0), padCount);  // ← 非对齐
        }
    }
}
```

对 `headDim=33, headNum=3, fp16`：
- `quantRowLen = headNum * headDim = 99` 元素
- dst 字节偏移 = `99 * sizeof(fp16) = 198` → **198 mod 32 = 6** ❌
- 对应仿真器地址：`0x1E6`（= quantDxLocal 基址 + 198）

**这是 Bug #2（已修复的 sub-row 尾部 `Duplicate` 非对齐）的同款错误**，同样的 API 误用：`Duplicate` 的 dst 指针偏移不是 32B 对齐。区别只是这个不是 per-sub-row 循环，而是**整条 tight-packed normed 行**末尾一次性补 pad。

**同样是冗余的**：这个 padding 的目的是让 `MxQuantize` 扫 `totalCountInUB = nMxBlock * MX_BLOCK_SIZE` 时尾部是 0 不影响 max exp 计算和 quant。但有两种合法做法：

1. **让 `MxQuantize` 只扫 `quantRowLen` 个有效元素 + mask 控制尾部**（跟参考算子一致，参考的 `ComputeMaxExpOCP`/`ComputeScaleOCP` 都用 `UpdateMask<T>(totalCountInUB)` 控制有效 lane，尾部无需物理补 0）
2. **改成 `Duplicate` 从 `CeilAlign(padStart * sizeof(DX), 32) / sizeof(DX)` 开始补**，前面几个字节用 scalar `SetValue` 或不管（因为 mask 会控制）

方案 1 跟类型 A/B 的修复方向（方案 A "采用参考算子的 aligned stride + mask 处理尾部"）天然一致，顺便就解决了。

### 三类根因的出处对照

| 类型 | 次数 | 代码位置 | 主要 API |
|---|---|---|---|
| A：`xLocal + halfDim` 读写 | 3 | line 372-373, 534-537 | `DataCopy` (fp16/bf16 半行 load) |
| B：`normedFp32Buf` sub-row tight stride | ~27 | line 369, 399-527 多处 | `DataCopy` (fp32 normed 读写 + halfDim 子偏移) |
| C：`quantDxLocal[quantRowLen]` 尾 padding | 1 | line 704 | `Duplicate` |

**全部 31 条都在 `ComputeNorm` 函数内**。quant 阶段（`ComputeMaxExpOCP`/`ComputeScaleOCP`/`ComputeData`）无任何非对齐 assertion —— 它们按 `totalCountInUB = nMxBlock * MX_BLOCK_SIZE`（32 的倍数）整片扫描处理，步长永远是 32B 的倍数。

## 与参考算子的对比

参考算子 `rms_norm_dynamic_mx_quant`（同仓库）**没有这两个问题**：

| 维度 | 参考算子 | 我们 |
|---|---|---|
| sub-row 迭代 stride | `i * numColAlign`（aligned，stride 是 32B 倍数） | `subRow * headDim`（tight，可能非对齐） |
| 整行 vs 对半拆 | 整行 load + mask + `ReduceSum` | `halfDim` 拆两半并行，要求 `halfDim * sizeof(DX)` ≡ 0 (mod 32) |
| `normedFp32Buf` 布局 | stride = `numColAlign`（固定对齐），空间略大 | stride = `headDim`（tight-pack），空间小但系统性非对齐 |
| UB 消耗 | 略大 | 略小 |
| 非对齐访问告警 | 无 | 31 条/run |

参考的选择：**牺牲一点 UB 空间换 100% 32B 对齐**，我们的选择：**追求 tight-pack 省 UB，但没考虑 halfDim/headDim 非对齐路径**。

## 重构方案

### 方案 A：放弃 `halfDim` 拆半 + 采用 aligned sub-row stride（推荐）

参照参考算子改写 `ComputeNorm` 主循环：

1. **引入 `normedRowStride`**：
   ```cpp
   uint64_t normedRowStride = CeilAlign(headDim * sizeof(float), 32) / sizeof(float);
   // 对 headDim=33: normedRowStride = CeilAlign(132, 32) / 4 = 160 / 4 = 40
   ```
2. **所有 `subRow * headDim` 改成 `subRow * normedRowStride`**（约 20 处）
3. **`normedBufElems` 相应扩大**：`headNum * normedRowStride`
4. **放弃 `halfDim` 拆半**，改为参考算子的整行 load + mask + `ReduceSum` pattern。大改 ComputeNorm 的每 sub-row 计算段：
   - 当前：两半并行 `Mul → ReduceSum` 分支
   - 改成：整行 mask + `Mul → ReduceSum`

**改动点**（粗估）：
- `op_host/.../full_load_tiling.cpp`：新增 `normedRowStride` tiling 字段或改 `normedBufElems` 计算
- `op_kernel/arch35/rms_norm_s_dynamic_mx_quant_full_load.h` 的 `ComputeNorm`：
  - line 363（`halfDim` 定义）整个方案改掉（类型 A）
  - line 369（`normedSubRowOffset`）改用 aligned stride（类型 B）
  - line 372-373（`srcA2 = xAddr + offset + halfDim`）改掉（类型 A）
  - line 399-410, 420-424, 478-479, 495-505, 520-527 所有 `halfDim` + 跨 sub-row 访问位置改掉（类型 A + B）
  - line 534-537（DX=float 分支的同样 halfDim 问题）（类型 A）
  - **line 695-707（`quantDxLocal[quantRowLen]` 尾 padding Duplicate）改掉或移除，配合 `MxQuantize` 用 mask 处理尾部**（类型 C）
- `ComputeNorm` 末尾的 Cast 回写 `inQueueX` 部分（line 672+）也要跟着新的 `normedRowStride` 读
- `MxQuantize` 读 inQueueX 时，如果 tight-pack 改成 aligned stride，`totalCountInUB` 计算可能要调整；或者 `MxQuantize` 改成用 mask 控制 `quantRowLen` 有效范围，不依赖尾部 pad 0（这是参考算子的做法，顺便也删掉 line 704 那个 `Duplicate`）

**代价**：
- UB 消耗增加：`normedRowStride - headDim` 元素每 sub-row（对 headDim=33 fp32：+7/sub-row = +21 fp32 = +84 bytes，小）
- 算法简化但 fp32 单流处理吞吐可能比"拆两半"略低（实际差距取决于 SIMD 利用率）
- 改动面大，约 60-80 行代码调整

### 方案 B：强化 `headDimAligned` 对齐到 64B

只改 tiling 让 `headDimAligned` 对齐到 **64 字节**而不是 32 字节：

```cpp
// full_load_tiling.cpp line ~115:
headDimAligned_ = CeilAlignU64(headDim_ * xElemSize, 64) / xElemSize;
// 对 headDim=33 bf16: CeilAlign(66, 64)/2 = 128/2 = 64
```

这样 `halfDim = 32`（32 个 bf16 = 64 字节 = 2 个 UB block），每 sub-row halfDim 偏移 64 字节、32B 对齐 ✓。

**但类型 B 的 `normedSubRowOffset = subRow * headDim` 问题不解决**，还得配合方案 A 的 `normedRowStride` 改动。所以这个方案不能单独用。

### 方案 C（最小）：只修类型 B，容忍类型 A

只把 `normedFp32Buf` 的 sub-row stride 改成 aligned，`halfDim` 路径继续用 `headDimAligned/2`（保留潜在风险）。

这能消除类型 B 的大部分 assertion（24 条左右），保留类型 A 的少量。但"类型 A 的 `halfDim` 非对齐"本质上跟 Bug #2（`Duplicate` 非对齐）同源，**长期不可靠**，不推荐。

## 建议优先级

- **P2**：当前精度 PASS，没有阻塞业务。但属于 spec 违反、长期风险。
- **规划**：下个 kernel 重构窗口处理，**走方案 A**（对齐参考算子做法）。
- **验证**：修完后所有 unaligned 用例（ti=13..17）跑一遍，仿真器 `check_addr_aligned` assertion 计数应该降到 **0**；aligned 用例（ti=0..12）不能出现精度回归。

## 已实施修复（2026-04-10）

只完成了**类型 C** 的修复，类型 A/B 推迟。当前状态：

| 类型 | 修复状态 | 备注 |
|---|---|---|
| C：`quantDxLocal[quantRowLen]` 尾 padding | **已修复** | scalar `SetValue` via `ReinterpretCast<uint16_t>` |
| A：`xLocal + halfDim` | 未修复 | 见下方阻塞原因 |
| B：`normedFp32Buf` tight stride | 未修复 | 见下方阻塞原因 |

**类型 C 修复细节**（`rms_norm_s_dynamic_mx_quant_full_load.h` 约 line 695）：

```cpp
// 替换前：
Duplicate(quantDxLocal[padStart], static_cast<DX>(0), padCount);  // dst 非 32B 对齐
PipeBarrier<PIPE_V>();

// 替换后：
PipeBarrier<PIPE_ALL>();
auto u16Tensor = quantDxLocal.template ReinterpretCast<uint16_t>();
for (uint32_t j = padStart; j < padEnd; j++) {
    u16Tensor.SetValue(j, static_cast<uint16_t>(0));
}
PipeBarrier<PIPE_ALL>();
```

**关键技术点**：
1. **不能用 `static_cast<bf16>(0)`**：bisheng 后端报 `not support bf16 type cast`，scalar fp32→bf16/fp16 cast 在 kernel compiler 不支持。**必须**走 `ReinterpretCast<uint16_t>` + integer literal `0`，让编译器看到的是 uint16_t→uint16_t 写入。
2. **`PipeBarrier<PIPE_ALL>()` 双侧屏障必需**：
   - 前置：等 V 流水（之前的 vector compact）写完 quantDxLocal
   - 后置：让后续 `EnQue` / `MxQuantize` 的 V 读取能看到 scalar S 流水写入
   - 只用 `PipeBarrier<PIPE_V>` 是不够的（V→V 屏障，不覆盖 S→V 同步）。实测只有单侧 barrier 时 ti=13 出现 1 元素错位（PASS→FAIL）

**效果**：
- ti=13/14/15/16/17 全部 `PRECISION_STATUS: PASS`
- 仿真器 `check_addr_aligned` 计数 68 → 66（仅减少 2 条，对应类型 C 一行 Duplicate 在某个 loop 里产生的 2 个 assertion 实例）
- 类型 A/B 的剩余 64 + 26 条仍在

## 方案 A 完整实施的阻塞原因

第一次尝试方案 A（kill halfDim split + aligned `normedRowStrideElems` + DataCopyUnAlign compact）暴露了多个不可绕过的限制，已回退：

### 阻塞 1：scalar 路径里的 fp32→bf16 cast 后端不支持

最初的 fallback 是 `quantDxLocal.SetValue(idx, static_cast<DX>(fp32Val))`，对 DX=bf16 时编译报：
```
fatal error: error in backend: not support bf16 type cast
bisheng: error: clang frontend command failed with exit code 70
```

bisheng 的 kernel ISA 不支持 scalar fp32→bf16 cast 指令。fp16 路径走 frontend 类型转换可能不会触发同样限制，但 bf16 必须走 vector cast 或 bit-pack 整数路径。

### 阻塞 2：vector loop 归纳变量类型限制

`__VEC_SCOPE__` 内部的 `for` 循环归纳变量必须是 `uint16_t`，不能是 `uint32_t`：
```
error: Induction variable must have a type uint16_t.
```

这迫使所有 sub-row / chunk 迭代用 `uint16_t` counter。一个不大的限制，但如果忘记会编译失败。

### 阻塞 3：DataCopyUnAlign 写入路径未能恢复精度

第一版用 `DataCopyUnAlign<DX, POST_MODE_UPDATE>` + `DataCopyUnAlignPost` 做 strided→tight compact，编译通过、unaligned assertion 全部消除（0 条），但精度严重错误（ti=13 8.08% 匹配，几乎全错）。原因未定位，可能候选：
- DataCopyUnAlign 对 DX=bf16/fp16 类型行为未文档化（reference 算子只用 int8_t/uint16_t，element size 等价 1/2 byte）
- `UnalignReg uOut` 在跨 sub-row 调用之间的状态管理需要特殊 reset 模式
- count 参数单位（element vs byte）模糊

### 阻塞 4：`normedFp32Buf` 改 strided 后 final compact 的 src layout 问题

把 `normedSubRowOffset = subRow * normedRowStrideElems`（strided）后，原本 tight-pack 的 final Cast+compact 循环（`normedAddr + ci * VL_FP32` 顺序读）必须改为 per-sub-row 读 + tight 写。tight 写本身就是不可避免的 unaligned 写，回到原问题。本质上：**如果 quant 阶段需要 tight-packed DX 数据，那么写入 tight-pack 的过程在 headDim*sizeof(DX) 不是 32 整数倍时必然是 unaligned 写**，除非用 scalar SetValue 或可工作的 DataCopyUnAlign。

## 后续工作建议

1. **优先验证 DataCopyUnAlign 对 b16 的正确用法**：找一个 micro test 跑通 strided→tight 拷贝；可参考 reference 的 PadScaleData 函数对 int8_t 的用法，弄清 count/UnalignReg/Post 的精确语义后再尝试方案 A。
2. **或者**：考虑彻底换思路 —— 让 MxQuantize 接受 strided 输入而不强制 tight-pack。这意味着改 `ComputeMaxExpOCP/ComputeScaleOCP/ComputeData` 三个函数支持 sub-row stride 参数，工作量更大但根除 tight-pack 约束。
3. **或者**：scalar 路径用 bit manipulation 而不是 cast。fp32 → bf16 = 取 fp32 高 16 bits（带 round_to_nearest_even 修正）；fp32 → fp16 较复杂（需手动处理 exponent overflow / subnormal）。bf16 路径可行，fp16 路径代价大。

## 旁路发现的 baseline 问题（未由本次修改引入）

在验证 baseline 时发现：
- **ti=1** `RmsNormSDmq_bf16_bf16_e4m3_ocp` shape `[1,2,32]`：BIN_GOLD `100.0%, 0.0%` —— **scale 全错**，PRECISION_STATUS FAIL
- **ti=2** `RmsNormSDmq_bf16_bf16_e5m2_ocp` shape `[1,2,32]`：同样 scale 全错

清空所有改动 (`git checkout`) 后用 baseline 重新编译验证，仍然存在。看起来类似 POSTMORTEM Bug #1（"tail=32 scale 全 0"）的回归，但 InitBuffer 顺序看起来是对的。需要单独排查，**与本次 unaligned access 重构无关**。


## 相关文件

- `op_kernel/arch35/rms_norm_s_dynamic_mx_quant_full_load.h` — `ComputeNorm` 主体
- `op_kernel/arch35/rms_norm_s_dynamic_mx_quant_common.h` — 若干 helper
- `op_host/arch35/rms_norm_s_dynamic_mx_quant_full_load_tiling.cpp` — `headDimAligned_`, `normedBufElems_` 计算
- `op_host/arch35/rms_norm_s_dynamic_mx_quant_tiling_arch35.h` — tiling data 结构体

## 参考实现

- `/mnt/workspace/w00947675/ops-nn_rnsdmq/norm/rms_norm_dynamic_mx_quant/op_kernel/arch35/rms_norm_dynamic_mx_quant_full_load.h`
- 特别是 `CalculateSquareReduceSumRLessThanVL`/`RLessThanTwoVL`/`RCommon` 这几个函数展示了"aligned stride + 整行处理"的模板
- `op_host/.../rms_norm_dynamic_mx_quant_full_load_tiling.cpp` 展示了 `numColAlign`（= 我们的 `headDimAligned`）在 tiling 端的保证

## 快速复现非对齐 assertion

```bash
# 在 rms_norm_s_dynamic_mx_quant 目录下
cd /mnt/workspace/w00947675/opstest/ttk
source /mnt/workspace/w00947675/Ascend/cann-9.0.0/set_env.sh
source /mnt/workspace/w00947675/Ascend/cann-9.0.0/vendors/custom_nn/bin/set_env.bash
export ASCEND_ROOT=/mnt/workspace/w00947675/Ascend/cann-9.0.0
export ASCEND_OPP_KERNEL_PATH=$ASCEND_ROOT

bash run.sh \
  /path/to/examples/ttk_test/rms_norm_s_dynamic_mx_quant.csv \
  -c=false -d=false -b=release -s=false --warmup=false --1982model --ti=13 2>&1 \
  | grep "check_addr_aligned" | grep "^\[ERROR\]" | wc -l
# 当前值：31（Bug #1、#2 修完后的基线）
# 目标：0
```
