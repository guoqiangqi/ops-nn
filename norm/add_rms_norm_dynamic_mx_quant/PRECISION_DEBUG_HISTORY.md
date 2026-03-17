# add_rms_norm_dynamic_mx_quant 精度调试历史

**最后更新**：2026-02-27
**最终状态**：128/128 PASS（cannsim 全量精度验证）

本文档完整记录该算子从开发到精度达标的全部精度问题、根因分析与修复过程。

---

## 问题总览

| 轮次 | 发现时间 | 问题描述 | 修复结果 |
|------|---------|---------|---------|
| P1 | 2026-02-22 | FP4 量化路径混用参考实现 | 6 处对齐修复，BF16 域 PASS |
| P2 | 2026-02-23 | FP16 输入 FP4 精度不足 | 升级至 FP32 域优化路径，PASS |
| P3 | 2026-02-24 | 初始运行零输出 | 链接缺失 + _def.cpp dtype 数组修复 |
| P4 | 2026-02-25 | 128 用例 20 FAIL（非对齐 shape）| UB 对齐三处修复，128/128 PASS |

---

## P1：FP4 量化路径混用（2026-02-22）

### 问题描述

初始实现的 FP4 量化代码（`vfComputeDataFP4`）混用了 `dynamic_mx_quant` 多条路径的模式：
- FP32 域乘法来自 `optimize_fp16` 路径
- `CalcElement` 手动量化来自 `not_tail_axis` 路径
- E2M1 指数提取被简化，缺少缩放还原
- 数据排列使用 Pack+Or 而非 Interleave

正确参考路径为 `dynamic_mx_quant_tail_axis.h`（BF16 域处理 + 硬件 Cast 指令）。

### 6 处修复

| # | 修改项 | 问题 | 修复 |
|---|--------|------|------|
| 1 | 新增 `vfFP16Convert<U>()` | FP16→BF16 特定尾数舍入错误 | 对齐 `tail_axis.h:209-237` |
| 2 | 重写 `vfComputeDataFP4` | FP32 域手动 CalcElement，指数提取缺缩放 | 改为 BF16 域乘法 + `Cast<fp4,bf16>` |
| 3 | 修正 CastTrait SatMode | `SAT` → 应为 `UNKNOWN` | 改 `traitBf16ToFp4SatRint` → `traitBf16ToFp4` |
| 4 | 数据排列模式 | Pack+Or → 顺序不一致 | 改用 Interleave + 两次 Cast + 两次 DataCopy |
| 5 | `vfComputeScale` 比较 | `LT` → 应为 `LE` | 改为 `Compare<CMPMODE::LE>` |
| 6 | 清理无用常量 | FP32_BIAS/NEG_ONE 等仅在旧逻辑中使用 | 删除 7 个常量，新增 3 个 FP16Convert 常量 |

### 修改文件

`op_kernel/arch35/add_rms_norm_dynamic_mx_quant_regbase_common.h`

### 验证结果

BF16 + FP8、BF16 + FP4 均 PASS。

---

## P2：FP16 输入 FP4 精度不足（2026-02-23）

### 问题描述

P1 中为 FP16 输入引入的 `vfFP16Convert<U>()` 仍在 BF16 域处理，舍入精度低于
`dynamic_mx_quant_tail_axis_optimize_fp16.h` 的 FP32 域路径（`ComputeFP4FromHalf`）。

### 根因

BF16 域的尾数精度（7 bit）不足以准确还原 FP16 输入（10 bit 尾数），在 FP4 量化时引入额外舍入误差。

### 修复

升级 FP16 分支至 FP32 域优化路径：

**原路径（BF16 域）：**
```
fp16 → Cast(BF16) → Muls(invScale,BF16) → vfFP16Convert → Cast(fp4,BF16,UNKNOWN) → ...
```

**新路径（FP32 域）：**
```
fp16 → Cast(FP32,Layout0) + Cast(FP32,Layout1)
     → Mul(FP32, invScale)
     → vfComputeFP4FromHalf(Layout0) + vfComputeFP4FromHalf(Layout1)   ← FP32 域舍入归一化
     → Cast(FP32→BF16, NO_SAT, Layout0/1)
     → Pack(LOWEST,Layout0) + Pack(LOWEST,Layout1)
     → Interleave(Layout0+Layout1)
     → Cast(BF16→FP4)
```

新增 `vfComputeFP4FromHalf<U>()` 函数，参考 `optimize_fp16.h:782-825`。
同步删除 `vfFP16Convert` 及其三个常量（`SPECIAL_VALUE_E2M1/E1M2`、`NEW_MANTISSA`）。

### 验证结果

FP16+FP4：max_rel_err 从 1.0（BF16域）降至 0.33（FP32域），精度提升明显，PASS。

---

## P3：初始 cannsim 运行零输出（2026-02-24）

### 问题描述

首次用 cannsim 运行时，`output_x.bin`、`output_y.bin`、`output_mxscale.bin` 全为零，
日志无 kernel 报错。

### 根因（两处独立问题）

**根因 3A：test binary 缺少 `-lcust_opsproto_rt2.0` 链接**

`libcust_opsproto_rt2.0.so` 包含 InferShape/InferDataType 注册表。未链接时：
- `NnopbaseGetExecutor` 返回 NULL（`ERROR: 361001`）
- kernel 从未执行，输出 buffer 全零

**根因 3B：`_def.cpp` Output dtype 数组长度不一致**

OpDef 基类要求所有 I/O 的 dtype 数组等长。`_def.cpp` 中：
- 输入：每项 3 个 dtype（BF16/FP16/FP32）
- 输出 `y`：仅 2 个 dtype
- 输出 `mxscale`：仅 2 个 dtype

框架静默跳过不匹配 case → 对应输出 buffer 从未写入。

### 修复

1. 编译命令添加 `-lcust_opsproto_rt2.0` + 对应 RUNPATH
2. `_def.cpp`：`y` 和 `mxscale` 的 dtype 数组补齐为 3 项

### 验证结果

修复后 4 个初始用例全 PASS。

---

## P4：128 用例 20 FAIL（UB 地址对齐问题，2026-02-25～2026-02-27）

### 背景

展开到 128 个测试用例（覆盖非对齐 shape、极小 cols、大规模 shape）后，发现 20 个 FAIL，
集中在 numCol 非 32 字节对齐的 shape（如 cols=200、2050、32、2 等）。

失败现象：
- I02（79×200 fp16→FP4 β=1）：x_out cos≈0.708，奇数行全零
- I03（513×2050 bf16→FP8 β=1）：x_out cos≈0.275，大量行全零或错误
- B 组（小 numCol）：y_scale 错误
- G 组（大 shape β=1）：FP8 y cos≈0.987

### 根因 A（主因）：CopyInX — UB 目标地址非 32B 对齐

**受影响输出**：x_out（所有非对齐 cols 的奇数行全零）

`DataCopyPad`（GM→UB LOAD，MTE1 引擎）要求 **UB 目标地址** 32 字节对齐，GM 地址无此要求。

原始代码用单次多行 DataCopyPad 加载 x：

```cpp
// 错误：dstStride 传入的是字节数，但被解释为"32B 块数"
DataCopyExtParams params{curRows, blockLen, 0,
    (numColAlign - numCol) * sizeof(T),   // ← 16 字节，解释为 16块=512字节 gap
    0};
DataCopyPad(xLocal, xGm[...], params);
```

以 I02（numCol=200，fp16）为例：
- blockLen = 200×2 = 400 字节
- dstStride = (208-200)×2 = 16 字节，**被解释为 16块 = 512字节** UB gap
- row1 UB 起址 = 400 + 512 = 912 字节；912 % 32 = 16，**非对齐**
- DataCopyPad 对非对齐 UB 地址静默写零 → 奇数行 x 全零 → x_out cos≈0.708

**修复**：改为逐行加载，每行起址 = `r × numColAlign × sizeof(T)`（32B 整数倍）：

```cpp
// 修复：逐行加载，UB stride = numColAlign（32B对齐）
for (uint32_t r = 0; r < curRows; r++) {
    DataCopyExtParams params{1, static_cast<uint32_t>(numColAlign * sizeof(T)), 0, 0, 0};
    DataCopyPad(xLocal[r * numColAlign], xGm[srcRowOffset + r * numCol], params);
}
```

GM 地址使用紧凑步幅（tight-packed，无需对齐）。

**关键区分**：GM 地址不需要 32B 对齐；只有 UB 目标地址才有此要求。aligned stride 用于 GM 的原因是使下一行 UB 起址也对齐，并让 test_binary 和 golden 以相同步幅读取输出数据。

**影响范围**：所有 numCol×sizeof(T) 非 32 倍数的 shape。

---

### 根因 B：FP8 y UB buffer 分配偏小（UB overflow）

**受影响输出**：FP8 y（numCol 非 256 整数倍时写越界）

`vfComputeDataFP8` 使用 `DIST_PACK4_B32` 模式，每 loop 写 4 次 × 64 字节 = 256 字节：
- `dataLoopNum = ceil(numCol / 256)`
- 实际写步幅 = `dataLoopNum × 256`

但 tiling 和 kernel 按 `numColAlign`（仅 16B 对齐）分配 FP8 y UB buffer，
当 numCol 非 256 整数倍时，`dataLoopNum×256 > numColAlign`，产生 UB overflow。

以 I03（numCol=2050）为例：
- dataLoopNum = ceil(2050/256) = 9
- 实际写 = 9×256 = 2304 字节/行
- 分配 numColAlign = 2064 字节/行 → **overflow 240 字节**

FP4 同类问题已早先修复（`fp4WriteStride = dataLoopNum×2×64`），FP8 遗漏。

**修复**：tiling 和 kernel 均改用 `fp8WriteStride = dataLoopNum × 4 × 64`：

```cpp
// tiling_arch35.cpp
uint64_t fp8WriteStride_host = dataLoopNum_host * 4 * OUT_ELE_NUM_ONE_BLK_HOST;
uint64_t yBytesPerRow = isFp4
    ? (fp4WriteStride_host > fp4NominalStride_host ? fp4WriteStride_host : fp4NominalStride_host)
    : fp8WriteStride_host;   // 修复前：numColAlign
```

```cpp
// full_load.h Init()
uint64_t yBufPerRow;
if (isFp4) {
    // FP4 分支不变
} else {
    yBufPerRow = static_cast<uint64_t>(dataLoopNum_init) * 4 * OUT_ELE_NUM_ONE_BLK; // 修复
}
yUbStride = yBufPerRow;
```

**影响范围**：所有 numCol 非 256 整数倍的 FP8 输出 case。

---

### 根因 C：mxscale UB 行步幅未向上取整到 32B

**受影响输出**：y_scale（小 numCol 时写入 UB 非对齐地址）

`scaleNumAlign = CeilAlign(scaleNum, 2)`（对齐到 2 字节），极小时可低至 2 字节。
按 scaleNumAlign 作为 UB 行步幅，相邻行起址差 2 字节，非 32B 对齐，DataCopyPad 写零。

以 B10（cols=32）为例：
- scaleNum = ceil(32/32) = 1；scaleNumAlign = CeilAlign(1,2) = 2 字节
- row1 UB 起址 = 2 字节，2 % 32 ≠ 0 → DataCopyPad 静默写零

以 H02（cols=2）为例：
- scaleNum = 1；scaleNumAlign = 2 字节，同上

**修复**：新增 `scaleUbStride` 成员，将 UB 步幅向上对齐到 32 字节：

```cpp
// full_load.h Init()
scaleUbStride = CeilDiv(scaleNumAlign, static_cast<uint64_t>(BLOCK_SIZE)) * BLOCK_SIZE;
// BLOCK_SIZE = 32
```

同时：
- `mxscaleGm.SetGlobalBuffer` 改用 `scaleUbStride` 步幅
- `CopyOutYScale` 改用 `scaleUbStride`
- tiling 的 `scaleBytesPerRow` 也统一使用 `ceil(scaleNumAlign/32)*32`

**影响范围**：所有 scaleNumAlign < 32 的 shape（即 numCol ≤ 512 的 case）。

---

### P4 修改文件清单

| 文件 | 修改内容 |
|------|---------|
| `op_kernel/arch35/add_rms_norm_dynamic_mx_quant_regbase_full_load.h` | 逐行 CopyInX + scaleUbStride 成员 + FP8 yUbStride 修正 + CopyOut 统一用 aligned stride |
| `op_host/add_rms_norm_dynamic_mx_quant_tiling_arch35.cpp` | FP8 yBytesPerRow 改用 fp8WriteStride + scaleBytesPerRow 对齐 32B |
| `examples/test_aclnn_add_rms_norm_dynamic_mx_quant.cpp` | aligned buffer 分配 + aligned 拷贝回传 + test_meta.txt 写入 aligned 参数 |
| `golden_add_rms_norm_dynamic_mx_quant.py`（output 目录）| 从 test_meta.txt 读取 aligned 参数 + 按 aligned stride reshape + 切片有效列 |

---

### P4 对齐值公式（kernel/tiling/test_binary/golden 四处必须一致）

```
# 输入（T = bf16/fp16，sizeof=2）
numColAlign = ceil(numCol * 2 / 32) * 32 / 2 = ceil(numCol / 16) * 16  [元素数]

# FP4 y 写步幅
dataLoopNum     = ceil(numCol / 256)
fp4WriteStride  = dataLoopNum × 2 × 64   [字节，128 倍数]
fp4NominalStride = numColAlign / 2        [字节]
yUbStride(FP4)  = max(fp4WriteStride, fp4NominalStride)

# FP8 y 写步幅
fp8WriteStride  = dataLoopNum × 4 × 64   [字节，256 倍数]
yUbStride(FP8)  = fp8WriteStride          （>= numColAlign 恒成立）

# mxscale 写步幅
scaleNum        = ceil(numCol / 32)
scaleNumAlign   = CeilAlign(scaleNum, 2)  [字节]
scaleUbStride   = ceil(scaleNumAlign / 32) × 32  [字节，32 倍数]

# xOut 写步幅
colAlignBytes   = numColAlign × sizeof(T)  [字节，32 倍数]
```

---

### P4 验证结果

| 组 | Shape 特征 | 失败根因 | 修复后 |
|----|-----------|---------|--------|
| I02 | 79×200 fp16→FP4 β=1 | A（x_out 奇数行零）| x_out cos=1.000 ✅ |
| I03 | 513×2050 bf16→FP8 β=1 | A+B+C | x_out/y/y_scale 全 PASS ✅ |
| B10/11/20/22/24 | 小 cols FP4 | C（y_scale 零）| PASS ✅ |
| G01～G11 | 大 shape β=1 FP8 | B（y UB overflow）| PASS ✅ |
| H02～H06 | 极小/极大 shape | A+C | PASS ✅ |

**最终：128/128 PASS，通过率 100%**（2026-02-27 cannsim 验证）

---

## 编译与安装参考

```bash
CANN=/mnt/workspace/soft/cann-9.0.0
VENDOR=custom_nn

# 1. 编译
cd /mnt/workspace/mycode/ops-nn
bash build.sh --pkg --soc=ascend950 --ops=add_rms_norm_dynamic_mx_quant -j16

# 2. 同步到 soft CANN（安装脚本路径以实际输出为准）
BUILD=/mnt/workspace/mycode/ops-nn/build_out/_CPack_Packages/Linux/External/cann-ops-nn-custom-linux.aarch64.run/packages/vendors/$VENDOR
cp -r $BUILD/op_proto/lib/linux/aarch64/libcust_opsproto_rt2.0.so $CANN/opp/vendors/$VENDOR/op_proto/lib/linux/aarch64/
cp -r $BUILD/op_api/lib/libcust_opapi.so $CANN/opp/vendors/$VENDOR/op_api/lib/
cp -r $BUILD/op_impl/ai_core/tbe/op_tiling/lib/linux/aarch64/libcust_opmaster_rt2.0.so $CANN/opp/vendors/$VENDOR/op_impl/ai_core/tbe/op_tiling/lib/linux/aarch64/
cp -r $BUILD/op_impl/ai_core/tbe/kernel/ascend950/add_rms_norm_dynamic_mx_quant/*.o $CANN/opp/vendors/$VENDOR/op_impl/ai_core/tbe/kernel/ascend950/add_rms_norm_dynamic_mx_quant/
cp $BUILD/op_impl/ai_core/tbe/kernel/config/ascend950/binary_info_config.json $CANN/opp/vendors/$VENDOR/op_impl/ai_core/tbe/kernel/config/ascend950/

# 3. 重新编译 test binary（必须链接 libcust_opsproto_rt2.0）
cd examples
g++ -o test_aclnn_add_rms_norm_dynamic_mx_quant test_aclnn_add_rms_norm_dynamic_mx_quant.cpp \
    -I$CANN/include -I$CANN/include/acl -I$CANN/aarch64-linux/include \
    -I$CANN/opp/vendors/$VENDOR/op_api/include \
    -L$CANN/lib64 -L$CANN/aarch64-linux/lib64 \
    -L$CANN/opp/vendors/$VENDOR/op_api/lib \
    -L$CANN/opp/vendors/$VENDOR/op_proto/lib/linux/aarch64 \
    -lascendcl -lopapi -lnnopbase -lcust_opapi -lcust_opsproto_rt2.0 \
    -Wl,-rpath,$CANN/lib64:$CANN/aarch64-linux/lib64:$CANN/opp/vendors/$VENDOR/op_api/lib:$CANN/opp/vendors/$VENDOR/op_proto/lib/linux/aarch64 \
    -Wl,--enable-new-dtags -O2 -std=c++17

# 4. 批量运行 128 用例（输出目录：ascendc-agent/output/add_rms_norm_dynamic_mx_quant/results/）
cd /mnt/workspace/code/ascendc-agent/output/add_rms_norm_dynamic_mx_quant
bash run_all_cannsim.sh --start 1 --end 128
```

---

## 经验总结

### DataCopyPad 对齐规则（MTE1/MTE2）

| 操作方向 | 需要对齐的地址 | 说明 |
|---------|--------------|------|
| GM→UB（LOAD，MTE1）| **UB 目标地址** | GM 源地址无需对齐 |
| UB→GM（STORE，MTE2）| GM 目标地址 | UB 源地址无需对齐 |

cannsim 在以下情况对非对齐地址**静默写零**（不报错）：
- blockLen > 128 字节时，非对齐 UB 目标地址 → 整行写零
- 非对齐 GM 目标地址 → 整行写零（blockLen > 128B 时）

**调试技巧**：若某些行全零而相邻行正确，首先怀疑 UB/GM 行步幅的 32B 对齐问题。

### 多行 DataCopyPad 的 dstStride 单位

`DataCopyExtParams.dstStride` 的单位是 **32 字节块数**，而非字节数。
常见误用：将 `(numColAlign - numCol) * sizeof(T)`（字节值）直接传入，实际解释为块数，
导致 UB gap 被放大 32 倍。

安全做法：多行加载时改为逐行，每次只填 `blockCount=1`，彻底避免 dstStride 歧义。

### UB buffer 大小必须按实际写步幅分配

VF 指令（如 FP8 的 `DIST_PACK4_B32`）的实际写步幅由 `dataLoopNum` 决定，
可能超过名义数据大小（`numColAlign`）。务必用实际写步幅（而非 numColAlign）
作为 UB 行分配单元，避免越界踩踏相邻 buffer。

### test_meta.txt 在跨模块对齐中的作用

test_binary 写入 `test_meta.txt` 的 aligned 参数（`num_col_align`、`y_ub_stride`、
`scale_ub_stride`）是 golden.py 正确解析输出 .bin 的唯一依据。
- test_binary、kernel、tiling 三处的 aligned stride 公式必须完全一致
- golden.py 优先读 meta 中的值，缺失时按相同公式 fallback 计算
- 每次修改 stride 公式后，必须同步更新这四处代码
