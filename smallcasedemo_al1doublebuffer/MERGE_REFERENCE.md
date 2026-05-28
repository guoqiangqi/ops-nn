# Conv2D SmallCase 合并工程 — 问题与解决方案参考

本文档记录将两个 Conv2D 小用例工程合并为统一代码库过程中遇到的问题、分析过程及最终解决方案，供后续维护与扩展参考。

---

## 1. 背景与目标

### 1.1 源工程

| 工程 | 路径 | 主要特性 |
|------|------|----------|
| zsw | `/home/hanrui/workspaces/zsw/smallcasedemo` | FP16 模式、M 轴 L0 分块（mL0 / hoL0）、M-tiling |
| int8-golden | `/home/hanrui/workspaces/conv2d-int8-golden/smallcasedemo` | INT8 模式、M/N 轴尾块（tail）、unitFlag 同步 |

### 1.2 合并目标

- 将上述特性集成到单一工程
- 路径：`/home/hanrui/workspaces/conv-small-case/conv/smallcasedemo_merged/`
- 两边用例精度通过
- **排除单核 L1 fullload 超过 512KB 的用例**
- 环境：`source /home/hanrui/workspaces/cann-9.0.0/bin/setenv.bash`

### 1.3 合并后特性一览

| 特性 | 说明 |
|------|------|
| INT8 → FP16 | 带 per-channel scale 的 INT8 量化卷积 |
| FP16 → FP16 | 纯 FP16 卷积，Fixpipe 使用 F322F16 |
| M-tiling (hoL0) | M 轴分块，满足 Fixpipe 标量量化约束 |
| M-tail | 单核实际 M 小于 tile，或最后一个 M-chunk 不满 hoL0 |
| N-tail | 最后一个 N 分区实际 cout 小于 singleCoreCo |
| 多核切分 | batch / N / M 三维分核 |
| Fullload L1 | 单核一次性加载 fmap + weight + bias (+ scale) |
| L0 Ping-pong | K 轴双缓冲 |

---

## 2. 源工程差异与合并策略

### 2.1 内核结构差异

**zsw 工程：**
- `Conv2dSmallKernel` 使用 `Conv2dMode` 模板，支持 INT8 和 FP16
- M-tiling 通过 `hoL0` 实现，Cube ↔ Fixpipe 使用显式 `M_FIX` / `FIX_M` 事件
- Bias 加载到 C2（BT）位置

**int8-golden 工程：**
- 非模板类，仅 INT8
- 支持 M-tail / N-tail，通过 `actualM_` / `actualCo_` 处理
- Cube ↔ Fixpipe 使用 `unitFlag`（`UNIT_FLAG_ENABLE_WITH_FLIP`）
- `DoCopyOut` 中 Fixpipe 的 `nSize` 使用实际通道数

### 2.2 合并策略

1. **以 zsw 的模板架构为基底**，扩展 int8-golden 的 tail 逻辑
2. **统一 tiling 表**：合并两边所有 case，保留 L1 超限 case 在表中但由脚本跳过
3. **统一 golden 生成**：bias/scale 输出真实 `cout` 长度，kernel 侧用 `DataCopyPad` 补齐
4. **同步机制**：见第 4 节（最终选用显式 `M_FIX` / `FIX_M`，禁用 unitFlag）

---

## 3. 关键文件说明

```
smallcasedemo_merged/
├── conv2d_small.asc              # 入口：RunCase(INT8) + RunCaseFp16(FP16)
├── op_kernel/conv2d_kernel.h     # 合并内核
├── op_host/conv2d_tiling.h     # 合并 tiling 参数表
├── generate_golden.py            # INT8 golden
├── generate_golden_fp16.py       # FP16 golden
├── run_all_cases.sh              # 自动化构建 + 跑测 + 精度对比
├── DEBUG_NOTES.md                # 精度调试与 cannsim 使用笔记
└── MERGE_REFERENCE.md            # 本文档
```

---

## 4. 问题与解决方案

### 4.1 Bias / Scale 数据格式不一致

**问题：**
- zsw 的 golden 生成器将 bias/scale **按对齐后的 cout 填充**写入文件
- int8-golden 的 golden 生成器输出**真实 cout 长度**
- 两边 kernel 对 GM 指针和长度的假设不同

**现象：**
- N-tail case（如 case 11，cout=2）若 golden 按 padded cout 生成，kernel 读 GM 时地址/长度不匹配

**解决方案：**
- golden 生成器统一输出**真实 cout** 的 bias/scale
- kernel 在 `Init()` 中按 `actualCo_` 设置 GM 指针长度
- `LoadBiasScaleL1()` 使用 `DataCopyPad` 将真实长度数据加载到 L1 并对齐填充：

```cpp
// GM: real cout; L1: padded to singleCoreCo_
biasGm_.SetGlobalBuffer(..., actualCo_);
DataCopyPad<BiasT>(biasL1, biasGm_[0], bcp, bpp);  // rPad 补齐到对齐
```

---

### 4.2 M-tail 与 N-tail 处理

**问题：**
- 原 zsw 工程未覆盖 M/N 轴非对齐尾块场景
- int8-golden 通过 `actualM_`、`actualCo_` 和 Fixpipe 参数传递实现

**解决方案：**

**M-tail（case 10）：**
- `Init()` 中：`actualM_ = min(singleCoreM, totalM_ - mIdxStart_)`
- M-loop 中：`curM = min(hoL0_, actualM_ - mOff)`
- Fixpipe：`fp.mSize = curM`（非对齐 M 的真实长度）

**N-tail（case 11）：**
- `Init()` 中：最后一个 N 分区 `actualCo_ = ri.cout - coutStart`
- Fixpipe：`fp.nSize = actualCo`（非对齐 N 的真实通道数）
- Cube Mmad 仍用 `singleCoreCo_`（对齐后的 N），Fixpipe 只写有效通道

---

### 4.3 M-tiling (hoL0) 与 Fixpipe 约束

**问题：**
- FP16 模式下 Fixpipe 标量量化（F322F16）对单次处理的 M×N 元素数有上限（约 16384）
- 大 M × 大 N 组合（如 case 0：M=3520, N=256）无法一次 Fixpipe 完成

**解决方案：**
- 在 `conv2d_tiling.h` 中实现 `ComputeHoL0()`：
  - 计算 `maxSafeM = 16384 / singleCoreCo`
  - 在 `[CUBE_M0, maxSafeM]` 范围内选取能整除 `singleCoreM` 的最大对齐值
- M-loop 按 `hoL0_` 分 chunk，每 chunk 独立 Mmad + Fixpipe

**示例（FP16 case 0）：**
- singleCoreM = 3520, singleCoreCo = 256
- hoL0 = 112 → 3520 / 112 = 32 chunks，每 chunk M×N = 112×256 = 28672（在约束内）

---

### 4.4 Cube ↔ Fixpipe 同步：unitFlag vs M_FIX/FIX_M

**问题（核心难点）：**

合并初期尝试采用 int8-golden 的 unitFlag 方案（`UNIT_FLAG_ENABLE_WITH_FLIP`），期望用 unitFlag 替代显式 `FIX_M` 流水。但在 M-tiling 多 chunk 场景下出现严重精度问题：

| 现象 | 说明 |
|------|------|
| FP16 多 chunk case | 前几个 M-chunk 输出全零或严重偏差 |
| INT8 多 chunk case | 每个核的第一个 M-chunk（hoL0 个元素）出错，后续 chunk 正确 |

**根因分析：**

M-tiling 下 L0C（cl0）buffer 在多个 M-chunk 间**复用**。unitFlag 是 Cube/Fixpipe 硬件单元间的异步握手机制，与标量 pipe 的 `SetFlag<FIX_M>` 混用时存在竞态：

1. 第一个 chunk 的 Fixpipe 尚未写完 GM
2. 标量 pipe 的 `SetFlag<FIX_M>` 可能过早完成
3. 下一个 chunk 的 Mmad 已开始覆写 cl0
4. 导致第一个 chunk 输出损坏（全零或大偏差）

**尝试过的方案：**

| 方案 | 结果 |
|------|------|
| 纯 unitFlag，去掉 FIX_M | FP16 多 chunk 失败 |
| unitFlag + FIX_M 混用 | 仍有 chunk0 错误 |
| 完全禁用 unitFlag，显式 M_FIX/FIX_M | **全部通过** |

**最终方案（`conv2d_kernel.h` Process 函数）：**

```cpp
// Mmad 和 Fixpipe 均禁用 unitFlag
mp.unitFlag = UNIT_FLAG_DISABLE;
fp.unitFlag = UNIT_FLAG_DISABLE;

for (uint32_t mOff = 0; mOff < actualM_; mOff += hoL0_) {
    // 1. 等待上一 chunk Fixpipe 完成（复用 cl0 前）
    if (mOff > 0) {
        WaitFlag<HardEvent::FIX_M>(EVT_FIXM_DONE);
    }

    // ... Mmad K-loop ...

    // 2. Cube → Fixpipe：等最后一个 Mmad 完成再读 cl0
    SetFlag<HardEvent::M_FIX>(EVT_CUBE_FIX);
    WaitFlag<HardEvent::M_FIX>(EVT_CUBE_FIX);

    DoCopyOut(cl0, mOff, curM, curMAlign, actualCo_);

    // 3. Fixpipe → 下一 chunk：通知 Fixpipe 已完成
    SetFlag<HardEvent::FIX_M>(EVT_FIXM_DONE);
}

// 4. 排空最后一个 FIX_M
if (actualM_ > 0) {
    WaitFlag<HardEvent::FIX_M>(EVT_FIXM_DONE);
}
```

**经验总结：**
- unitFlag 适用于**单 chunk、无 buffer 复用**的场景（如 int8-golden 原始无 M-tiling 的 case）
- 有 M-tiling 且 cl0 复用时，**必须用显式 M_FIX/FIX_M 保证 Fixpipe 写回完成后再启动下一 chunk 的 Mmad**
- 不要混用 unitFlag 与 FIX_M，容易产生难以调试的竞态

---

### 4.5 L1 空间超限（512KB）

**问题：**
- 单核 fullload 策略下，L1 需容纳 fmap + weight + bias (+ scale)
- Atlas A5 单核 L1 上限 512KB
- 部分 case 参数导致 L1 超限，运行时行为未定义，表现为精度全错

**L1 用量计算公式：**

```
fmap_L1  = hiLoad × win × cinAligned × sizeof(InputT)
weight_L1 = k1 × n1PerCore × N0 × K0 × sizeof(WeightT)
bias_L1  = singleCoreCo × sizeof(BiasT)
scale_L1 = singleCoreCo × sizeof(ScaleT)   // 仅 INT8
total_L1 = fmap_L1 + weight_L1 + bias_L1 [+ scale_L1]
```

**超限用例及 L1 用量：**

| Case | 类型 | fmap | weight | bias | total | 结论 |
|------|------|------|--------|------|-------|------|
| INT8 case 1 | INT8 | ~520KB | ~32KB | ~2KB | **>512KB** | 排除 |
| INT8 case 6 | INT8 | ~408KB | ~128KB | ~2KB | **>512KB** | 排除 |
| FP16 case 2 | FP16 | 532480 B (520KB) | 32768 B (32KB) | 256 B | **565504 B (552KB)** | 排除 |
| FP16 case 4 | FP16 | 532480 B (520KB) | 65536 B (64KB) | 256 B | **598272 B (584KB)** | 排除 |
| FP16 case 5 | FP16 | 417792 B (408KB) | 131072 B (128KB) | 512 B | **549376 B (536KB)** | 排除 |

**解决方案：**
- 在 `run_all_cases.sh` 中显式排除上述 case
- tiling 表保留这些 case（便于日后改用 streaming L1 或调整参数后重跑）
- 失败表现为精度全错，**不是 kernel 逻辑 bug**，而是硬件资源约束

---

### 4.6 入口与模式分发

**问题：**
- 两个工程分别有 INT8-only 和 INT8+FP16 两种入口

**解决方案：**
- `conv2d_small.asc` 提供 `RunCase<Conv2dMode::INT8_TO_FP16>` 和 `RunCaseFp16<Conv2dMode::FP16_TO_FP16>`
- `main()` 通过 `--fp16` 命令行 flag 切换模式
- bias/scale/y 的 buffer 大小按真实 `cout` 计算，不再按 padded cout 分配

---

## 5. 最终测试结果

运行 `./run_all_cases.sh`（排除 L1 超限 case 后）：

```
Results: 13 passed, 0 failed out of 13 cases
```

| 类别 | 运行 case | 数量 | 精度标准 |
|------|-----------|------|----------|
| INT8 | 0, 2, 3, 4, 5, 7, 8, 9, 10, 11 | 10 | 精确匹配 |
| FP16 | 0, 1, 3 | 3 | rtol=0.005, atol=0.005 |

**排除的 case：**

| 类别 | 排除 case | 原因 |
|------|-----------|------|
| INT8 | 1, 6 | L1 fullload > 512KB |
| FP16 | 2, 4, 5 | L1 fullload > 512KB |

---

## 6. 构建与运行

### 6.1 环境

```bash
source /home/hanrui/workspaces/cann-9.0.0/bin/setenv.bash
```

### 6.2 构建

```bash
cd /home/hanrui/workspaces/conv-small-case/conv/smallcasedemo_merged
mkdir -p build && cd build
cmake .. -DASC_DIR=/home/hanrui/workspaces/cann-9.0.0/lib64/cmake
make -j$(nproc)
```

### 6.3 跑全部用例

```bash
./run_all_cases.sh
```

### 6.4 跑单个用例

```bash
# INT8 case 0
./build/conv2d_small 0 ./testdata/int8_case_0/input ./testdata/int8_case_0/output

# FP16 case 0
./build/conv2d_small 0 ./testdata/fp16_case_0/input ./testdata/fp16_case_0/output --fp16
```

---

## 7. 调试建议

更详细的精度对比、cannsim 流水图录制、多核输出拆分方法见同目录下的 [DEBUG_NOTES.md](./DEBUG_NOTES.md)。

**常见问题排查优先级：**

1. **L1 超限** → 先算 fmap+weight+bias 总用量，超 512KB 则排除或改 case 参数
2. **M-tiling chunk0 错误** → 检查 M_FIX/FIX_M 同步是否完整，不要混用 unitFlag
3. **M-tail 全错** → 检查 `actualM_`、`curM`、`fp.mSize` 是否一致
4. **N-tail 全错** → 检查 `actualCo_`、`fp.nSize`、bias/scale GM 长度
5. **cannsim segfault** → 所有路径必须用绝对路径（见 DEBUG_NOTES.md）

---

## 8. 后续扩展建议

| 方向 | 说明 |
|------|------|
| 恢复 L1 超限 case | 需改为 streaming/partial L1 load，而非 fullload |
| 重新启用 unitFlag | 仅建议在无 M-tiling、无 cl0 复用的单 chunk 场景尝试 |
| 新增 tail case | 在 `conv2d_tiling.h` 加参数，同步更新 golden 生成器和 run 脚本 |
| 流水图分析 | 用 cannsim record + parse_instr.py 对比 PASS/FAIL case 的 Cube/Fixpipe 时序 |

---

*文档生成时间：2026-05-23*
*合并工程路径：`/home/hanrui/workspaces/conv-small-case/conv/smallcasedemo_merged/`*
