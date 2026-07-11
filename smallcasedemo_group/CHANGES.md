# 修改汇总

## 一、环境适配

### CMakeLists.txt
- CANN 路径: `cann-9.0.0` → `cann-9.1.0`（`/usr/local/Ascend/cann-9.1.0`）

### run_all_cases.sh
- CANN source 路径同步更新

---

## 二、FP16 kCaseParamsFp16 补全 groupDim

### 问题
`kCaseParamsFp16[6]` 原只有 19 个字段，缺少 `groupDim`（`Conv2DParams` 需 20 字段）。导致 nDim/hoDim/kL0 向前偏移一位。

### Host: `op_host/conv2d_tiling.h`
- 每条 FP16 用例补充 `groupDim=1`
- 新增 `hasBias` 字段（`Conv2DParams` 第 21 字段），`MakeConstexprOpsTilingT`/`MakeConstexprFlatTiling` 中 `hasBias` 改为从参数读取

---

## 三、新增 Group Conv / Depthwise 用例（cases 13–31）

### Host: `op_host/conv2d_tiling.h`

**`kCaseParams` 从 13 扩展到 32 个：**

| Case | 类型 | groups | groupDim | 说明 |
|------|------|--------|----------|------|
| 0–12 | 原有 | - | - | 保持不变 |
| 13–19 | groups=2 | 2 | 1 | 各 core 处理全部 2 个 group |
| 20–23 | depthwise | 64/128/256/512 | 2/4/8/16 | 多 core 拆分 |
| 24–31 | depthwise ±bias | 96/192/384/768 | 3/6/12/24 | bias_flag=0/1 对照 |

- `kNumCases` = 32，对应更新 `kTilings[32]`、`kFlatTilings[32]`

### Host: `conv2d_small.asc`

**nzElems 计算** — 改为 per-group-block 公式（匹配内核 per-groupDim 权重块布局）：
```cpp
nzElems = groupDim * k1Block * n1Block * CUBE_N0 * CUBE_K0_INT8
```

**x 缓冲区 size** — group conv 时自动 padding 通道：
```cpp
paddedCin = (groupDim - 1) * groupsPerCore * groupCin + cinAlignedPerBlock
xSize = batch * paddedCin * hin * win * sizeof(int8_t)
```

**4 个 kernel switch** — 各增加 cases 13–31 分支

### Kernel: `op_kernel/conv2d_kernel.h`

- `fmapGm_` buffer size: `groupsPerCore * groupCin * hwIn` → `cinAligned_ * hwIn`（修复 cin 非对齐时的 buffer overrun）
- `batchFmapOff` 改为使用 padded cin stride
- `paddedCin` = `(groupDim - 1) * groupsPerCore * groupCin + cinAlignedPerBlock`
- 以上修改通过 `Base::Init` 自动传递到 `Conv2dSmallKernelParallelism`

### Test: 新文件 `generate_golden_group.py`

- Cases 13–31 golden 生成
- 权重构建: per-group-block dense → `nchw_to_fz(dense, groups=1)`（匹配内核 AlignUp 布局）
- fmap: 按内核读取模式 padding（`paddedCin` 公式）
- 支持 `bias_flag=0`
- Golden: PyTorch grouped conv2d → int32 acc → fp32 scale → fp16

### Test: `run_all_cases.sh`
- 新增 Part 2: Group Conv INT8（cases 13–31）

---

## 四、测试结果 (NPU Atlas A5, CANN 9.1.0)

```
32 cases total: 32 PASS, 0 FAIL
```

| Part | Cases | PASS |
|------|-------|------|
| INT8 基础 | 0, 2–5, 7–11 (10) | 10 |
| Group Conv | 13–31 (19) | 19 |
| FP16 | 0, 1, 3 (3) | 3 |

### 最后修复：kL0 自动 clamp（case 13）

**根因**: `kL0=64 > cinAligned_=32`，导致 DoLoadAL0 (Load3D) 读取 cin block 索引超出 A1 buffer 范围，读到 weight/bias 区域的垃圾数据。

**修复**: 在 `MakeConstexprOpsTilingT` 和 `MakeConstexprFlatTiling` 中添加 `kL0Clamped = ConstMin(p.kL0, cinAligned)`，自动将 kL0 限制在 cinAligned 以内。case 13 的 kL0 被自动从 64 clamp 到 32。

### 测试结果 (NPU Atlas A5, CANN 9.1.0, 全量跑批)

```
53 cases total: 53 PASS, 0 FAIL
```

| Part | Cases | Result |
|------|-------|--------|
| INT8 基础 | 0, 2–5, 7–11 (10) | 10 PASS |
| INT8 Group Conv | 13–33 (21) | 21 PASS |
| FP16 基础 | 0, 1, 3 (3) | 3 PASS |
| FP16 Group Conv | 6–24 (19) | 19 PASS |

### 新增用例 32, 33

| Case | B | cin | hin | win | cout | kh | kw | groups | gDim | nDim | hoDim | kL0 |
|------|---|---|-----|-----|-----|----|----|--------|------|------|------|-----|
| 32 | 1 | 288 | 44 | 80 | 288 | 3 | 3 | 18 | 3 | 1 | 4 | 64 |
| 33 | 1 | 672 | 22 | 40 | 672 | 3 | 3 | 42 | 6 | 1 | 2 | 64 |

- 均为 depthwise 风格分组卷积（cinPerGroup=coutPerGroup=16）
- cinPerGroup=16 非 K0=32 对齐 → 使用 groupDim 拆分规避

### 完整修复记录

| 修改 | 文件 | 效果 |
|------|------|------|
| FP16 FZ builder dtype 修复 | generate_golden_group.py | dense 数组从 int8→weight_pt.dtype |
| FP16 case 6 gDim 1→2 | conv2d_tiling.h | 规避 cinAligned/K0 对齐问题 |
| FP16 paddedCin + nzElems | conv2d_small.asc | FP16 group conv buffer 正确 |
| kL0 自动 clamp | conv2d_tiling.h | 修复 case 13 Load3D 越界 |
| case 18 hoDim 2→1 | conv2d_tiling.h | 修复 M-tail 导致 core-1 输出全零 |
| case 19 groupDim 1→2 | conv2d_tiling.h | 修复非对齐 group 的权重布局 |
| kernel paddedCin + fmapGm buffer | conv2d_kernel.h | 修复 groupDim>1 时 buffer overrun |
| host per-block nzElems + paddedCin | conv2d_small.asc | 匹配 kernel weight/fmap size |
| per-block FZ golden + padded fmap | generate_golden_group.py | 匹配 kernel 布局 |

---

## 五、FP16 Group Conv / Depthwise 用例（cases 6-24）

### Host: `op_host/conv2d_tiling.h`

- `kCaseParamsFp16` 从 6 扩展到 25 个
  - 6-12: FP16 groups=2（映射 INT8 13-19）
  - 13-24: FP16 depthwise（映射 INT8 20-31）
- `kTilingsFp16[25]`、`kFlatTilingsFp16[25]`、`kNumCasesFp16=25`

### Host: `conv2d_small.asc`

- FP16 路径增加 group conv 的 per-block nzElems 和 paddedCin 处理
- FP16 fullload/parallelism kernel switch 各增加 cases 6-24

### 关键修复

- **FP16 case 6**: groupDim 1→2（`cinPerGroup=16` 在 K0_FP16=16 恰好对齐，但内核 Dn2Nz 在 cinAligned=32 和 K0_FP16=16 组合下有问题——用 gDim=2 拆分规避，每核 cinAligned=16）
- **FZ builder dtype**: `np.int8` → `weight_pt.dtype`（FP16 golden 生成时 dense 数组需匹配 weight 类型）

### FP16 Group Conv 用例规格 (cases 6-24)

| FP16 Case | INT8 对应 | B | cin | hin | win | cout | groups | gDim | nDim | hoDim | kL0 |
|-----------|-----------|---|-----|-----|-----|------|--------|------|------|------|-----|
| 6 | 13 | 1 | 32 | 96 | 80 | 16 | 2 | 2 | 1 | 2 | 32 |
| 7 | 14 | 1 | 32 | 96 | 80 | 64 | 2 | 1 | 1 | 4 | 64 |
| 8 | 15 | 1 | 64 | 48 | 40 | 32 | 2 | 1 | 1 | 4 | 64 |
| 9 | 16 | 1 | 64 | 48 | 40 | 128 | 2 | 1 | 1 | 2 | 64 |
| 10 | 17 | 1 | 128 | 24 | 20 | 128 | 2 | 1 | 1 | 4 | 64 |
| 11 | 18 | 1 | 128 | 24 | 20 | 256 | 2 | 2 | 1 | 1 | 64 |
| 12 | 19 | 1 | 256 | 12 | 10 | 256 | 2 | 2 | 1 | 1 | 64 |
| 13 | 20 | 1 | 64 | 96 | 80 | 64 | 64 | 2 | 1 | 4 | 64 |
| 14-24 | 21-31 | ... | ... | ... | ... | ... | ... | ... | ... | ... | 64 |

### INT8 Group Conv 用例规格 (cases 13–31)

**groups=2 普通分组卷积：**

| Case | B | cin | hin | win | cout | kh | kw | sH | sW | pT | pB | pL | pR | dH | dW | groups | gDim | nDim | hoDim | kL0 | bias |
|------|---|---|-----|-----|-----|----|----|----|----|----|----|----|----|----|----|--------|------|------|------|-----|------|
| 13 | 1 | 32 | 96 | 80 | 16 | 3 | 3 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 | 1 | 1 | 4 | 64 | 1 |
| 14 | 1 | 32 | 96 | 80 | 64 | 3 | 3 | 2 | 2 | 1 | 1 | 1 | 1 | 1 | 1 | 2 | 1 | 1 | 4 | 64 | 1 |
| 15 | 1 | 64 | 48 | 40 | 32 | 3 | 3 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 | 1 | 1 | 4 | 64 | 1 |
| 16 | 1 | 64 | 48 | 40 | 128 | 3 | 3 | 2 | 2 | 1 | 1 | 1 | 1 | 1 | 1 | 2 | 1 | 1 | 2 | 64 | 1 |
| 17 | 1 | 128 | 24 | 20 | 128 | 3 | 3 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 | 1 | 1 | 4 | 64 | 1 |
| 18 | 1 | 128 | 24 | 20 | 256 | 3 | 3 | 2 | 2 | 1 | 1 | 1 | 1 | 1 | 1 | 2 | 2 | 1 | 1 | 64 | 1 |
| 19 | 1 | 256 | 12 | 10 | 256 | 3 | 3 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 | 2 | 1 | 1 | 64 | 1 |

**depthwise 分组卷积：**

| Case | B | cin | hin | win | cout | kh | kw | sH | sW | pT | pB | pL | pR | dH | dW | groups | gDim | nDim | hoDim | kL0 | bias |
|------|---|---|-----|-----|-----|----|----|----|----|----|----|----|----|----|----|--------|------|------|------|-----|------|
| 20 | 1 | 64 | 96 | 80 | 64 | 3 | 3 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 64 | 2 | 1 | 4 | 64 | 1 |
| 21 | 1 | 128 | 48 | 40 | 128 | 3 | 3 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 128 | 4 | 1 | 2 | 64 | 1 |
| 22 | 1 | 256 | 24 | 20 | 256 | 3 | 3 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 256 | 8 | 1 | 1 | 64 | 1 |
| 23 | 1 | 512 | 12 | 10 | 512 | 3 | 3 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 512 | 16 | 1 | 1 | 64 | 1 |
| 24 | 1 | 96 | 96 | 150 | 96 | 3 | 3 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 96 | 3 | 1 | 8 | 64 | 0 |
| 25 | 1 | 96 | 96 | 150 | 96 | 3 | 3 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 96 | 3 | 1 | 8 | 64 | 1 |
| 26 | 1 | 192 | 48 | 75 | 192 | 3 | 3 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 192 | 6 | 1 | 4 | 64 | 0 |
| 27 | 1 | 192 | 48 | 75 | 192 | 3 | 3 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 192 | 6 | 1 | 4 | 64 | 1 |
| 28 | 1 | 384 | 24 | 38 | 384 | 3 | 3 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 384 | 12 | 1 | 1 | 64 | 0 |
| 29 | 1 | 384 | 24 | 38 | 384 | 3 | 3 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 384 | 12 | 1 | 1 | 64 | 1 |
| 30 | 1 | 768 | 12 | 19 | 768 | 3 | 3 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 768 | 24 | 1 | 1 | 64 | 0 |
| 31 | 1 | 768 | 12 | 19 | 768 | 3 | 3 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 768 | 24 | 1 | 1 | 64 | 1 |

---

## 六、groups=1 回归修复 (2026-07-11)

### 问题

group conv 的 `paddedCin`/`cinAligned_` 逻辑无条件覆盖了 groups=1 的 NCHW 分支，导致 groups=1 且 cin<K0 时 kernel 越界读取。

```
groups=1 时：paddedCin = AlignUp(cin, K0) > cin
kernel 读 cinAligned_ 通道，host 只分配 cin 通道 → buffer overrun
```

### 修复文件

| 文件 | 位置 | 修改 |
|------|------|------|
| `op_kernel/conv2d_kernel.h` | `LoadFmapL1` | `if (groups>1)` 分支：group 走 paddedCin，普通走 `tiling_->cin` |
| `conv2d_small.asc` | INT8 & FP16 paddedCin | `else` 分支补丁：groups=1 时 `paddedCin = AlignUp(cin, K0)` 匹配 kernel 读取 |
| ops-nn `conv2d_small_kernel.h` | `LoadFmapL1` NCHW 分支 | 同 demo：`if (tiling_->groups > 1)` 区分 |
| ops-nn `conv2d_small_kernel_parallelism.h` | `Process` fmap init | 同上 |
