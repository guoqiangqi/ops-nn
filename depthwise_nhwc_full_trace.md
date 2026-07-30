# Depthwise NHWC 全流程计算追踪与指令分析

> 测试用例：groups=32, cin=32, cout=32, kh=kw=3, hin=win=16, pad=1, stride=1, dilation=1, fp16
> 分析对象：`conv/conv2d_v2/op_kernel/arch35/conv2d_v2_depthwise_simplify.h`
> 结构体来源：CANN SDK `kernel_struct_data_copy.h`、`kernel_struct_fixpipe.h`
> 关键常量：K0_VAL=16 (fp16), GN0=16
> 日期：2026-07-25

---

## 1. Tiling 参数推导

| 变量 | 值 | 推导 |
|---|---|---|
| `ciPerGroup` | 1 | cin/groups = 32/32 |
| `coPerGroup` | 1 | cout/groups = 32/32 |
| `enlarge` | 16 | min(Lcm(1×16)/1, 32) = min(16, 32) |
| `cinOpt` | 16 | ciPerGroup × enlarge = 1×16 |
| `coutOpt` | 16 | coPerGroup × enlarge = 1×16 |
| `groupOpt` | 2 | CeilDiv(32, 16) = 2 |
| `enlargeTail` | 0 | 32 % 16 = 0 |
| `khkw` | 9 | 3×3 |
| `cinAligned_` | 16 | GAlignUp(16, 16) |
| `kUbSize_` | 144 | cinAligned_ × khkw = 16×9 |
| `kTotal_` | 144 | = kUbSize_ |
| `K1` | 9 | CeilDiv(144, 16) |
| `N1` | 1 | CeilDiv(16, 16) |
| `nzBufElems_` | 2304 | K1×N1×GN0×K0 = 9×1×16×16 |
| `co1Opt` | 1 | CeilDiv(coutOpt, GN0) = CeilDiv(16,16) |
| `coOptAlign` | 16 | co1Opt × GN0 = 1×16 |
| `coPerReg` | 8 | GN0 / G_CO0_LOOP_TIMES = 16/2 |
| `ciLoopTimes` | 1 | CeilDiv(cinAligned_, K0_VAL) = CeilDiv(16,16) |
| `coLoopTimes` | 2 | co1Opt × G_CO0_LOOP_TIMES = 1×2 |
| `khkwLoopTimes` | 9 | khkw |
| `repeatTimes` | 7 | G_REG_SIZE/sizeof(uint16_t)/K0_VAL - 1 = 256/2/16 - 1 |

---

## 2. GM 数据布局

### fmap NHWC: `[N=1, H=16, W=16, C=32]`，共 8192 元素

```
element(h, w, c) → GM offset = h×16×32 + w×32 + c = h×512 + w×32 + c
```

### weight HWCN: `[Kh=3, Kw=3, Ci=1, Co=32]`，共 288 元素

```
element(kh, kw, ci, co) → GM offset = kh×3×1×32 + kw×1×32 + ci×32 + co = kh×96 + kw×32 + co
```

### output NHWC: `[N=1, H=16, W=16, C=32]`，共 8192 元素

```
element(ho, wo, co) → GM offset = ho×16×32 + wo×32 + co = ho×512 + wo×32 + co
```

### weight HWCN 数据排列（前 64 元素）

```
offset  0-15:  kh0,kw0,ci0,co0-15    ← opt group 0 (Co 0-15) at khkw=0
offset 16-31:  kh0,kw0,ci0,co16-31   ← opt group 1 (Co 16-31) at khkw=0
offset 32-47:  kh0,kw1,ci0,co0-15    ← opt group 0 at khkw=1
offset 48-63:  kh0,kw1,ci0,co16-31   ← opt group 1 at khkw=1
...
offset 256-271: kh2,kw2,ci0,co0-15   ← opt group 0 at khkw=8
offset 272-287: kh2,kw2,ci0,co16-31  ← opt group 1 at khkw=8
```

> **关键**：opt group 0 和 opt group 1 的数据在 GM 中**交织**排列，每个 khkw 位置先存 co0-15 再存 co16-31。

---

## 3. Init 阶段（一次性，`:217-220`）

| 变量 | 值 | 公式 |
|---|---|---|
| `fmBatchStride_` | 8192 | cin × hwIn = 32 × 256 |
| `outBatchStride_` | 8192 | cout × hwOut = 32 × 256 |

---

## 4. SetupGroup 阶段

### 4.1 g=0（第一个 opt group，Co 0-15）

```
enlargeActual_ = 16
```

| 变量 | NCHW 值 | NHWC 值（修复后） | 修复前 NHWC 值 | 代码行 |
|---|---|---|---|---|
| `fmGroupOff_` | 0 | 0 | 0 | `:274/277` |
| `outGroupOff_` | 0 | 0 | 0 | `:275/278` |
| `filterGroupOff_` | 0 | 0 | 0 | `:280/282` |
| `biasGroupOff_` | 0 | 0 | 0 | `:283` |

> g=0 时三种值都为 0，无差异。

`filterGm_` 设置：

| | NCHW | NHWC 修复后 | 修复前 |
|---|---|---|---|
| offset | 0 | 0 | 0 |
| length | 144 (compactChunkSize) | 288 (`(cin/groups)×cout×khkw = 1×32×9`) | 144 |

### 4.2 g=1（第二个 opt group，Co 16-31）

```
enlargeActual_ = 16
```

| 变量 | NCHW 值 | NHWC 值（修复后） | 修复前 NHWC 值 | 差异 |
|---|---|---|---|---|
| `fmGroupOff_` | 4096 (1×16×256) | **16** (1×16) | 16 | ✅ 一致 |
| `outGroupOff_` | 4096 | **16** | 16 | ✅ 一致 |
| `filterGroupOff_` | 144 (1×16×1×1×9) | **16** (1×16) | **144** | ❌ 修复前=144，应为16 |
| `biasGroupOff_` | 16 | 16 | 16 | ✅ |

**g=1 filterGroupOff_ 验证**：

```
HWCN weight [3,3,1,32]:
  opt group 1 (Co 16-31) 在 GM 中的起始位置:
  kh0,kw0,ci0,co16 → offset = 0×96 + 0×32 + 0×32 + 16 = 16

修复后: filterGroupOff_ = 1 × coutOpt = 1 × 16 = 16 → 指向 rawFilter_[16] ✅
修复前: filterGroupOff_ = 1 × 16 × 1 × 1 × 9 = 144 → 指向 rawFilter_[144] ❌
  rawFilter_[144] = kh1,kw1,ci0,co16 (完全错误的位置!)
```

`filterGm_` 设置（g=1）：

| | NCHW | NHWC 修复后 |
|---|---|---|
| offset | 144 | 16 |
| length | 144 | 288 |

**NHWC g=1 最大访问 offset 验证**：
```
filterGm_ = rawFilter_[16], length=288
MultiCopy LOOP2=8: srcStride[2] = (cin/groups)×cout = 1×32 = 32
  → filterGm_[8×32 + 0..15] = filterGm_[256..271]
  → rawFilter_[16+256..16+271] = rawFilter_[272..287]
  = kh2,kw2,ci0,co16-31 ✅ (最后一个 khkw 位置)
max access = 271 < 288 (length) ✅
```

### 4.3 其他 SetupGroup 变量（两 g 相同）

| 变量 | 值 | 公式 |
|---|---|---|
| `actualCin` | 16 | enlargeActual_ × (cin/groups) = 16×1 |
| `cinAligned_` | 16 | GAlignUp(16, 16) |
| `kTotal_` | 144 | cinAligned_ × khkw = 16×9 |
| `kUbSize_` | 144 | = kTotal_ |

### 4.4 对应二进制指令

SetupGroup 是纯标量计算，**不产生 NPU 指令**。结果存入类成员变量供后续函数使用。

---

## 5. Process AIV — MultiCopy（权重 GM→UB ND）

### 5.1 NHWC MultiCopy 参数

```
coOpt = enlargeActual_ × (cout/groups) = 16 × 1 = 16
```

| 字段 | 修复后值 | 修复前值 | 正确值 | 代码行 |
|---|---|---|---|---|
| LOOP0 `loopSize` | 16 (Co) | 16 | 16 | `:341` |
| LOOP0 `srcStride` | 1 | 1 | 1 | `:342` |
| LOOP0 `dstStride` | 1 | 1 | 1 | `:343` |
| LOOP1 `loopSize` | 1 (Ci) | 1 | 1 | `:344` |
| LOOP1 `srcStride` | **32** (t.cout) | **16** (coOpt) | **32** | `:345` ❌修复前 |
| LOOP1 `dstStride` | 16 (coOptAlign) | 16 | 16 | `:346` |
| LOOP2 `loopSize` | 9 (khkw) | 9 | 9 | `:347` |
| LOOP2 `srcStride` | **32** ((cin/groups)×cout) | **16** (coOpt×(cin/groups)) | **32** | `:348` ❌修复前 |
| LOOP2 `dstStride` | 144 (coOptAlign×cinAligned_) | 144 | 144 | `:349` |

### 5.2 g=0 逐步读取（从 filterGm_[0] = rawFilter_[0]）

**修复后（srcStride[1]=32, srcStride[2]=32）**：

| LOOP2 (khkw) | LOOP1 (ci) | LOOP0 (co) | filterGm_ offset | rawFilter_ offset | HWCN 元素 | UB ND offset |
|---|---|---|---|---|---|---|
| 0 (kh0,kw0) | 0 | 0-15 | 0-15 | 0-15 | kh0,kw0,ci0,co0-15 | 0-15 |
| 1 (kh0,kw1) | 0 | 0-15 | 32-47 | 32-47 | kh0,kw1,ci0,co0-15 | 16-31 |
| 2 (kh0,kw2) | 0 | 0-15 | 64-79 | 64-79 | kh0,kw2,ci0,co0-15 | 32-47 |
| 3 (kh1,kw0) | 0 | 0-15 | 96-111 | 96-111 | kh1,kw0,ci0,co0-15 | 48-63 |
| 4 (kh1,kw1) | 0 | 0-15 | 128-143 | 128-143 | kh1,kw1,ci0,co0-15 | 64-79 |
| 5 (kh1,kw2) | 0 | 0-15 | 160-175 | 160-175 | kh1,kw2,ci0,co0-15 | 80-95 |
| 6 (kh2,kw0) | 0 | 0-15 | 192-207 | 192-207 | kh2,kw0,ci0,co0-15 | 96-111 |
| 7 (kh2,kw1) | 0 | 0-15 | 224-239 | 224-239 | kh2,kw1,ci0,co0-15 | 112-127 |
| 8 (kh2,kw2) | 0 | 0-15 | 256-271 | 256-271 | kh2,kw2,ci0,co0-15 | 128-143 |

**UB ND 布局**: `[khkw=9][Ci=1][Co=16]` = 144 元素

```
ND[0..15]   = kh0,kw0,co0-15
ND[16..31]  = kh0,kw1,co0-15
ND[32..47]  = kh0,kw2,co0-15
...
ND[128..143] = kh2,kw2,co0-15
```

**修复前（srcStride[1]=16, srcStride[2]=16）**：

| LOOP2 (khkw) | filterGm_ offset | rawFilter_ offset | HWCN 元素 | 正确元素 | 正确? |
|---|---|---|---|---|---|
| 0 (kh0,kw0) | 0-15 | 0-15 | kh0,kw0,ci0,co0-15 | kh0,kw0,co0-15 | ✅ 巧合正确 |
| 1 (kh0,kw1) | 16-31 | 16-31 | kh0,kw0,ci0,co16-31 | kh0,kw1,co0-15 | ❌ 读到了 opt group 1 的数据! |
| 2 (kh0,kw2) | 32-47 | 32-47 | kh0,kw1,ci0,co0-15 | kh0,kw2,co0-15 | ❌ 读到了 kw1 的数据! |

### 5.3 g=1 逐步读取（从 filterGm_[0] = rawFilter_[16]，修复后）

| LOOP2 (khkw) | filterGm_ offset | rawFilter_ offset | HWCN 元素 | UB ND offset |
|---|---|---|---|---|
| 0 (kh0,kw0) | 0-15 | 16-31 | kh0,kw0,ci0,co16-31 | 0-15 |
| 1 (kh0,kw1) | 32-47 | 48-63 | kh0,kw1,ci0,co16-31 | 16-31 |
| 2 (kh0,kw2) | 64-79 | 80-95 | kh0,kw2,ci0,co16-31 | 32-47 |
| 3 (kh1,kw0) | 96-111 | 112-127 | kh1,kw0,ci0,co16-31 | 48-63 |
| ... | ... | ... | ... | ... |
| 8 (kh2,kw2) | 256-271 | 272-287 | kh2,kw2,ci0,co16-31 | 128-143 |

### 5.4 对应二进制指令

```
DataCopy<DTYPE, G_NDDMA_DIMS, kDefaultMultiCopyConfig>(ubNd, filterGm_[0], copyParams)
```

→ **NPU 指令**: `DataCopy`（MTE2 管线，3D NdDma 模式）

NDMA 引擎根据 `MultiCopyLoopInfo<3>` 的 3 层循环展开为硬件 DMA 描述符：
- LOOP0（最内层）：连续搬 16 个 fp16 = 32 字节 = 1 个 BLOCK
- LOOP1（中层）：跳 srcStride=32 个元素 = 64 字节到下一个 Ci
- LOOP2（最外层）：跳 srcStride=32 个元素 = 64 字节到下一个 khkw

硬件行为：`for khkw { for ci { DMA 16 elements (1 block) } }`，每次 DMA 后 src 指针自动加 srcStride。

---

## 6. Process AIV — SetIndex（gather 索引表）

### 6.1 NHWC 参数

| 参数 | 修复后值 | 修复前值 | 正确值 | 代码行 |
|---|---|---|---|---|
| `gatherStep` | **1** | **16** (coOptAlign) | **1** | `:491` |
| `nStride` | **144** (kUbSize_) | **1** | **144** | `:505` |

### 6.2 索引表计算

索引表共 128 个 uint16 值，分 8 组（repeatTimes=7），每组 16 个。

**修复后（gatherStep=1, nStride=144）**：

```
第 1 组 (K0 块 0): [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
第 2 组 (K0 块 1): [144, 145, 146, ..., 159]     ← +nStride=144
第 3 组 (K0 块 2): [288, 289, 290, ..., 303]     ← +144
...
第 8 组:           [1008, 1009, ..., 1023]
```

> 第 1 组 = ND[0..15] = kh0,kw0,co0-15 = 16 个 enlarge 的 khkw=0 值 ✅
> 第 2-8 组 = offset ≥ 144 → 超出 ND 数据 → 读零（padding）✅

**修复前（gatherStep=16, nStride=1）**：

```
第 1 组: [0, 16, 32, 48, 64, 80, 96, 112, 128, 144, 160, 176, 192, 208, 224, 240]
```

> 索引 0-8 = ND[0,16,32,...,128] = kh0,kw0,co0 + kh0,kw1,co0 + ... + kh2,kw2,co0
> → 跨越 khkw 维度，收集了 9 个 khkw 位置的 co0（只有 9 个有效，索引 9-15 超出 144 → 读零）
> ❌ K0 块应为 16 个 enlarge(co) 值，不是 16 个 khkw 值

### 6.3 索引表生成流程

```cpp
// 1. 填充第一组 K0_VAL=16 个值（S 管线标量写）
curValue = 0;
for (idx = 0; idx < 16; idx++) {
    indexTensor[idx] = curValue;   // [0, 1, 2, ..., 15]
    curValue += gatherStep;         // += 1
}

// 2. 同步 S→V
SetFlag<HardEvent::S_V>(EVENT_ID0);
WaitFlag<HardEvent::S_V>(EVENT_ID0);

// 3. 加载第一组到寄存器（V 管线）
MicroAPI::DataCopy<IndexT>(indexReg, indexAddr);

// 4. 递推 7 组（V 管线向量加 + 向量存）
for (repeat = 0; repeat < 7; repeat++) {
    MicroAPI::Adds<IndexT>(indexReg, indexReg, nStride=144, maskReg);
    // 第 2 组 = [144, 145, ..., 159]
    MicroAPI::DataCopy<IndexT>(indexAddr + dstOffset, indexReg, maskReg);
    dstOffset += 16;
}
```

### 6.4 对应二进制指令

| 操作 | NPU 管线 | 指令 | 说明 |
|---|---|---|---|
| `SetValue` × 16 | S（标量） | 标量写 UB | 逐个写入 16 个索引值 |
| `SetFlag/WaitFlag S_V` | 同步 | 事件同步 | S 管线到 V 管线同步 |
| `DataCopy<IndexT>` | V（向量） | 向量加载 | 从 UB 加载 16 个索引到寄存器 |
| `Adds<IndexT>` × 7 | V（向量） | 向量加法 | 寄存器内所有元素 +nStride |
| `DataCopy<IndexT>` × 7 | V（向量） | 向量存储 | 寄存器写回 UB |

---

## 7. Process AIV — TransWeightNd2Nz（gather ND→NZ）

### 7.1 NHWC src strides

| 参数 | 修复后值 | 修复前值 | 正确值 | 代码行 |
|---|---|---|---|---|
| `srcCiStride` | **16** (coOptAlign×(cin/groups)) | **256** (coOptAlign×K0_VAL) | **16** | `:536` |
| `srcKhKwStride` | **16** (coOptAlign×(cin/groups)) | **256** (coOptAlign×cinAligned_) | **16** | `:537` |
| `srcCoStride` | **1152** (coPerReg×kUbSize_) | **8** (coPerReg) | **1152** | `:538` |

> `ciLoopTimes=1`，srcCiStride 不影响结果（ci1OptIndex 只有 0）。

### 7.2 dst strides（两路径相同，归一化）

| 参数 | 值 | 公式 |
|---|---|---|
| `dstCiStride` | 2304 | khkw × K0 × coOptAlign = 9×16×16 |
| `dstKhKwStride` | 256 | K0 × coOptAlign = 16×16 |
| `dstCoStride` | 128 | coPerReg × K0 = 8×16 |

### 7.3 逐步 gather（g=0）

循环结构：
```
for ci1OptIndex=0 (1 次):
  for khkwIndex=0..8 (9 次):
    for coOptIndex=0..1 (2 次):
      srcOffset = ci×srcCiStride + khkw×srcKhKwStride + coOpt×srcCoStride
      dstOffset = ci×dstCiStride + khkw×dstKhKwStride + coOpt×dstCoStride
      DataCopyGather(gatherReg, srcAddr + srcOffset, indexReg)
      DataCopy(dstAddr + dstOffset, gatherReg)
```

**khkwIndex=0, coOptIndex=0**:
```
srcOffset = 0×16 + 0×16 + 0×1152 = 0
gather indices: [0, 1, 2, ..., 15]
reads ND[0+0, 0+1, ..., 0+15] = ND[0..15] = kh0,kw0,co0-15
→ K0 块 = 16 个 enlarge(co) 值 at khkw=0 ✅

dstOffset = 0×2304 + 0×256 + 0×128 = 0
writes NZ[0..15]
```

**khkwIndex=0, coOptIndex=1**:
```
srcOffset = 0×16 + 0×16 + 1×1152 = 1152
gather indices: [1152, 1153, ..., 1167]
1152 > 144 (ND data size) → reads ZEROS ✅ (N padding)

dstOffset = 0×2304 + 0×256 + 1×128 = 128
writes NZ[128..143] = zeros (padding for N0 alignment)
```

**khkwIndex=1, coOptIndex=0**:
```
srcOffset = 0×16 + 1×16 + 0×1152 = 16
gather indices: [16, 17, ..., 31]
reads ND[16+0, 16+1, ..., 16+15] = ND[16..31] = kh0,kw1,co0-15 ✅

dstOffset = 0×2304 + 1×256 + 0×128 = 256
writes NZ[256..271]
```

**修复前验证（srcCoStride=8, gatherStep=16）**：

```
khkwIndex=0, coOptIndex=0:
  srcOffset = 0 + 0 + 0×8 = 0
  indices: [0, 16, 32, 48, 64, 80, 96, 112, 128, 144, 160, 176, 192, 208, 224, 240]
  reads ND[0, 16, 32, ..., 240]
  = kh0kw0co0, kh0kw1co0, kh0kw2co0, kh1kw0co0, ..., kh2kw2co0, ZERO, ZERO, ...
  → 9 个 khkw 位置的 co0 + 7 个零 ❌ (应为 16 个 co 值 at khkw=0)

khkwIndex=0, coOptIndex=1:
  srcOffset = 0 + 0 + 1×8 = 8
  indices: [8, 24, 40, 56, 72, 88, 104, 120, 136, 152, ...]
  reads ND[8, 24, 40, ...]
  = kh0kw0co8, kh0kw1co8, kh0kw2co8, ..., ZERO, ...
  → 混杂了不同 khkw 位置的 co8 ❌ (应为全零 padding)
```

### 7.4 对应二进制指令

| 操作 | NPU 管线 | 指令 | 说明 |
|---|---|---|---|
| `DataCopyGather<DTYPE>` | V（向量） | `DataCopyGather` | 按索引表从 UB ND 区取散列数据到寄存器 |
| `DataCopy<DTYPE>` | V（向量） | `DataCopy V→UB` | 寄存器数据写回 UB NZ 区 |

`DataCopyGather` 硬件行为：
1. 加载索引表到 gather 地址生成器
2. 对每个索引 `idx[i]`，从 `srcAddr[srcOffset + idx[i]]` 读取一个元素
3. 将 K0_VAL=16 个元素拼成一个寄存器向量
4. 输出到 `dstAddr[dstOffset]`（连续 16 个位置）

---

## 8. Process AIV — UB→BL1 DataCopy（两路径相同）

### 8.1 参数

```
blockCount = kTotal_ / K0_VAL = 144 / 16 = 9
blockLen = co1Opt × GN0 × K0_VAL × sizeof(fp16) / BLOCK_BYTES
         = 1 × 16 × 16 × 2 / 32 = 16 (blocks)
srcStride = 0, dstStride = 0 (连续整块搬)
```

### 8.2 对应二进制指令

```
DataCopy(bl1, ubNz, nzCp)
```

→ **NPU 指令**: `DataCopy`（MTE3 管线，UB→L1 跨核搬运）

搬运 9 个 block，每 block 16×32B=512B，共 9×512=4608B = 2304 个 fp16 = `nzBufElems_`。

---

## 9. Process AIC — LoadAL1（fmap GM→AL1）

### 9.1 NHWC 参数

```
Nd2NzParams:
  ndNum = 1
  nValue = curHiLoadL1_ × orgWin_     (如 curHi=3, orgWin=16 → 48)
  dValue = enlargeActual_ × (cin/groups) = 16 × 1 = 16
  srcNdMatrixStride = 0
  srcDValue = t.cin = 32              ← NHWC: 空间位置间 stride = cin
  dstNzC0Stride = curHiLoadL1_ × orgWin_ = 48
  dstNzNStride = 1
  dstNzMatrixStride = 0
  gmOff = hiLoadStart_ × t.win × t.cin = hiLoadStart_ × 16 × 32
```

### 9.2 g=0 逐步读取（hiLoadStart_=0, curHi=3）

```
fmapGm_ = rawX_[0] (fmGroupOff_=0, fmBase=0)
gmOff = 0 × 16 × 32 = 0

从 rawX_[0] 读取 48 个空间位置 × 16 个通道 = 768 元素:

位置 0 (h=0,w=0): rawX_[0×32+0..15] = rawX_[0..15] = c0-15 at (0,0) ✅
位置 1 (h=0,w=1): rawX_[1×32+0..15] = rawX_[32..47] = c0-15 at (0,1) ✅ (跳 32=cin)
位置 2 (h=0,w=2): rawX_[2×32+0..15] = rawX_[64..79] = c0-15 at (0,2) ✅
...
位置 16 (h=1,w=0): rawX_[16×32+0..15] = rawX_[512..527] = c0-15 at (1,0) ✅
...
位置 47 (h=2,w=15): rawX_[47×32+0..15] = rawX_[1504..1519] = c0-15 at (2,15) ✅
```

### 9.3 g=1 逐步读取

```
fmBase = 0 × 8192 + 16 = 16
fmapGm_ = rawX_[16]

位置 0 (h=0,w=0): rawX_[16+0..15] = rawX_[16..31] = c16-31 at (0,0) ✅
位置 1 (h=0,w=1): rawX_[16+32..47] = rawX_[48..63] = c16-31 at (0,1) ✅ (跳 32=cin)
...
```

### 9.4 对应二进制指令

```
DataCopy(al1Dst, fmapGm_[gmOff], p)  with Nd2NzParams
```

→ **NPU 指令**: `DataCopy`（MTE2 管线，Nd2Nz 模式）

Nd2Nz 硬件引擎行为：
- 源布局：`[N=空间位置][D=通道]`，N 间 stride=srcDValue=32（cin），D 内连续
- 目标布局：NZ `[D0=K0=16][N]`，D0 间 stride=dstNzC0Stride=48，N 间 stride=dstNzNStride=1
- 每次读 dValue=16 个 D 元素（连续），跳 srcDValue=32 到下一个 N

---

## 10. Process AIC — DoCopyOut（L0C→GM Fixpipe）

### 10.1 NHWC 参数（修复后）

```
outOff = mGlobal × t.cout + nStart

FixpipeParamsC310<CO2Layout::ROW_MAJOR>:
  nSize = curN (如 16)
  mSize = curM (如 16)
  srcStride = mAligned (如 16)
  dstStride = t.cout = 32
  quantPre = F322F16 (fp16)
  deqScalar = FP32_ONE_BITS
  reluEn = false
  params.ndNum = 1
  params.srcNdStride = 0    ← 修复后
  params.dstNdStride = 0    ← 修复后
```

### 10.2 g=0 逐步输出（mGlobal=0, nStart=0）

```
outputGm_ = rawY_[0] (outGroupOff_=0, outBase=0)
outOff = 0 × 32 + 0 = 0

Fixpipe(outputGm_[0], cl0, fp)

L0C NZ → GM ROW_MAJOR [M][N]:
  rawY_[0]  = output(ho=0, wo=0, co=0)
  rawY_[1]  = output(ho=0, wo=0, co=1)
  ...
  rawY_[15] = output(ho=0, wo=0, co=15)
  rawY_[32] = output(ho=0, wo=1, co=0)    ← dstStride=32=cout
  rawY_[33] = output(ho=0, wo=1, co=1)
  ...
  rawY_[47] = output(ho=0, wo=1, co=15)
  rawY_[64] = output(ho=0, wo=2, co=0)    ← 2×32=64
  ...
```

### 10.3 g=1 逐步输出

```
outBase = 0 × 8192 + 16 = 16
outputGm_ = rawY_[16]

outOff = mGlobal × 32 + 0
  rawY_[16] = output(ho=0, wo=0, co=16)   ← opt group 1 的 co16-31
  rawY_[17] = output(ho=0, wo=0, co=17)
  ...
  rawY_[31] = output(ho=0, wo=0, co=31)
  rawY_[48] = output(ho=0, wo=1, co=16)   ← 16 + 32 = 48
  ...
```

### 10.4 对应二进制指令

```
Fixpipe<DTYPE, L0cT, CFG_ROW_MAJOR>(outputGm_[outOff], cl0, fp)
```

→ **NPU 指令**: `Fixpipe`（FIX 管线，NZ→ND ROW_MAJOR 模式）

Fixpipe 硬件引擎行为：
- 源布局：L0C NZ `[N0=16][M]`
- 目标布局：GM 行主序 `[M][N]`
- 每行 N=nSize 个元素，行间 stride=dstStride=32（cout）
- `ndNum=1`：单矩阵，srcNdStride/dstNdStride 不生效

---

## 11. 适配点 → 二进制指令映射汇总

| # | 适配点 | 代码函数 | NPU 管线 | 二进制指令 | NHWC 修复内容 |
|---|---|---|---|---|---|
| 1 | SetupGroup | 纯标量计算 | — | （无指令） | `filterGroupOff_=g×coutOpt`, `filterGm_ length=(cin/groups)×cout×khkw` |
| 2 | LoadAL1 | `DataCopy(Nd2NzParams)` | MTE2 | `DataCopy Nd2Nz` | `srcDValue=cin`, `gmOff=hiLoad×win×cin` |
| 3 | MultiCopy weight | `DataCopy(MultiCopyParams)` | MTE2 | `DataCopy NdDma 3D` | `srcStride[1]=cout`, `srcStride[2]=(cin/groups)×cout` |
| 4 | SetIndex | `SetValue`+`Adds`+`DataCopy` | S→V | 标量写+向量加+向量存 | `gatherStep=1`, `nStride=kUbSize_` |
| 5 | TransWeightNd2Nz | `DataCopyGather`+`DataCopy` | V | `DataCopyGather`+`DataCopy V→UB` | `srcCoStride=coPerReg×kUbSize_`, `srcCiStride=coOptAlign×ciPerGroup`, `srcKhKwStride=coOptAlign×ciPerGroup` |
| 6 | UB→BL1 | `DataCopy(DataCopyParams)` | MTE3 | `DataCopy UB→L1` | 无修改（归一化） |
| 7 | DoCopyOut | `Fixpipe(CFG_ROW_MAJOR)` | FIX | `Fixpipe NZ→ND` | `outOff=m×cout+n`, `dstStride=cout`, `srcNdStride=0`, `dstNdStride=0` |

---

## 12. Bug 影响矩阵（groups=32 场景）

| Bug | g=0 是否触发 | g=1 是否触发 | 根因 | 影响的指令 |
|---|---|---|---|---|
| Bug 1 (filterGroupOff_) | ❌ 偏移=0 | ✅ 144 vs 16 | HWCN 数据交织，组偏移应跳 Co 维 | `DataCopy NdDma`（MultiCopy 读错误 GM 位置） |
| Bug 2 (srcStride) | ❌ Ci=1 不迭代 | ✅ 叠加 Bug 1 | srcStride 用局部 coOpt 而非全局 cout | `DataCopy NdDma`（DMA 描述符 stride 错误） |
| Bug 3 (gatherStep) | ✅ 触发 | ✅ 触发 | K0 块跨 khkw 而非 enlarge(Co) | `DataCopyGather`（gather 索引错误） |
| Bug 4 (srcCoStride) | ✅ 触发 | ✅ 触发 | coOpt=1 读实际数据而非 padding | `DataCopyGather`（srcOffset 8 落在实际数据中） |
| Bug 5 (srcCiStride/srcKhKwStride) | ❌ ciLoop=1 | ❌ ciLoop=1 | ciLoopTimes=1 时不影响 | （不影响 depthwise） |

### 关键结论

- **Bug 3+4 导致所有 NHWC 用例失败**（含 g=0, groupOpt=1, stride=1）
- **Bug 1+2 额外导致 groupOpt>1 的 NHWC 用例失败**
- **Bug 5 在 depthwise 场景不影响**（ciLoopTimes=1），但非 depthwise 可能触发

---

## 13. 仿真调试断点设置

在 950 服务器上用仿真器运行 groups=32 用例，在以下位置设断点检查：

| 断点位置 | 函数 | 代码行 | 检查内容 | 期望值（g=0, khkw=0） | 修复前值 |
|---|---|---|---|---|---|
| SetupGroup 返回 | `:294` | `filterGroupOff_` (g=1) | 16 | 144 ❌ |
| MultiCopy DataCopy 前 | `:369` | `copyParams.srcStride[1]` | 32 | 16 ❌ |
| MultiCopy DataCopy 前 | `:369` | `copyParams.srcStride[2]` | 32 | 16 ❌ |
| MultiCopy DataCopy 后 | `:370` | `ubNd[0..15]` (g=0) | weight[kh0,kw0,co0-15] | 同 ✅ |
| MultiCopy DataCopy 后 | `:370` | `ubNd[0..15]` (g=1) | weight[kh0,kw0,co16-31] | weight[kh1,kw1,co16-31] ❌ |
| SetIndex 后 | `:515` | `indexTensor[0..15]` | [0,1,2,...,15] | [0,16,32,...,240] ❌ |
| TransWeightNd2Nz 后 | `:577` | `ubNz[0..15]` | weight[kh0,kw0,co0-15] | weight[kh0,kw0,co0]×9+zeros ❌ |
| TransWeightNd2Nz 后 | `:577` | `ubNz[128..143]` | 全零 (padding) | weight[co8-15] 混杂 ❌ |
| DoCopyOut Fixpipe 前 | `:854` | `outOff` (g=1, m=0) | 16 | 16 ✅ |
| DoCopyOut Fixpipe 前 | `:854` | `fp.dstStride` | 32 | 32 ✅ |
