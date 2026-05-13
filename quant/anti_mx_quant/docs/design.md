# AntiMxQuant 算子详细设计文档

## 1. 算子概述

**AntiMxQuant** 是用于 FP4/FP8 到 FP16/BF16/FP32 反量化的 AscendC 算子，与 `torch_npu.dynamic_mx_quant` 配对使用。

算子数学定义：

```
y = dequantize(x, mxscale) = x * mxscale
```

其中 `mxscale` 为 per-block scale，block size = 32，即每 32 个元素共享一个 scale。

### 1.1 数据类型支持矩阵

| 输入 x | mxscale | 输出 y | bin 文件名 |
|--------|---------|--------|-----------|
| float4_e2m1 | float8_e8m0 | float16 | AntiMxQuant_e2m1tofp16 |
| float4_e2m1 | float8_e8m0 | bfloat16 | AntiMxQuant_e2m1tobf16 |
| float4_e2m1 | float8_e8m0 | float32 | AntiMxQuant_e2m1tofp32 |
| float4_e1m2 | float8_e8m0 | float16 | AntiMxQuant_e1m2tofp16 |
| float4_e1m2 | float8_e8m0 | bfloat16 | AntiMxQuant_e1m2tobf16 |
| float4_e1m2 | float8_e8m0 | float32 | AntiMxQuant_e1m2tofp32 |
| float8_e5m2 | float8_e8m0 | float16 | AntiMxQuant_e5m2tofp16 |
| float8_e5m2 | float8_e8m0 | bfloat16 | AntiMxQuant_e5m2tobf16 |
| float8_e5m2 | float8_e8m0 | float32 | AntiMxQuant_e5m2tofp32 |
| float8_e4m3fn | float8_e8m0 | float16 | AntiMxQuant_e4m3tofp16 |
| float8_e4m3fn | float8_e8m0 | bfloat16 | AntiMxQuant_e4m3tobf16 |
| float8_e4m3fn | float8_e8m0 | float32 | AntiMxQuant_e4m3tofp32 |

共 12 种 dtype 组合，通过 `anti_mx_quant_binary.json` 配置编译为独立二进制文件。

## 2. 算子原型设计

### 2.1 OpDef 定义

```cpp
class AntiMxQuant : public OpDef {
public:
    explicit AntiMxQuant(const char* name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType(antiMxQuantXDataType)      // 12个dtype
            .Format(antiMxQuantNDFormat)         // ND
            .UnknownShapeFormat(antiMxQuantNDFormat)
            .AutoContiguous();
        this->Input("mxscale")
            .ParamType(REQUIRED)
            .DataType(antiMxQuantMxscaleDataType) // DT_FLOAT8_E8M0 x12
            .Format(antiMxQuantNDFormat)
            .UnknownShapeFormat(antiMxQuantNDFormat)
            .AutoContiguous();
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType(antiMxQuantYDataType)       // 12个dtype
            .Format(antiMxQuantNDFormat)
            .UnknownShapeFormat(antiMxQuantNDFormat);
        this->Attr("axis").AttrType(OPTIONAL).Int(DEFAULT_AXIS);       // 默认 -1
        this->Attr("dst_type").AttrType(OPTIONAL).Int(DEFAULT_DST_TYPE); // 默认 27(BF16)

        OpAICoreConfig aicoreConfig;
        aicoreConfig.DynamicCompileStaticFlag(true)   // 静态编译
            .DynamicFormatFlag(false)
            .DynamicRankSupportFlag(true)              // 支持动态rank
            .DynamicShapeSupportFlag(true)             // 支持动态shape
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(true)
            .ExtendCfgInfo("opFile.value", "anti_mx_quant");
        this->AICore().AddConfig("ascend950", aicoreConfig);
    }
};
```

### 2.2 输入输出与数据类型排列

OpDef 中 12 个 dtype 组合的索引对应关系：

```
索引:  0       1       2       3       4       5       6       7       8       9      10      11
x:    e2m1    e1m2    e5m2    e4m3    e2m1    e1m2    e5m2    e4m3    e2m1    e1m2    e5m2    e4m3
y:    fp16    fp16    fp16    fp16    bf16    bf16    bf16    bf16    fp32    fp32    fp32    fp32
```

这种排列使得 `binary.json` 中每个组合有唯一的 `bin_filename`，编译器生成 12 个独立 kernel binary。

### 2.3 关键属性说明

| 属性名 | 类型 | 默认值 | 有效值 | 说明 |
|--------|------|--------|--------|------|
| axis | int | -1 | [-rank, rank-1] | 量化轴，当前仅支持尾轴 |
| dst_type | int | 27 | 0, 1, 27 | 输出类型：0=FP32, 1=FP16, 27=BF16 |

`dst_type` 与输出 dtype 的校验关系：
```
y=DT_FLOAT    → dst_type 必须为 0
y=DT_FLOAT16  → dst_type 必须为 1
y=DT_BF16     → dst_type 必须为 27
```

### 2.4 Shape 约束

**输入约束：**
- `x.rank` ∈ [1, 7]
- `mxscale.rank` = `x.rank` + 1 ∈ [2, 8]
- `y.rank` = `x.rank`
- `y.shape` = `x.shape`

**mxscale shape 推导：**

```
axis_change = axis if axis >= 0 else axis + rank(x)
mxscale.shape[axis_change] = ceil(ceil(x.shape[axis] / BLOCK_SIZE) / 2) * 2 / 2
                             = ceil(ceil(x.shape[axis] / 32) / 2) * 1
mxscale.shape[-1] = 2
```

即 mxscale 在量化轴上的维度 = ceil(x轴尺寸/32) 向上取整到偶数后除以 2，最后一维固定为 2。

**示例：** x = [1440, 2, 84], axis = -1
- ceil(84/32) = ceil(2.625) = 3
- 3 向上取整到偶数 = 4
- 4 / 2 = 2
- mxscale shape = [1440, 2, 2, 2]

## 3. Tiling 切分策略

### 3.1 维度分解

**核心思想：** 将任意 rank 的输入 x 分解为二维 (row × col)：

```
row = 除最后一维外所有维度的乘积
 col = 最后一维的大小
```

例如：x = [M, N, K] → row = M × N, col = K

这样无论原始 rank 是多少，计算都统一在二维上进行。

### 3.2 切分块大小

| 参数 | 值 | 说明 |
|------|-----|------|
| SPLIT_M | 1 | 行方向切分块大小（固定1行） |
| SPLIT_N | 512 | 列方向切分块大小（每块512个元素） |
| BLOCK_SIZE | 32 | MX 量化 block size |
| DB_BUFFER | 2 | 双缓冲 |
| scaleNum | 16 | ceil(512/32) = 16，每512个元素对应16个scale |

**切分计算：**
```
rowBlockLoopNum = ceil(row / SPLIT_M) = ceil(row / 1) = row
colBlockLoopNum = ceil(col / SPLIT_N) = ceil(col / 512)
```

### 3.3 UB Buffer 大小计算

UB 中每个 block (1×512) 需要的空间由以下部分组成：

**FP8 场景（如 e5m2→fp16）：**
```
input_bytes  = 512 * sizeof(uint8_t) = 512       // FP8数据
output_bytes = 512 * sizeof(fp16)    = 1024      // 输出数据
scale_bytes  = 16  * sizeof(uint8_t) = 16        // scale数据
extra_buf    = 16  * sizeof(uint32_t) = 64       // ComputeScale中间buffer(FP32)

per_block = DB_BUFFER * (input + output + scale) + extra_buf
          = 2 * (512 + 1024 + 16) + 64
          = 2 * 1552 + 64 = 3168 bytes

maxUbBlockNum = floor(ubSize / per_block)
```

**FP4 场景（如 e2m1→bf16）：**
```
input_bytes  = 512 * 0.5 = 256                   // FP4数据（半字节/元素）
output_bytes = 512 * sizeof(bf16) = 1024         // 输出数据
scale_bytes  = 16  * sizeof(uint8_t) = 16        // scale数据
extra_buf    = 16  * sizeof(uint16_t) = 32       // ComputeScale中间buffer(BF16)

per_block = DB_BUFFER * (256 + 1024 + 16) + 32
          = 2 * 1296 + 32 = 2624 bytes

maxUbBlockNum = floor(ubSize / per_block)
```

注：由于 `maxUbBlockNum` 在编译期无法确定（依赖运行时 shape），tiling 中使用当前 dtype 组合计算一个上界。

### 3.4 多核切分（AutoTiling）

**目标：** 将 totalBlockNum = rowBlockLoopNum × colBlockLoopNum 个 block 分配到最多 totalCoreNum 个 AIV core 上。

**步骤 1：确定可用 core 数**
```
usedCoreNum = min(totalCoreNum, rowBlockLoopNum × colBlockLoopNum)
usedCoreNum = max(usedCoreNum, 1)
```

**步骤 2：枚举行列切分组合**

将 usedCoreNum 分解为 m × n，其中：
- m = 行方向切核数（rowTileNum）
- n = 列方向切核数（colTileNum）
- m × n = usedCoreNum（或 ≤ usedCoreNum）

枚举范围：m ∈ [1, sqrt(usedCoreNum)+1]

对每个有效 (m, n) 组合，计算负载不均衡度 delta：
```
rowNormalBlockNum = ceil(rowBlockLoopNum / m)
colNormalBlockNum = ceil(colBlockLoopNum / n)

if (m × n == usedCoreNum):
    if (rowBlockLoopNum % m == 0 and colBlockLoopNum % n == 0):
        delta = 0                        // 完全均衡
    elif (rowBlockLoopNum % m == 0):
        delta = rowNormalBlockNum × (colBlockLoopNum % colNormalBlockNum)
    elif (colBlockLoopNum % n == 0):
        delta = (rowBlockLoopNum % rowNormalBlockNum) × colNormalBlockNum
    else:
        delta = (rowBlockLoopNum % rowNormalBlockNum) × (colBlockLoopNum % colNormalBlockNum)
else:
    delta = rowNormalBlockNum × colNormalBlockNum
```

**步骤 3：选择最优组合**

按 (delta 小优先, m 大优先) 排序，选择第一个组合。

**步骤 4：计算每个 core 的工作量**

```
rowNormalBlockNum = ceil(rowBlockLoopNum / rowTileNum)
colNormalBlockNum = ceil(colBlockLoopNum / colTileNum)

rowTileNum = ceil(rowBlockLoopNum / rowNormalBlockNum)
colTileNum = ceil(colBlockLoopNum / colNormalBlockNum)
usedCoreNum = rowTileNum × colTileNum

rowTailLen = row - rowNormalBlockNum × (rowTileNum - 1)
colTailLen = col - colNormalBlockNum × SPLIT_N × (colTileNum - 1)
```

### 3.5 TilingData 结构

```cpp
struct AntiMxQuantTilingData {
    int64_t ubSize;              // UB 大小（字节）
    int64_t dstType;             // 输出数据类型
    int64_t totalCoreNum;        // AIV 核总数
    int64_t usedCoreNum;         // 实际使用的核数
    int64_t rowTileNum;          // 行方向切核数
    int64_t colTileNum;          // 列方向切核数
    int64_t rowNum;              // 合并后的行大小
    int64_t colNum;              // 合并后的列大小
    int64_t colNormalBlockNum;   // 列方向头核处理的块数
    int64_t colTailLen;          // 列方向尾块长度
    int64_t rowNormalBlockNum;   // 行方向头核处理的块数
    int64_t rowTailLen;          // 行方向尾块长度
    int64_t maxUbBlockNum;       // UB 能放下的最大 1×512 块数
};
```

### 3.6 GM Offset 计算

**每个 core 的 GM 起始偏移：**

```
coreIdx     = GetBlockIdx()
coreColIdx  = coreIdx % colTileNum
coreRowIdx  = coreIdx / colTileNum

xGmOffset      = coreRowIdx × rowNormalBlockNum × colNum +
                 coreColIdx × colNormalBlockNum × SPLIT_N

scaleColNum    = ceil(ceil(colNum / BLOCK_SIZE) / 2) × 2
scaleGmOffset  = coreRowIdx × rowNormalBlockNum × scaleColNum × 2 +
                 coreColIdx × colNormalBlockNum × 16
```

`scaleColNum × 2` 是每行 mxscale 的步长（因为 mxscale 最后一维为 2）。

### 3.7 UB 内循环切分

每个 core 处理的数据可能超过 UB 容量，需要在 core 内再做循环：

```
ubFactorColBlockNum  = 该 core 需处理的列方向 block 数
ubFactorColLoopNum   = ceil(ubFactorColBlockNum / maxUbBlockNum)
ubFactorColNormalBlockNum = ceil(ubFactorColBlockNum / ubFactorColLoopNum)
ubFactorColTailBlockNum   = 最后一轮处理的 block 数

ubFactorRowNormalNum  = 行方向每轮处理的行数
ubFactorRowLoopNum    = ceil(ubFactorRowNum / ubFactorRowNormalNum)
```

## 4. Kernel 计算逻辑

### 4.1 执行框架

```
Kernel Entry (anti_mx_quant.cpp)
    ├── REGISTER_TILING_DEFAULT(AntiMxQuantTilingData)
    ├── GET_TILING_DATA_WITH_STRUCT(...)
    └── if (axisMode == TPL_AXIS_TAIL):
            AntiMxQuantTailAxis<DTYPE_X, DTYPE_Y> op
            op.Init(x, mxScale, y, &tilingData)
            op.Process()
```

### 4.2 Process 流程

```
if (coreIdx >= usedCoreNum) return;

for each rowLoop:
    for each colLoop (except last):
        CopyIn(rowNum, colNormalLen)
        Compute(rowBlockNum, colNormalBlockNum)
        CopyOut(rowNum, colNormalLen)
    // 最后一轮 colLoop（Tail）
    CopyIn(rowNum, colTailLen)
    Compute(rowBlockNum, colTailBlockNum)
    CopyOut(rowNum, colTailLen)
```

### 4.3 CopyIn 流程

**输入 x 的搬入：**

FP8：
```
DataCopyPad(xLocal, xGm[xOffset], {
    rowNum,                           // 行数
    colNum × sizeof(uint8_t),         // 每行字节数
    (colNum_total - colNum) × sizeof(uint8_t), // 行间stride
    0, 0
})
```

FP4：
```
DataCopyPad(xLocal, xGm[xOffset], {
    rowNum,
    colNum / 2,                        // 每行半字节数 → 字节数
    (colNum_total - colNum) / 2,       // 行间stride（字节）
    0, 0
})
```

**Scale 的搬入：**
```
colBlockNum = ceil(colNum / SPLIT_N)
scaleNum    = colBlockNum × 16        // 每512元素对应16个scale

DataCopyPad(scaleLocal, mxScaleGm[scaleOffset], {
    rowNum,
    scaleNum,                          // 每行scale数
    (scaleColNum × 2 - scaleNum),     // 行间stride
    0, 0
})
```

### 4.4 Compute 框架

```
Compute(rowBlockNum, colBlockNum):
    totalScaleNum = rowBlockNum × colBlockNum × 16
    totalBlockNum = rowBlockNum × colBlockNum
    loopNum2VF    = ceil(totalBlockNum / elementAfterReduce_)
                    // elementAfterReduce_ = 8
                    // 即每8个block为一组VF循环

    DeQueue(xLocal, scaleLocal)
    AllocTensor(yLocal)

    if (FP8):
        ComputeScale(scaleLocal → float buffer)   // FP8_E8M0→BF16→FP32
        ComputeData(xLocal, float buffer, yLocal, loopNum2VF)
    else (FP4):
        ComputeScale(scaleLocal → bf16 buffer)    // FP8_E8M0→BF16
        ComputeData(xLocal, bf16 buffer, yLocal, loopNum2VF)

    EnQueue(yLocal)
    FreeTensor(xLocal, scaleLocal)
```

## 5. 寄存器内数据排布设计

### 5.1 硬件寄存器基础

| 常量 | 值 | 说明 |
|------|-----|------|
| VRegSize | 256 bytes | 一个向量寄存器容量 |
| vfLen8 | 256 | 256 / sizeof(uint8_t)，一个寄存器存256个uint8 |
| vfLen16 | 128 | 256 / sizeof(uint16_t)，一个寄存器存128个uint16 |
| vfLen16Double | 256 | vfLen16 × 2 |
| vfLen32 | 64 | 256 / sizeof(uint32_t)，一个寄存器存64个uint32/float |
| elementAfterReduce_ | 8 | 256 / UBBlockSize(32) = 8 |

### 5.2 FP8 路径数据排布

#### 5.2.1 ComputeScale：FP8_E8M0 → BF16 → FP32

**Step 1：LoadAlign<uint8_t>**
```
寄存器 vdScale (256 bytes):
[s0, s1, s2, ..., s255]   // 256个 FP8_E8M0 scale
```

**Step 2：Cast(FP8_E8M0 → BF16)**
```
寄存器 vdScaleBf16 (256 bytes):
[s0_bf16, s1_bf16, ..., s255_bf16]   // 256个 BF16
```
每个 FP8_E8M0 (1 byte) Cast 为 BF16 (2 bytes)，256个 FP8 刚好填满一个 256-byte 寄存器的 512 bytes？不，Cast 后数据量翻倍，但 `castTraitFp8E8M0ToBf16` 使用 `RegLayout::ZERO`，硬件会自动排布。

实际上 256 个 FP8 元素 Cast 到 BF16 后，由于每个 BF16 占 2 bytes，256 个 BF16 占 512 bytes，需要 2 个寄存器。但代码中只声明了一个 `vdScaleBf16`，这说明 Cast 操作在硬件层面可能不是简单的 1:1 展开，而是按 layout 进行重组。

**Step 3：Cast(BF16 → FP32)**
```
寄存器 vdScaleFp32 (256 bytes):
[s0_fp32, s1_fp32, ..., s63_fp32]   // 64个 FP32
```
256 bytes 寄存器存 64 个 float。

**Step 4：StoreUnAlign<float>**
```
UB buffer: [s0_fp32, s1_fp32, ..., s255_fp32]  // 按float存储
```

#### 5.2.2 ComputeData：FP8 → FP32 × Scale

**Step 1：LoadAlign with DIST_DINTLV_B16**

```
输入 x 在 UB 中的排布（512个FP8）：
[b0_0, b0_1, ..., b0_31, b1_0, b1_1, ..., b1_31, ..., b15_0, ..., b15_31]
// 16个block，每block 32个元素

LoadAlign<DIST_DINTLV_B16>(vdFp8_0, vdFp8_1):

vdFp8_0 (256 bytes):
[blk0_even, blk1_even, ..., blk7_even]  // 偶数block的交织

vdFp8_1 (256 bytes):
[blk8_even, blk9_even, ..., blk15_even] // 注意：这是反交织后的结果
```

`DIST_DINTLV_B16` 的反交织语义：将 512 个元素按 16-bit 边界反交织到两个寄存器中。对于 FP8 数据（1 byte/元素），每 16 个元素为一组进行反交织。

**Step 2：Cast(FP8 → FP32, 4 layouts)**

每个 FP8 寄存器（256 bytes = 256 个 FP8）Cast 到 FP32 需要 4 个 layout：

```
vdFp8_0 Cast:
  layout ZERO  → vdFp32_0_0: [e0_fp32, e1_fp32, ..., e63_fp32]     (64个float)
  layout ONE   → vdFp32_0_1: [e64_fp32, ..., e127_fp32]             (64个float)
  layout TWO   → vdFp32_0_2: [e128_fp32, ..., e191_fp32]            (64个float)
  layout THREE → vdFp32_0_3: [e192_fp32, ..., e255_fp32]            (64个float)

vdFp8_1 Cast:
  layout ZERO  → vdFp32_1_0: [e256_fp32, ..., e319_fp32]
  layout ONE   → vdFp32_1_1: [e320_fp32, ..., e383_fp32]
  layout TWO   → vdFp32_1_2: [e384_fp32, ..., e447_fp32]
  layout THREE → vdFp32_1_3: [e448_fp32, ..., e511_fp32]
```

总共 8 个 FP32 寄存器，每个 64 个 float，覆盖 512 个 FP8 元素。

**Step 3：LoadAlign Scale with DIST_E2B_B32**

```
Scale buffer (UB中的FP32):
[scale_0, scale_1, ..., scale_15]   // 16个FP32 scale

LoadAlign<DIST_E2B_B32>(vdScale_0):
vdScale_0:
[scale_0×32, scale_1×32, ..., scale_7×32]  // 每个scale广播到32个位置

LoadAlign<DIST_E2B_B32>(vdScale_1):
vdScale_1:
[scale_8×32, scale_9×32, ..., scale_15×32]
```

注意：`DIST_E2B_B32` 的 "E2B" 表示 Element-to-Block 广播，每个元素（scale）广播到 Block（32个位置）。由于 vdScale_0 是 64-float 寄存器，8 个 scale 每个广播 32 次 = 256 个位置... 这里需要 4 个 64-float 寄存器才够。

实际上代码中使用两个 vdScale 寄存器（各64 float），每个对应 8 个 block 的 scale 广播。可能 `DIST_E2B_B32` 的语义是：加载 N 个元素，每个广播到相邻的固定位置。需要运行时验证确切行为。

**Step 4：Mul（反量化）**

```
vdFp32_0_0 *= vdScale_0   // 前256个元素 × scale_0~scale_7
vdFp32_0_1 *= vdScale_0
vdFp32_0_2 *= vdScale_0
vdFp32_0_3 *= vdScale_0
vdFp32_1_0 *= vdScale_1   // 后256个元素 × scale_8~scale_15
vdFp32_1_1 *= vdScale_1
vdFp32_1_2 *= vdScale_1
vdFp32_1_3 *= vdScale_1
```

**Step 5：输出**

- **FP32 输出**：直接 StoreAlign 8 个 FP32 寄存器
- **BF16 输出**：Cast(FP32→BF16) → Pack → Add → StoreAlign
- **FP16 输出**：Cast(FP32→FP16) → StoreAlign

#### 5.2.3 BF16 输出的 Pack+Add 优化

```
Cast 后得到 8 个 BF16 寄存器（各128个bf16）：
vdBf16_0_0, vdBf16_0_1, vdBf16_0_2, vdBf16_0_3,
vdBf16_1_0, vdBf16_1_1, vdBf16_1_2, vdBf16_1_3

Pack 操作（将两个 uint32_t 寄存器打包为一个 uint16_t 寄存器）：
vdPack0 = Pack(vdBf16_0_0, vdBf16_0_1)  // 合并为 256个bf16
vdPack1 = Pack(vdBf16_0_2, vdBf16_0_3)  // 合并为 256个bf16
vdPack0 = Add(vdPack0, vdPack1)          // 256个bf16（注意：这里是数据重组不是数学加法）

vdPack2 = Pack(vdBf16_1_0, vdBf16_1_1)
vdPack3 = Pack(vdBf16_1_2, vdBf16_1_3)
vdPack2 = Add(vdPack2, vdPack3)

StoreAlign(vdPack0, vfLen16Double=256)   // 256个bf16 = 512 bytes
StoreAlign(vdPack2, vfLen16Double=256)   // 256个bf16 = 512 bytes
```

### 5.3 FP4 路径数据排布

#### 5.3.1 ComputeScale：FP8_E8M0 → BF16

与 FP8 路径类似，但只 Cast 到 BF16（不转到 FP32）：

```
LoadAlign(uint8) → Cast(FP8_E8M0→BF16) → StoreUnAlign(bf16)
```

#### 5.3.2 ComputeData：FP4 → BF16 × Scale

**核心问题：** FP4 每个元素仅 4 bit，一个 byte 包含两个 FP4 值（高4bit + 低4bit）。

FP4→BF16 Cast 只支持 `RegLayout::UNKNOWN`，其行为是：每 16-bit 只取低 4-bit 进行 cast。因此需要通过 **interleave + shift** 分别处理低 4bit 和高 4bit。

**Step 1：LoadAlign<uint8_t>**

```
UB 中 512 个 FP4 值 = 256 bytes:
Byte0: [a1(高4bit), a0(低4bit)]
Byte1: [b1(高4bit), b0(低4bit)]
Byte2: [c1(高4bit), c0(低4bit)]
...
Byte255: [...]

LoadAlign<vfLen8=256>(vdFp4U8):
vdFp4U8 (256 bytes):
[a1a0, b1b0, c1c0, ..., z1z0]   // 256个byte
```

**Step 2：Interleave(vdZero, vdFp4U8)**

```
vdZero (256 bytes): [0, 0, 0, ..., 0]

Interleave 后：
vdInter0 (256 bytes):
[0, a1a0, 0, b1b0, 0, c1c0, ..., 0, ...]   // 偶数位置为0，奇数位置为FP4 byte

vdInter1 (256 bytes):
[0, ..., 0, ...]   // 另一半数据
```

Interleave 的语义是将两个 256-byte 输入交错合并为两个 256-byte 输出。具体而言，如果输入 A = [a0,a1,...], B = [b0,b1,...]，则：
- inter0 = [a0, b0, a1, b1, ...]
- inter1 = [a2, b2, a3, b3, ...]

但这里 vdZero 全为 0，vdFp4U8 = [x0, x1, x2, x3, ...]，所以：
- vdInter0 = [0, x0, 0, x1, 0, x2, 0, x3, ...]  // 256 bytes
- vdInter1 = [0, x4, 0, x5, 0, x6, 0, x7, ...]  // 256 bytes

**Step 3：Cast(BF16, UNKNOWN layout) —— 提取低 4bit**

将 vdInter0/vdInter1 视为 uint16_t 数组（每个 uint16_t = 2 bytes）：

```
vdInter0 作为 uint16_t[128]:
[ (0<<8)|x0, (0<<8)|x1, (0<<8)|x2, (0<<8)|x3, ... ]
= [ 0x00x0, 0x00x1, 0x00x2, 0x00x3, ... ]

Cast<bf16, uint16_t, UNKNOWN>(vdLow0):
// UNKNOWN layout 取每个 uint16_t 的低 4bit
// 0x00x0 的低4bit = x0的低4bit = a0
// 0x00x1 的低4bit = x1的低4bit = b0
vdLow0:
[ bf16(a0), bf16(b0), bf16(c0), ... ]   // 128个bf16
```

同理 vdLow1 处理 vdInter1 中的 x4, x5, ... 的低 4bit。

**Step 4：ShiftRights(..., 4)**

```
vdInter0 作为 uint16_t[128]:
[ 0x00x0, 0x00x1, 0x00x2, ... ]

ShiftRight 4:
[ 0x0000|(x0>>4), 0x0000|(x1>>4), ... ]
= [ 0x000a1, 0x000b1, 0x000c1, ... ]   // 高4bit移到了低4bit位置
```

**Step 5：Cast(BF16, UNKNOWN layout) —— 提取高 4bit（现在在低4bit位置）**

```
Cast<bf16, uint16_t, UNKNOWN>(vdHigh0):
// 低4bit = x0>>4 = a1
vdHigh0:
[ bf16(a1), bf16(b1), bf16(c1), ... ]   // 128个bf16
```

**Step 6：Interleave(vdLow, vdHigh) —— 恢复原始顺序**

```
vdLow0  = [ bf16(a0), bf16(b0), bf16(c0), bf16(d0), ... ]
vdHigh0 = [ bf16(a1), bf16(b1), bf16(c1), bf16(d1), ... ]

Interleave(vdMerged0, vdMerged1, vdLow0, vdHigh0):
vdMerged0 = [ bf16(a0), bf16(a1), bf16(b0), bf16(b1), ... ]
vdMerged1 = [ ... ]
```

此时 vdMerged0/vdMerged1 各含 128 个 BF16，总共 256 个 BF16，对应原始 256 个 FP4 byte = 512 个 FP4 值的前 256 个。

vdLow1/vdHigh1 处理后得到 vdMerged2/vdMerged3，对应后 256 个 FP4 值。

**Step 7：LoadAlign Scale with DIST_E2B_B16**

```
Scale buffer (UB中的BF16):
[scale_0_bf16, scale_1_bf16, ..., scale_15_bf16]

LoadAlign<DIST_E2B_B16>(vdScale0, scaleBufAddr + i*16):
// 加载前8个scale
vdScale0:
[scale_0×32, scale_1×32, ..., scale_7×32]  // 每个scale广播到32个bf16位置

LoadAlign<DIST_E2B_B16>(vdScale1, scaleBufAddr + i*16 + 8):
// 加载后8个scale
vdScale1:
[scale_8×32, scale_9×32, ..., scale_15×32]
```

注意：512 个 FP4 值 = 16 个 block（blockSize=32），需要 16 个 scale。分两次加载，每次 8 个。

**Step 8：Mul**

```
vdMerged0 ×= vdScale0   // 前256个FP4值 × scale_0~scale_7
vdMerged1 ×= vdScale0
vdMerged2 ×= vdScale1   // 后256个FP4值 × scale_8~scale_15
vdMerged3 ×= vdScale1
```

**Step 9：输出**

- **FP32 输出**：Cast(BF16→FP32) → StoreAlign
- **BF16 输出**：直接 StoreAlign
- **FP16 输出**：Cast(BF16→FP16) → StoreAlign

## 6. 关键设计决策

### 6.1 为什么 FP4 的 ComputeScale 只到 BF16？

FP4 反量化的精度天然较低（4-bit mantissa），在 BF16 精度下做乘法已足够。若先转到 FP32 再 Mul，精度提升有限但增加了 Cast 开销和 UB 占用。因此 FP4 路径 scale 只预处理到 BF16，反量化计算在 BF16 精度完成。

### 6.2 为什么 FP8 的 ComputeScale 要到 FP32？

FP8（e4m3fn/e5m2）的精度比 FP4 高，反量化在 FP32 精度下完成可以避免中间精度损失。输出时再 Cast 到目标类型（FP16/BF16/FP32）。

### 6.3 模板参数设计

Kernel 侧使用两个模板参数：
- `T = DTYPE_X`：输入类型（编译时由 binary.json 确定）
- `U = DTYPE_Y`：输出类型（编译时由 binary.json 确定）

Tiling 侧使用一个模板参数：
- `axisMode`（1 bit）：0=尾轴, 1=非尾轴（预留）

这种分离设计的好处：
1. TilingKey 只区分 axis 模式，简洁高效
2. dtype 组合在编译期通过宏确定，避免运行时判断
3. 12 个独立 binary 文件，编译器可针对每种组合做最优优化

### 6.4 双缓冲（DB_BUFFER=2）

Pipeline 中 input/output queue 均使用双缓冲：
- 当 Compute 在处理第 N 批数据时，CopyIn 可以提前搬入第 N+1 批
- CopyOut 可以搬出第 N-1 批的结果
- 实现 CopyIn / Compute / CopyOut 的流水线并行

## 7. 文件结构

```
quant/anti_mx_quant/
├── CMakeLists.txt                          # 构建配置（ascend950, arch35）
├── docs/
│   ├── describe.md                         # Tiling 需求与设计
│   ├── kernel.md                           # Kernel 开发提示词与修改记录
│   ├── design.md                           # 本文件（整体设计方案）
│   └── aclnnAntiMxQuant.md                 # aclnn 接口文档
├── op_host/
│   ├── anti_mx_quant_def.cpp               # OpDef 定义（12种dtype组合）
│   ├── anti_mx_quant_infershape.cpp        # InferShape + InferDataType
│   └── arch35/
│       ├── anti_mx_quant_tiling_arch35.h       # Tiling 参数结构体声明
│       ├── anti_mx_quant_tiling_arch35.cpp     # 主 Tiling 入口 + dtype/shape校验
│       └── anti_mx_quant_tail_axis_tiling_arch35.cpp  # 尾轴 Tiling 实现
├── op_kernel/
│   ├── anti_mx_quant.cpp                   # Kernel 入口（模板编程，axisMode）
│   └── arch35/
│       ├── anti_mx_quant_common.h          # 类型判断、常量、Cast Trait
│       ├── anti_mx_quant_struct.h          # 模板参数定义（TPL_AXIS_TAIL/NOT_TAIL）
│       ├── anti_mx_quant_tilingdata.h      # TilingData 结构体
│       └── anti_mx_quant_tail_axis.h       # 尾轴 Kernel 核心实现
└── op_host/config/ascend950/
    ├── anti_mx_quant_binary.json           # 12种dtype组合binary配置
    └── anti_mx_quant_simplified_key.ini    # Simplified key 配置
```

## 8. 待验证项

| 序号 | 验证项 | 风险等级 | 验证方法 |
|------|--------|----------|----------|
| 1 | `DIST_E2B_B16` 的广播粒度（每个scale是否广播到32个位置） | 高 | 编译运行 + DumpTensor |
| 2 | `DIST_E2B_B32` 的广播粒度（每个scale是否广播到32个float位置） | 高 | 编译运行 + DumpTensor |
| 3 | FP4 interleave+shift 后的数据排布是否与预期一致 | 高 | 编译运行 + DumpTensor |
| 4 | VF 循环最后一批数据的 mask 控制 | 中 | 精度测试（边界case） |
| 5 | FP4→FP16 路径中 Cast(BF16→FP16) 的精度 | 中 | 精度对比测试 |
| 6 | 大 shape 场景下多核负载均衡效果 | 中 | Profiling |
| 7 | Tail 块（非512对齐）的正确性 | 高 | 精度测试（colNum=33, 64, 511等） |
