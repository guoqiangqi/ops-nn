# MakeBand 全量前置迁移方案（v5）

> 原则：host 包揽全部 tiling 切分与参数计算，kernel 只做指令逻辑。
> kernel 每 band 开销从 ~15 次切分运算（含 2 除法、4 Min/Max、多次乘减）降为
> **0 次切分运算**（纯 tiling 字段读取 + 1 次乘加步进）。

## 一、参数分类（20 个参数 → 3 类）

### A 类：所有 band 恒定（8 个值，tiling 一次算好，1 组字段）

| tilingData 字段 | 公式 | 含义 |
|---|---|---|
| `midColumns` | min(wo1, (wo2-1)*s2-padW2+kw2) | 行带所需中间结果列数 |
| `inputColumns` | min(win, (midColumns-1)*s1-padW1+kw1) | 行带所需输入列数 |
| `midLeftPad` | 0（整宽时恒 0） | 中间结果左补边 |
| `midRightPad` | wo1 - rawMidColEnd（整宽时恒定） | 中间结果右补边 |
| `inputLeftPad` | 0（整宽时恒 0） | 输入左补边 |
| `inputRightPad` | 恒定 | 输入右补边 |
| `bandMidStartStride` | stride2 × hb | 相邻行带中间结果起始行步进 |
| （outCol0/outCols） | 0 / wo2 | 已有 tiling.wo2，无需新字段 |

### B 类：内部带恒定，首/末带不同（10 个值，tiling 算好 2 组：interior + boundary）

**interior 组（内部带值，9 个字段）：**

| tilingData 字段 | 公式 | 含义 |
|---|---|---|
| `bandM1` | midRows × midColumns | 行带第一层 M 位置数 |
| `bandM1TileCount` | CeilDiv(bandM1, mMax1) | 行带第一层 M 块数 |
| `bandM1TileBase` | bandM1 / tileCount | M 块基准 |
| `bandM1TileExtra` | bandM1 % tileCount | M 块余量 |
| `bandInputRows` | min(hin, s1*(midRows-1)+kh1) | 行带所需输入行数 |
| `bandMidRows` | midRows（已有，无需新字段） | 行带中间结果行数 |
| （padT2/padB2/padT1/padB1） | 全 0 | 内部带无补边，无需字段 |

**boundary 组（首/末带裁剪值，仅 kernel 首末 band 用）：**

首/末带的 midReal 可能 ≠ midRows、xRows 可能 ≠ bandInputRows。
这些值只对 2 个 band 有效——**最简方案：kernel 仅在首/末 band 做边界检查**
（`midStartRow + midRows > ho1 ? ho1 - midStartRow : midRows`，1 次 Min/比较），
其余 band 直读 interior 值。不新增 boundary 字段。

### C 类：线性步进（1 个值，kernel 1 次乘加）

| 值 | 公式 | kernel 计算 |
|---|---|---|
| `outRow0` | rowBand × hb | 已最简，保留 |
| `midStartRow` | interior 起始 + rowBand × stride | 1 乘加（线性） |

## 二、tilingData 新增字段清单

共 **8 个新字段**（全部追加到尾部，向后兼容）：

```
TILING_DATA_FIELD_DEF(uint32_t, midColumns);        // 行带所需中间结果列数
TILING_FIELD_DEF(uint32_t, inputColumns);           // 行带所需输入列数
TILING_DATA_FIELD_DEF(uint32_t, midLeftPad);        // 中间结果左补边（整宽恒 0）
TILING_DATA_FIELD_DEF(uint32_t, midRightPad);       // 中间结果右补边
TILING_DATA_FIELD_DEF(uint32_t, inputLeftPad);      // 输入左补边（整宽恒 0）
TILING_DATA_FIELD_DEF(uint32_t, inputRightPad);     // 输入右补边
TILING_DATA_FIELD_DEF(uint32_t, bandMidStartStride); // 相邻行带中间结果起始行步进
TILING_DATA_FIELD_DEF(uint32_t, bandM1);            // 行带第一层 M 位置数
TILING_DATA_FIELD_DEF(uint32_t, bandM1TileCount);   // 行带第一层 M 块数
TILING_DATA_FIELD_DEF(uint32_t, bandM1TileBase);    // 行带第一层 M 块基准
TILING_DATA_FIELD_DEF(uint32_t, bandM1TileExtra);   // 行带第一层 M 块余量
TILING_DATA_FIELD_DEF(uint32_t, bandInputRows);     // 行带所需输入行数
```

（12 个字段，不是 8——列补边 4 个也要传）

## 三、host 侧改动

### Flatten 尾部追加

```cpp
// A 类：band 恒定量
flat.midColumns = geometry.intermediateWidthMax;    // 已有，直接传
flat.inputColumns = geometry.inputWindowWidthMax;   // 已有，直接传
flat.midLeftPad = 0;                                 // 整宽恒 0（切列路径不用 overlap）
flat.midRightPad = geometry.outputWidth1 - geometry.intermediateWidthMax;  // 计算
flat.inputLeftPad = 0;
flat.inputRightPad = geometry.inputWindowWidthMax -  // 计算
    (geometry.intermediateWidthMax - 1) * inputs.stride1 - inputs.kernelWidth1 + inputs.padWidth1;
flat.bandMidStartStride = inputs.stride2 * geometry.bandHeight;

// B 类：内部带 M/tile
flat.bandM1 = geometry.intermediateRows * geometry.intermediateWidthMax;
flat.bandM1TileCount = CeilDiv(flat.bandM1, geometry.tileMMax1);
flat.bandM1TileBase = flat.bandM1 / flat.bandM1TileCount;
flat.bandM1TileExtra = flat.bandM1 % flat.bandM1TileCount;
flat.bandInputRows = geometry.inputWindowRows;       // 已有，直接传
```

## 四、kernel 侧改动（OverlapExecutor）

### MakeBand 重写

```cpp
__aicore__ inline void MakeBand(int taskIdx, BandCtx& b)
{
    const int rowBand = taskIdx % tiling.nchunk;
    b.outRow0 = rowBand * tiling.hb;                                          // C 类：1 乘

    // A 类：直读 tiling（0 运算）
    b.wSub = tiling.midColumns;
    b.wIn = tiling.inputColumns;
    b.conv1MPerBand = tiling.bandM1;
    b.conv1TileN = tiling.bandM1TileCount;
    b.conv1TileBase = tiling.bandM1TileBase;
    b.conv1TileExtra = tiling.bandM1TileExtra;
    b.xRows = tiling.bandInputRows;
    b.conv2TileN = tiling.conv2TileN;                                         // 已有
    b.conv2TileBase = tiling.conv2TileBase;
    b.conv2TileExtra = tiling.conv2TileExtra;

    // B 类：线性步进 + 末带裁剪（2 运算）
    b.aMid = rowBand * tiling.bandMidStartStride;                             // 1 乘加
    b.midReal = MinI(tiling.midRows, tiling.ho1 - b.aMid);                   // 1 Min（末带）
    // 首/末带补边值仅在这 2 个 band 有意义，kernel 不再计算——Load3D 的补边参数
    // 由 padT1/padB1/padL1/padR1 决定，整宽路径下全为 0（首带 padT2 除外）
    b.padT2 = (rowBand == 0) ? tiling.padH2 : 0;                             // 1 比较
    b.padT1 = (rowBand == 0) ? tiling.padH1 : 0;
    b.padB2 = tiling.midRows - b.midReal;                                     // 0（内部带）
    b.padB1 = 0;                                                               // 整宽内部带
    b.xRow0 = b.aMid * tiling.stride1 - tiling.padH1;                        // 1 乘减
    if (b.xRow0 < 0) b.xRow0 = 0;                                             // 1 比较（首带）
}
```

**总计：内部带 5 次运算**（1 乘加 + 1 Min + 1 乘减 + 2 比较），从原 ~15 次降为 5 次。
如果进一步把 aMid/xRow0 的线性步进也 tiling 前置（只传首带基准 + 步进），可降为 **2 次**。

## 五、实施步骤

1. tilingData 加 12 个字段（tiling.h / geometry.h X-macro / Flatten）
2. host Flatten 尾部追加计算
3. kernel OverlapExecutor 的 MakeBand 改为直读
4. 知识库适配（X-macro 自动 + ValidateKnowledge + 旧条目补默认值）
5. 本地 -fsyntax-only
6. 板测（overlap case + 回归）

## 六、风险

- 无行为变化（纯计算前置，数值完全相同）
- tilingData +12 字段（~48 字节），KB 条目需同步
- OverlapExecutor 目前未板测，本改动与 overlap 一起验证
