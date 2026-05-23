# fullload_l1_ml0_k 场景参考

L1 全载 + L0 mL0/K 切块 + M/N 绑核。分析前先确认 kernel 符合本场景特征。

## 场景特征

| 维度 | 实现方式 |
|------|----------|
| FMAP | GM→L1 全载（DN2NZ），L1 覆盖本核 M 范围所需 fmap |
| WEIGHT | GM→L1 全载（NDDMA / DataCopy），本核 N 切片 |
| BIAS | GM→L1 全载（DataCopyPad），本核有效 cout |
| SCALE | GM→L1 全载（DataCopyPad，INT8），本核有效 cout |
| L1→L0A | Load3D，按 **K 轴**（kL0）迭代；M 方向按 **mL0（hoL0）** 切块 |
| L1→L0B | Load2D，**N 轴全载 L0B**（nL0 = singleCoreCo，一次加载本核全部 N） |
| 计算 | MMAD，单次 `[mL0, nL0, kL0]`，K 方向累加 |
| 输出 | Fixpipe，每个 mL0 切块写出一行 `[curM, actualCo]` |
| 绑核 | **M 轴**（hoDim）+ **N 轴**（nDim）多核切分；batch 轴仅索引 GM |

识别特征（trace + kernel 代码）：

- MTE2 阶段：1× DN2NZ + 3× NDDMA（weight/bias/scale），无 L1 内 ping-pong
- MTE1 阶段：外层 mL0 循环 × 内层 kL0 循环，LOAD3D/LOAD2D 条数 = `kL0Iters × numMChunks`
- LOAD2D 的 `m_step = n1PerCore`，`k_step = kL0/K0`，N 一次全载
- MMAD 的 `n = singleCoreCo`，`m = curMAlign（hoL0 对齐）`

Tiling 关键字段：`hoL0`、`kL0`、`nDim`、`hoDim`、`singleCoreCo`、`singleCoreM`。

## 指令参数字段说明（按流水/指令分节）

以下各节独立描述，**不做跨指令对比**。解析函数见 `script/parse_instr.py`。

---

### MTE2 流水 — MTE2_NZ_PARA（SPR，DN2NZ 前置）

| 字段 | 典型值 | 含义 | kernel 映射 |
|------|--------|------|-------------|
| `dn_num` | 1 | DN matrix 个数 | `Dn2NzParams.dnNum` |
| `loop2_dst_stride` | 1 | L1 NZ 相邻 N block 间 dst 步长 | `dstNzNStride` |
| `loop3_dst_stride` | curHiLoadL1 × win | L1 NZ 跨 C0 block 的 dst 步长 | `dstNzC0Stride` |
| `loop4_dst_stride` | 0 | 多 NZ matrix 间 dst 间隔 | `dstNzMatrixStride` |

---

### MTE2 流水 — MOV_OUT_TO_L1_MULTI_DN2NZ（fmap GM→L1）

| 字段 | 典型值 | 含义 | kernel 映射 |
|------|--------|------|-------------|
| `n` | curHiLoadL1 × win | 空间位置总数 | `Dn2NzParams.nValue` |
| `d` | cinAligned | 通道维 | `Dn2NzParams.dValue` |
| `loop1_src_stride` | hin × win | GM 上 D 维（通道组）间 stride | `srcDValue` |
| `loop4_src_stride` | 0 | GM 多 matrix 间 src 间隔 | `srcDnMatrixStride` |
| `smallc0` | 0 | C0 缩小标志 | — |

```cpp
// LoadFmapL1() 完整映射
p.dnNum = 1;
p.nValue = curHiLoadL1_ * orgWin_;
p.dValue = cinAligned_;
p.srcDnMatrixStride = 0;                   // loop4_src_stride
p.srcDValue = ri.hin * ri.win;             // loop1_src_stride
p.dstNzC0Stride = curHiLoadL1_ * orgWin_;  // loop3_dst_stride (SPR)
p.dstNzNStride = 1;                        // loop2_dst_stride (SPR)
p.dstNzMatrixStride = 0;                   // loop4_dst_stride (SPR)
```

---

### MTE2 流水 — MOV_SRC_TO_DST_ALIGNv2（weight / bias / scale GM→L1）

NDDMA，共 3 条（weight、bias、scale）。校验 XD（L1 偏移）与 loop 参数：

| 数据 | XD（L1 偏移） | 典型 loop 含义 |
|------|---------------|----------------|
| weight | bl1OffBytes_ | nDim>1 时 strided；总量 = k1Total×n1PerCore×16×K0 字节 |
| bias | biasL1OffBytes_ | burst = actualCo × sizeof(int32) |
| scale | scaleL1OffBytes_ | burst = actualCo × sizeof(uint64) |

Weight strided（nDim > 1）：

- blkLen = n1PerCore × 16 × K0 / 32
- srcGap = (n1Total - n1PerCore) × 16 × K0 / 32
- burstnum = k1Total

---

### MTE1 流水 — SET_FMATRIX（SPR，Load3D 前置）

| 字段 | 典型值 | 含义 |
|------|--------|------|
| `l1w` | win | L1 fmap 宽度 |
| `l1h` | curHiLoadL1 | L1 fmap 高度 |
| `padleft/right/top/bottom` | padL/R + padTopL1/padBottomL1 | Load3D 用 padding |

M 循环前设置一次（L1 fmap 几何不变）。

---

### MTE1 流水 — L3D_RPT（SPR，Load3D 前置）

| 字段 | 典型值 | 含义 |
|------|--------|------|
| `repeat_times` | 1 | 每次 K 迭代 repeat 1 次 |
| `dst_stride` | curMAlign / 16 | L0A 中 M0 块数 |
| `startPosM` | 0 | 本场景下通常为 0 |
| `repeat_stride` | 0 | — |

每个 mL0 切块设置 1 次。

---

### MTE1 流水 — MOV_L1_TO_BT（bias → CO2）

| 字段 | 典型值 | 含义 |
|------|--------|------|
| `burstLen` | singleCoreCo × 4 / 32 | bias int32 块数 |
| `burstnum` | 1 | — |

仅第一个 mL0 切块、第一次 K 迭代前执行 1 次。

---

### MTE1 流水 — LOAD_L1_TO_DST_3DV2（fmap L1→L0A）

| 字段 | 典型值 | 含义 |
|------|--------|------|
| `step_k` | kL0 | 本次 K 切长度 |
| `step_m` | curMAlign | 本 mL0 切块 M（16 对齐） |
| `start_pos_k` | kOff | 0, kL0, 2×kL0, … |
| `start_pos_m` | mOff + (mIdxStart % wout) | 本切块在 L1 fmap 的 M 起点 |
| `channel_size` | cinAligned | — |
| `filter_h/w` | kh/kw | — |
| `stride_h/w` | strideH/W | — |
| `dil_h/w` | dilH/W | — |

条数：`kL0Iters × numMChunks`。posK 每次 +kL0。

---

### MTE1 流水 — LOAD_2Dv2（weight L1→L0B，N 全载）

| 字段 | 典型值 | 含义 |
|------|--------|------|
| `m_start_position` | 0 | N 从 0 开始 |
| `k_start_position` | kOff / K0 | 随 K 迭代递增 |
| `m_step` | n1PerCore | 一次加载本核全部 N1 |
| `k_step` | CeilDiv(kL0, K0) | 本次 K 切占几个 K0 block |
| `k_src_stride` | n1PerCore | L1 FractalZ N 方向 stride |
| `k_dst_stride` | n1PerCore | L0B N 方向 stride |

条数：`kL0Iters × numMChunks`。各 mL0 切块间 LOAD2D 参数相同（weight 与 M 无关）。

---

### MAD 流水 — MMAD

| 字段 | 典型值 | 含义 |
|------|--------|------|
| `m` | curMAlign | 本 mL0 切块 |
| `k` | kL0 | — |
| `n` | singleCoreCo | N 全载 L0B |
| `cmatrixSource` | 1（每 mL0 切块首次） / 0 | 首次从 CO2 读 bias |
| `cinitial` | 0 | — |
| `unitflag` | 3（末次 K）/ 2（其余） | 末次通知 Fixpipe |

条数：`kL0Iters × numMChunks`。

---

### Fixp 流水 — LOOP3_PARA（SPR，Fixpipe 前置）

| 字段 | 典型值 | 含义 |
|------|--------|------|
| `loop3_size` | 1 | — |
| `loop3_src_stride` | 0 | — |
| `loop3_dst_stride` | 0 | 单 tile 写出，无第 3 层 loop 跨距 |

---

### Fixp 流水 — FIX_L0C_TO_DST（L0C→GM）

| 字段 | 典型值 | 含义 | kernel 映射 |
|------|--------|------|-------------|
| `n` | actualCo | 本核有效通道 | `fp.nSize` |
| `m` | curM | 本 mL0 切块实际 M | `fp.mSize` |
| `loop1_src_stride` | curMAlign | L0C 行 stride | `fp.srcStride` |
| `loop2_dst_stride` | hout × wout | GM 相邻 channel 间 M stride | `fp.dstStride` |
| `unitflag` | 3 | 与末次 MMAD 握手的 flip 同步 | `fp.unitFlag` |

条数：`numMChunks`。GM 偏移每块递增 `mOff × sizeof(fp16)`。

**注意**：Fixp 的 `loop2_dst_stride` 仅在本表含义下理解，与 MTE2_NZ_PARA 的
`loop2_dst_stride` 是完全不同的寄存器/指令上下文。

---

## 阶段 1：从 TilingData 推导期望参数

给定 case index，从 `kCaseParams[idx]` 提取：

```
batch, cin, hin, win, cout, kh, kw, strideH, strideW, dilH, dilW,
padT, padB, padL, padR, groups, nDim, hoDim, kL0
```

计算：

```python
hout = (hin + padT + padB - dilH*(kh-1) - 1) // strideH + 1
wout = (win + padL + padR - dilW*(kw-1) - 1) // strideW + 1
cinAligned  = AlignUp(cin, K0)    # INT8: K0=32, FP16: K0=16
coutAligned = AlignUp(cout, 16)
totalM      = hout * wout
singleCoreCo = coutAligned // nDim
singleCoreM  = AlignUp(CeilDiv(totalM, hoDim), 16)
ml0          = AlignUp(min(singleCoreM, AlignUp(totalM,16)), 16)
kTotal       = cinAligned * kh * kw
k1Total      = CeilDiv(kTotal, K0)
n1PerCore    = singleCoreCo // 16
n1Total      = coutAligned // 16
kL0Iters     = CeilDiv(kTotal, kL0)
hoL0         = ComputeHoL0(singleCoreM, singleCoreCo)  # M 方向切块大小
```

对指定 core（blockIdx）分解：

```python
nxm      = nDim * hoDim
batchIdx = blockIdx // nxm
rem      = blockIdx % nxm
nIdx     = rem // hoDim
mIdx     = rem % hoDim
mIdxStart = mIdx * singleCoreM
actualM   = min(singleCoreM, totalM - mIdxStart)
```

Fmap L1 加载 H 范围：

```python
hoStart = mIdxStart // wout
hoEnd   = (mIdxStart + actualM - 1) // wout
hiStart = hoStart * strideH
hiEnd   = hoEnd * strideH + dilH * (kh - 1)
hiTotal = hiEnd - hiStart + 1
padTopL1 = max(0, padT - hiStart)
padBottomL1 = max(0, hiEnd - (hin + padT) + 1)
curHiLoadL1 = hiTotal - padTopL1 - padBottomL1
hiLoadStart = max(0, hiStart - padT)
```

## 阶段 2：校验指令条数

| 指令 | 期望条数 |
|------|----------|
| DN2NZ（fmap） | 1 |
| NDDMA weight | 1 |
| NDDMA bias | 1（hasBias 时） |
| NDDMA scale | 1（INT8 模式） |
| SET_FMATRIX | 1（M 循环前 SetupLoad3DBase 设置一次，L1 几何不变） |
| L3D_RPT | 每个 M 切块 1 条 |
| MOV_L1_TO_BT | 1（bias→CO2，仅第一个 M 切块） |
| LOAD3D | kL0Iters × numMChunks |
| LOAD2D | kL0Iters × numMChunks |
| MMAD | kL0Iters × numMChunks |
| FIX_L0C_TO_DST | numMChunks |

其中 `numMChunks = CeilDiv(actualM, hoL0)`。

## 阶段 3：校验指令参数

按流水顺序校验，字段含义见上文「指令参数字段说明」各节。

**MTE2**：MTE2_NZ_PARA → DN2NZ → NDDMA×3

**MTE1**：FMATRIX（1 次）→ 每 mL0 块：L3D_RPT → [K 循环：LOAD3D + LOAD2D]；首块首 K：MOV_L1_TO_BT

**MAD**：每 K 迭代 MMAD

**Fixp**：每 mL0 块 LOOP3_PARA + FIX_L0C_TO_DST

## 阶段 4：校验地址偏移

- **Weight NDDMA**（nDim > 1 时 strided DataCopy）：
  - blkLen = n1PerCore * GN0 * K0 / 32（每个 K1 行的 block 数）
  - srcGap = (n1Total - n1PerCore) * GN0 * K0 / 32
  - burstnum = k1Total

- **Load3D posK → (kpos, ic)**：`posK = kpos * cinAligned + ic`
  - kpos 范围 0..kh*kw-1
  - ic 范围 0..cinAligned-K0，步长 K0

- **Fixpipe 输出 GM 偏移**：每个 M 切块为 `mIdxStart + mOff`

- **L1 布局**：`[fmap | weight | bias | scale]`，校验 NDDMA 的 XD 地址

## 阶段 5：Fixpipe 时序校验

除参数外，必须按 **ts 时间戳** 检查 FIX 与 MMAD 的因果关系：

```
对每个 M 切块 i：
  1. 该块最后一次 MMAD（unitflag=3）的 ts
  2. FIX[i] 的 ts 必须 > 最后一次 MMAD 的 ts
  3. FIX[i] 的 GM 偏移 = mOff * sizeof(fp16)
```

**常见 bug**：第一个 M 切块的 FIX 在 MMAD 之前触发（unitflag 初始 flip
状态不对），导致 chunk0 输出为 garbage，而 chunk1+ 正常。若精度显示仅第一个
M 切块全错，优先查 FIX/MMAD 时序而非 LOAD3D 参数。

## 搭配 SPR 寄存器指令

SPR 配置与后续指令绑定，按流水分别解析：

| 流水 | SPR 类型 | 后续指令 | 解析函数 |
|------|----------|----------|----------|
| MTE2 | MTE2_NZ_PARA | DN2NZ | `parse_dn2nz_para` |
| MTE1 | FMATRIX | LOAD3D | `parse_fmatrix` |
| MTE1 | L3D_RPT | LOAD3D | `parse_l3drpt` |
| MTE1 | PADDING | LOAD3D | 值为 0 |
| Fixp | LOOP3_PARA | FIX_L0C_TO_DST | `parse_loop3para` |
