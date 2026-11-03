# conv3d_v2 Weight 5HD 内置转置设计方案（960）

> 目标芯片：Ascend 960（`blockDim = 64`，cube:vector = **1:1**，64 AIC + 64 AIV）。
> 参考：conv2d_v2 的 weight 5HD 数据通路（只复用"思路 + 关键指令 `TransDataTo5HD`/`Nd2Nz`/credit-2 同步"，
> **循环/同步逻辑不用 950 穿刺版的 S 镜像骨架**）。

---

## 1. 背景与目标

把 weight 的转置（NCDHW → 5HD-3D）**融合进 conv3d_v2 算子内部**：

```text
AIV: GM NCDHW ──MTE2──> UB(in 半区) ──TransDataTo5HD──> UB(out 半区) ──MTE3──> GM workspace(5HD-3D)
AIC: 等 AIV 通知 ──MTE1 Nd2Nz──> L1 BL1（FZ-3D 契约布局）→ 后续 LoadBL0/Mmad 不变
```

转置（AIV）与卷积（AIC）并行流水，省去独立 transpose 算子的 GM 往返与 launch 开销。
3D 无旧 vgather 路径、无 `weightUbTrans` 处理逻辑，均需参照 2D 新增。

---

## 2. 使能条件

以下条件**全部满足**才走 5HD 内置转置路径：

| # | 条件 | 说明 |
| --- | --- | --- |
| 1 | 960 芯片 | 平台限定 |
| 2 | 非 1×1（`kh*kw >= 2`） | 1×1 走既有连续 Nd2Nz 快路径；**无 kh*kw×dtype 上界**，hw 预算由 #5 的 UB 条件承担 |
| 3 | `cout > 64` | N 方向工作量 |
| 4 | `cin > 64` | K 方向工作量 |
| 5 | `c0 × AlignB(kh*kw×dtype, 32B) <= ubSize/2` | 最小转置组装进半块 UB；`c0 = 16`（16/32 位档）或 `32`（8 位档） |
| 6 | weight = **NCDHW**、**groups == 1** | 沿用 2D 前提 |

**dtype 不限定**（`TransDataTo5HD` 支持 fp16/bf16/fp32/int16/int32/int8/uint8 等；1 字节档 int8/uint8/hifloat8 统一走 uint8 位平面视图）。

> `IsWeight5HDMode3D` 现实现"非 1×1 + `cout>64` + `cin>64` + NCDHW/groups==1 + kBL1 fullload 或双缓冲
> + c0×AlignB(kh*kw×dtype,32)<=ubSize/2"（c0 区分 8 位档=32、16/32 位档=16）。`cin` 非 16 倍数、`kBL1` 对齐等由 kernel 补零/tiling 阶段兜底，不进使能条件。

---

## 3. 数据布局（全程五步）

weight 转置端到端的每一步布局：

| 步骤 | 位置 | 布局 | 说明 |
| --- | --- | --- | --- |
| ① 源 | GM filter | `[n][cin][dk][hw]` | NCDHW 原始布局，`hw=kh*kw`；固定 dk 时相邻 cin 间隔 `kd*hw` |
| ② in 半区 | UB | `[cout][dk][cin][rowElems]` | 一个 UB tile；`rowElems=alignB(hw*dtype,32)/dtype`（每 cin 行 pad 到 32B） |
| ③ out 半区 | UB | `[cout][dk][c1][hw][c0]` | TransDataTo5HD 输出；一个 c1 tile 占 `k0*rowElems` 元素（=16 DataBlock，含 pad） |
| ④ 5HD 落盘 | GM workspace | `[n][dk][c1][hw][c0]` | **dk 最外层**；`c1 = CeilDiv(cin,c0)`、`c0 = 16`（8 位档 32） |
| ⑤ BL1 | L1 | `[k1][n][c0]` | FZ-3D，`k1 = dk→c1→hw` 顺序，与 Dn2Nz 契约一致 |

**workspace 5HD 地址公式**：

```text
addr(n, dk, c1, hw, c0) = ((n*KD + dk)*C1total + c1)*HW*C0 + hw*C0 + c0
```

其中 `C1total = CeilDiv(CIN, C0)`（= `AlignB(CIN,C0)/C0`，cin 非 C0 倍数时尾 c1 用补零通道占位）、`HW = kh*kw`、`C0 = 16`（8 位档 32）。

**一个 n 内的 K 展平顺序 = `dk → c1 → hw → c0`（dk 最外层）**，与 FZ-3D 的 k1 顺序（dk → c1 → hw）一致，
因此 cube 侧 `Nd2Nz` 直接把 5HD 的 `[n][K展平]` 按 c0（16）分组，即可产出与 `Dn2Nz` 相同的 FZ-3D，下游 LoadBL0/Mmad 不变。

元素总数与原 NCDHW 相同（纯重排）；各 chunk 写互不相交切片、结果常驻 GM。

---

## 4. 两层结构（核心）

**chunk 与 UB tile 是两层，粒度不同**：

| 层 | 粒度 | 切分 | 归属 |
| --- | --- | --- | --- |
| **chunk**（CV 同步一次） | `cout × kBL1` | **dk 方向切、cin 完整**（kBL1 = dk_sub × AlignB(cin,k0) × hw） | AIC 一次 BL1 装载 |
| **UB tile**（vec 每次处理量） | `bUbKStep = cin_split × kd_split` | 要么切 cin、要么切 kd（case1/case2） | AIV 一次搬入/转置 |

- **一个 chunk 的深度片数** = `dk_sub = kBL1 / (AlignB(cin,k0)*hw)`；cin 恒完整（`AlignB(cin,k0)` 通道，不切）。
- **chunk 内 UB tile 二维循环**：cin 方向 `CeilDiv(AlignB(cin,k0), cin_split)` 个（从 0 切）× dk 方向 `CeilDiv(dkChunk, kd_split)` 个。
- `kBL1` 是 L1 tiling 的独立值（**不覆盖**为 `bUbKStep×hw`）。

### 4.1 符号约定（区分 kd / dk / dk_sub / kd_split）

这些名字容易混，先列清楚：

| 符号 | 是什么 | 例子 |
| --- | --- | --- |
| `kd`（td->kd） | **总深度片数**（标量） | 4 |
| `dk` | **深度片索引**（循环变量 0..kd-1） | 0,1,2,3 |
| `dk_sub`（dkPerChunk） | 一个 chunk 的深度片数（标量）= `kBL1/(AlignB(cin,k0)*hw)` | 2 |
| `kd_split` | 一个 UB tile 的深度片数（host 搜出） | 2 |

- "一个 dk 片" = 固定某个深度位置的**所有 cin 通道 × hw**（最细深度粒度）。
- "分 kd 块"不是"再切 dk 内部"，而是"把多个 dk 片分组"。

### 4.2 为什么 chunk 按 dk 切（kBL1 的语义）

`kBL1` 由 L1 tiling 计算（`conv3d_api_tiling_algorithm.cpp:396`）：

```text
kBL1 = singlekD * singleCi1 * ci0HkWk
     = dk_sub  * CeilDiv(cin,16) * (hw*16)
```

三个因子分别是：`dk_sub`=**深度片数（切分）**、`singleCi1`=**完整 cin 的 c1 组数**、`ci0HkWk`=**hw×16**。

所以 `kBL1 = dk_sub 片深度 × 完整 cin × hw`——**一次 BL1 装载天然是"按深度切、cin 完整"**，这就是 chunk 按 dk 切、cin 完整的原因。

（`GetL1TilingRange` 里 `kBL1Range` 的第二类 `dk * singleCi1`（dk=2..kd）正是"dk 片 × 完整 cin"，weight 5HD 的 fullload/双缓冲走这类。)

### 4.3 chunk 内循环层级（为什么 cout → cin → kd）

一个 chunk（cout 窗口 × dk_sub 片 × cin 完整）塞不进 UB，内部按三层循环切：

```text
for (cout 批) {      ← ① cout 是分核维，每核 cout 按 bUbNStep 分批
    for (cin 块) {   ← ② cin 块是搬入的"通道块"（不同 cinBase 重新定位源）
        for (kd 块) { ← ③ dk 片是搬入最细粒度（每个 dk 片一次 DataCopy 搬 cinSplit 通道）
            搬入/转置/搬出   // 一个 UB tile = curCoutSplit × cinSplit × kdSplit 片
        }
    }
}
```

- **cout 最外**：分核维，每核 cout 数 `nCnt = cout/blockDim` 按 `bUbNStep` 分批（对应 2D 的 `for n`）；
- **cin 在 kd 外层**：搬入基本单元是"固定 dk × 连续 cinSplit 通道"（`blockCount=cinSplit`、`srcStride=(kd-1)*hw` 收拢），dk 是最细粒度放最内、cin 块重新定位源地址放 kd 之外；
- **kd 最内**：一个 UB tile 的 `kdSplit` 个 dk 片，逐个 dk 片 `DataCopy`。

### 4.4 深度维的多级切分

```text
kd 个 dk 片
  ├ chunk 之间：按 dk_sub 切（R = CeilDiv(kd, dk_sub) 个 chunk，cin 完整）
  └ chunk 内部：按 kd_split 切（kdTiles = CeilDiv(dkChunk, kd_split) 个 kd 块，每个 kd 块 = kd_split 个 dk 片）
```

注意：源 NCDHW 物理上是 cin 最外层（`[n][cin][kd][hw]`），chunk 按 dk 切说的是**转置后（in 半区/5HD 的 dk 最外层）**的切分方式；源里的 cin 最外层只是 CopyIn 要"跳着取、重排"的输入布局，不决定 chunk 切分方向。

---

## 5. UB tiling 搜索

UB tile 是 chunk 内再细分，**K 方向上界 = 一个 chunk 的 K**（cin 完整 `AlignB(cin,k0)` × `dk_sub` 片）。

- **case1（切 cin，dk 完整）**：只在 cin 方向切（按 `c0=16` 缩）。
- **case2（cin 完整，切 dk）**：cin 不切（= 完整 `AlignB(cin,k0)`），dk 方向切（按 1 缩）。

搜索（倒着，K 优先、N 次之）：

1. K 方向从 `cinSplit = AlignB(cin,k0)`（完整 cin）、`kdSplit = dk_sub`（chunk 深度片数）开始，塞不下先缩 kd（case2）、kd=1 后再缩 cin（case1），
   约束 `cin_split × kd_split × alignHwByte ≤ halfUb`；
2. N 方向**独立搜** `coutSplit = halfUb/(cin_split × kd_split × alignHwByte)`，封顶 orgCo（不依赖 singleCo/nDim）。

**UB tile 排布（方案 B，一次放 kd_split 片）**：in 半区 `[cout][dk][cin][rowElems]`，out 半区 `[cout][dk][c1][hw][c0]`。

**tiling 字段**：`bUbKStep = cin_split × kd_split`（**不乘 kh*kw**）、`bUbNStep = cout_split`。
**反解**（基准是完整 cin = `AlignB(cin,k0)`）：`kdSplit = CeilDiv(bUbKStep, AlignB(cin,k0))`（==1 case1，>1 case2）、`cinSplit = bUbKStep/kdSplit`。
**尾块**：chunk / UB tile 尾块（K 不满 kBL1、cin/kd 不满 cin_split/kd_split）由 kernel 侧 CeilDiv + 收缩处理，**host 不保证整除**。

---

## 6. 循环与 CV 同步协议

核心原则：**V 转一次就常驻 GM，C 后续重访直接读**，CV 同步只覆盖"所有 chunk 首次转完"之前。

- **V 外循环次数 R** = weight dk 方向 kBL1 切分次数 = `CeilDiv(AlignB(cin,k0) × kd × hw, kBL1)`（totalK 用 AlignB 对齐的 cin，保证 R 与 chunk 几何同口径）。V 只转 R 次，无空转轮。
- **CV 同步**（credit = 2，受 evenid 数量限制）：
  - V 每 chunk：`[s>=2] WaitFlag(RECEIPT)` → 转 chunk → `SetFlag/WaitFlag<mode0>(barrier)` → `SetFlag(mode2, READY)`；
  - C 前 R 次装载：`WaitFlag(READY)` → Nd2Nz → `[s<R && s+2<R] SetFlag(RECEIPT)`；
  - C 用全局计数器 `weight5hdLoadCount` 统计 BL1 载入总次数，到 R 后 CV 同步停止（之后 5HD 已全量落盘，直接读 GM）；
  - 回执门控 `s < R && s+2 < R`，C 最后两次不发 RECEIPT（无消费者），Set/Wait 严格 1:1 无残留。
- flag id：`BARRIER_ID=8`（mode-0 全 AIV barrier）、`READY_ID=9`、`RECEIPT_ID=10`（mode-2）。

---

## 7. tiling 部分（host）

- 判定函数 `IsWeight5HDMode3D`（api tiling 定义；repo tiling 复用同一判定对齐）。
- 命中后写 `bUbKStep`/`bUbNStep`（真实 UB 切分，非 2D 的占位标记）；未命中置 0 回退 Dn2Nz。
- `kBL1` **不覆盖**（L1 tiling 独立，chunk 粒度）。
- workspace：user workspace 追加 `cout × cin × kd × kh × kw × sizeof(WeightT)`。
- tiling key：现有 key 无 WeightUbTrans 位，**新增 1 bit** 传递"走 5HD"；SEL 锁 `MIX_AIC_AUTO`（960 1:1）。

---

## 8. 指令与参数（关键参数 + 为什么这样配 + 布局转换）

> 全程布局链路（见 §3）：`NCDHW [n][cin][dk][hw]` → 搬入 `[cout][dk][cin][rowElems]` → 转置 `[cout][dk][c1][hw][c0]` → 落盘 `[n][dk][c1][hw][c0]` → Nd2Nz `[k1][n][c0]`。
> 其中 `rowElems = alignB(hw*dtype,32)/dtype`（每行 pad 到 32B 的元素数）、`k0 = c0 = 16`。

### 8.1 AIV 搬入（DataCopyPad，GM NCDHW → UB in）

**干什么**：搬入一个 UB tile 的 K 切片，顺带做两件事——①把离散的 cin 收拢成连续；②把 dk 维从 cin 内部提到外层（`NCDHW → NDCHW`）。

| 参数 | 值 | 为什么 |
| --- | --- | --- |
| `blockLen` | `hw × dtype` | 一块 = 一个 cin 通道的一行 hw |
| `blockCount` | `readCnt` | 真实 cin 通道数（CopyIn 里动态设；`coverCnt` 是对齐覆盖数，两者差由 `ZeroPadTail` 补零） |
| `srcStride` | `(kd-1) × hw × dtype` | 源空隙：固定 dk 相邻 cin 隔 `kd*hw`，块本身占 hw，空隙 `(kd-1)*hw` |
| `dstStride` | 0 | 目的连续放，收拢成连续 c1 |
| `isPad` | true | 每块 pad 到 32B |
| `rightPadding` | `(alignHwByte - hw*dtype)/dtype` | 每行右侧补 0 个数 |
| `paddingValue` | 0 | pad 填 0 |

**布局转换**：源 `[n][cin][dk][hw]`（cin 外层、dk 内层）→ in 半区 `[cout][dk][cin][rowElems]`（dk 外层、cin 内层）。等价于交换 cin/dk 顺序（`NCDHW → NDCHW`）。

### 8.2 TransDataTo5HD（UB in → UB out，**c1 内部转置**）

**干什么**：一次 repeat 转一个 c1 tile（512B=16 datablock），把 `[C0][HW]` 转成 `[HW][C0]`。n、dk 维靠外层循环，多组 c1 靠 repeat。
当 `hw×dtype > 32` 时一行跨 `m = dbPerRow = rowElems/(32/dtype)` 个 datablock，每条指令只指 1 个 32B DB，故按行内 DB 序号 j 拆 m 次调用。

| 参数 | 值 | 为什么 |
| --- | --- | --- |
| `srcList[16]` | `srcTile[i*rowElems + j*elemsPerDb]` | 16 个源 datablock 地址 = 16 个 c0 通道行首 + 第 j 个 DB 偏移（`elemsPerDb = 32/dtype`） |
| `dstList[16]` | `dstTile[j*(512/dtype) + i*k0]` | 16 个目的 datablock 地址；j 偏移按 512B 算，i 按 c0 通道步进 |
| `repeatTimes` | `batchCnt`（≤255） | 一次转 batchCnt 个 c1 tile，超 255 分批 |
| `srcRepStride/dstRepStride` | `groupStrideDb = k0*rowElems*dtype/32` | 相邻 c1 tile 步进 = 一个 c1 tile 大小（DB） |
| `srcHighHalf/dstHighHalf` | false | 只 int8 用，half 填 false |

**转置规则（half 16 位）**：指令循环 16 次，第 j 次从 16 个 c0 通道的同一位置各取一个数，组成新 datablock = 第 j 个 hw 位置 × 16 通道，即 `[16行][16列] → [16行][16列]` 转置。`m > 1` 时拆 m 次调用，每次转一行内的一个 DB 段，m 次拼成完整一行。

**布局转换**：in 半区 `[cin][rowElems]`（16 通道 × 32B 行）→ out 半区 `[hw][c0]`（32B 行 × 16 通道）。

### 8.3 AIV 搬出（DataCopyPad，UB out → GM 5HD）

**干什么**：把 out 半区的 c1 tile 写回 GM，并挤掉 UB 里的 pad（UB 里 c1 tile pad 到 512B，GM 里紧密无 pad）。

`srcStride/dstStride` 的语义是"**前一块结束地址 → 后一块起始地址**的空隙"：

| 参数 | 值 | 为什么 |
| --- | --- | --- |
| `blockLen` | `hw × k0 × dtype` | 一块 = 一个 c1 tile 有效数据（hw×16 通道） |
| `blockCount` | `curC1Cnt` | 搬 curC1Cnt 个 c1 tile |
| `srcStride` | `(rowElems-hw) × k0 × dtype / 32` | 源空隙 = pad 部分（UB 里 c1 tile 占 512B，有效 hw*k0*dtype，空隙是 pad） |
| `dstStride` | 0 | 目的紧密，GM 无 pad 空隙 |

**布局转换**：out 半区 `[cout][dk][c1][hw][c0]`（含 pad，每 tile 512B）→ GM `[n][dk][c1][hw][c0]`（紧密，每 tile `hw*k0*dtype`）。落盘结果就是 5HD `NDC1HWC0`。

### 8.4 AIC Nd2Nz（GM 5HD → L1 BL1，**一次转整个 kBL1**）

**干什么**：cube 侧把 5HD 的 `[n][K展平]`（K 展平 = dk→c1→hw→c0）按 c0 分组转 FZ-3D `[k1][n][c0]`（k1 = dk→c1→hw），与 Dn2Nz 契约一致。

| 参数 | 值 | 为什么 |
| --- | --- | --- |
| `ndNum` | 1 | 1 个 ND 矩阵 |
| `nValue` | `curNBL1` | N = 一次装载的 cout 数（尾块收敛） |
| `dValue` | `curKBL1` | D = 一次装载的 K 量（尾块收敛） |
| `srcDValue` | `totalK = c1Total × kd × hw × k0` | 源 D 维跨度 = 一个 n 的 K 总长（c1Total = CeilDiv(cin,k0) → totalK = AlignB(cin,k0)×kd×hw） |
| `srcNdMatrixStride` | 0 | 单矩阵，无矩阵间步进 |
| `dstNzC0Stride` | `nBL1` | 相邻 hw 的 k1 步距（32B 块单位） |
| `dstNzNStride` | 1 | N 向步进 |
| `dstNzMatrixStride` | 0 | 单矩阵 |

**布局转换**：GM `[n][dk][c1][hw][c0]` → BL1 `[k1][n][c0]`，k1 顺序 `dk→c1→hw`（K 线性展平按 c0 分组）。kBL1Tail 按真实 cin 算的不对齐问题，5HD 路径内部自算 `kBL1TailAligned = totalK % kBL1` 兜底，避免 Nd2Nz dValue 跨不完整 k1 打乱 NZ 布局。3510 是 64 位 stride（srcDValue uint64），totalK 不超 16 位限制，无需 ndNum 拆矩阵。

---

## 9. 实现要点

### 9.1 AIV（`conv3d_v2_weight_5hd_impl.h`）

- `Weight5HDInitKValue`：R = CeilDiv(cin×kd×hw, kBL1)，存 `weight5hdChunkNum`。
- `Weight5HDVecInit`：分核 `aivNum = blockDim × VEC_NUM`（满核）、`aivIdx = GetBlockIdx()` + in/out 半区 InitBuffer（`bUbNStep × cinSplit × kdSplit × rowElems`）+ UB 刷 0（只刷输入半区）。
- `Weight5HDVecImpl`：R 次外循环 + credit-2 + mode-0 barrier + mode-2 READY。
- `Weight5HDConvertChunk`（三层循环：cout 批（最外层，每批 bUbNStep 个 cout）→ cin 块 → kd 块，每个 UB tile = curCoutSplit 个 cout × cin 块 × kd 块含 kdSplit 片）：
  - chunk 按 dk 切（`dkPerChunk/dkBegin/dkChunk`，尾 chunk 收窄），cin 完整（`cinAlign_ = AlignB(cin,k0)` 覆盖范围，从 0 切）；
  - `SetParams` 一次算好 cin/kd 切分 + cout 窗口 + 搬入/搬出参数 + 流水事件；
  - **cin 非 k0 倍数时的尾块处理**：`coverCnt`（对齐覆盖，恒 k0 倍数，转置/写出用）vs `readCnt`（真实读取，CopyIn blockCount，防越界），`[readCnt, coverCnt)` 行由 `ZeroPadTail` 补 0（等价普通路径 pad 虚拟通道）；
  - 三函数 `CopyIn/ZeroPadTail/TransTo5HD/CopyOut` 各自内部按 kdSplit 片一次处理完（dk 循环收进函数内）；
  - 四组流水同步（V_MTE2 / MTE2_V / V_MTE3 / MTE3_MTE2）。
- UB 半区排布：in `[cout][dk][cin][rowElems]`，out `[cout][dk][c1][hw][c0]`。

### 9.2 AIC（`conv3d_v2_instr_base_impl.h`）

- `LoadBL1From5HD`：一次 Nd2Nz 转整个 kBL1（参数见 §8.4），尾块收敛。
- `BL1WaitReady/BL1ReadDone/BL1SyncLoadQueued`：前 R 次装载同步 + 载入计数 + 回执门控。
- BL1 缓冲走 `queueBL1` TQue（depth=2），`FreeL1Tensor` 放开（`!weightUbTrans || weight5HDFlag`）。

---

## 10. 与 2D 穿刺版差异

| 项 | 2D 穿刺版（950） | 3D 完备版（960） |
| --- | --- | --- |
| 核型 | `MIX_AIC_1_2` | `MIX_AIC_AUTO`（1:1） |
| 分核 | 借位标记（=kBL1/nBL1） | 满核 `blockDim × VEC_NUM` 均分 cout |
| chunk 粒度 | `kBL1`（K 只有 cin×hw） | `kBL1`（K 有 cin×kd×hw，**dk 方向切、cin 完整**） |
| UB tile | 单 c1 批 | `cin_split × kd_split`（case1/case2）+ `cout_split`，UB 一次放 kd_split 片 |
| V 外循环 | S 次（镜像 C 装载，含空转轮） | **R 次（= dk 方向 kBL1 切分次数）** |
| C 同步范围 | 每次装载都同步 | 前 R 次同步，之后计数停 |
| 回执门控 | `s+2<S` | `s<R && s+2<R` |
| workspace | `workspace + 0` | user workspace 区（`GetUserWorkspace`） |
| 新增 | 无 dk 维 | dk 维（case1/case2）+ 尾块处理（cin 尾 tile 补零）+ 方案 B 多片 UB + hw×dtype>32 拆多次转置 |

---
