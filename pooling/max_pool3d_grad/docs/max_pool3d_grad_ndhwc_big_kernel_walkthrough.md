# MaxPool3dGrad NDHWC BigKernel 代码精读手册（Review 备考）

> 对象：完全没写过 Ascend C 的自己。读完目标：能画出数据流、能解释每个函数为什么存在、能接住 review 的大部分提问。
> 行号对应当前 `op_kernel/arch35/max_pool3d_grad_ndhwc_big_kernel.h`（后续编辑会漂移，以函数名为锚）。
> 贯穿全文的运行示例：`x=(1,6,6,6,32), k=(6,6,6), s=1, VALID`（即用例 0）——C=32，窗口=整个输入 216 个位置，输出 1 个位置。

---

## 0. 算子在算什么（先忘掉代码）

maxpool 反向的数学定义：

```
y[i] = Σ ( 对每个输出位置 o )  grads[o]   当且仅当 i 是 o 的窗口里 max 所在的位置
```

三个难点决定了整个模板的形态：
1. **op 不吃 indices 输入**（只有 orig_x/orig_y/grads）→ 必须重算一遍前向找出"max 在哪"
2. **找位置要按通道独立**（channel c 的 max 位置和 channel c+1 无关）→ 所有"max 归约"都是 32/128 条 lane 并行
3. **多个输出的 max 可能落在同一个输入位置**（overlap 时）→ 反向是"散射累加"，有写冲突

我们的解法一句话：**每个核独占一个完整的 N（D×H×W×C 全量），正向在 UB 里重算 argmax，反向在 UB 里把 grads 原地累加，全程不落 GM、不需要核间同步。**

---

## 1. 全景数据流（背下这张图）

```
每核: 领 1 个 N（Process :276 的 for 循环）
│
├─ Forward（:504 ForwardBigKernel）
│    对该 N 的每个池化输出位置：
│      CalcKernelSize(:740)   算窗口在输入里的边界（pad 裁剪）
│      CopyInMultiRows_3D(:788)  整窗 kv×C 一次 DataCopy 进 UB
│      ComputeSingleArgmax(:960)  32 条 lane 各自扫窗口 → max + argmax
│    → argmax 写入 argmaxBuff_（UB，布局：[窗口序号][C]）
│
├─ Backward（:1054 BackwardScatter）
│    CopyInGrad(:427)      grads tile 进 UB
│    BackwardCompute(:1083)  逐批：gather grads + gather argmax
│                           → rebase 成 y tile 内偏移
│                           → gather(acc) + add + scatter(acc) 累加
│    fp32 y tile → Cast 回 fp16
│
└─ CopyOut(:459)   y tile → GM
```

UB 里常驻的三块（Init :227 分配）：
- `argmaxBuff_`：正向产物，反向消费——**两半的交接面**
- `forwardBufPool_`：暂存窗口（正向）；`backwardBufPool_`：grads+y tile（反向）——两者 alias 同一块 UB，分时复用
- `maxValBufBigKernel_`：切窗合并时暂存各段 max

---

## 2. Ascend C 最小概念集（看代码前必须会的 8 个词）

| 概念 | 人话 | 在我们代码里的样子 |
|---|---|---|
| GM / UB | 显存 / 片上缓存(192KB)。UB 快但小，一切计算发生在 UB | GlobalTensor<T> 是 GM 视图；LocalTensor/TBuf 是 UB |
| TPipe / TBuf / TQue | UB 内存管理器 / 纯缓存区 / 带同步的队列 | :229-240 InitBuffer/InitBufPool |
| TBufPool + alias | 两块 pool 指向同一片 UB，分时复用 | :239-240 forward/backward 两个 pool 互为别名，用完 Reset |
| Vector 寄存器 | 256B 的计算寄存器，一次算 128 个 fp16 或 64 个 fp32 | Reg::RegTensor<T> |
| lane | 寄存器里"一格"= 一个元素。lane l = 第 l 个元素 | 我们固定把 lane 当通道用 |
| Mask | 本批实际有效的 lane 数（尾部不满） | Reg::UpdateMask<T>(mk) |
| GM/UB 搬运 | DataCopy（对齐块）/ DataCopyPad（任意长，落对齐槽） | CopyIn 系列全是 DataCopyPad |
| Gather/Scatter | 按"每 lane 一个偏移"从 UB 随机读/写 | DataCopyGather/DataCopyScatter，反向累加的核心 |

**一个心智模型**：把 UB 想成一个巨大的数组，Vector 指令一次处理其中 128 格；Gather/Scatter 就是"带下标数组的高级版 memcpy"。

---

## 3. Process 与 ScalarCompute（:276, :302）——"我在哪、我管多大"

```cpp
for (loopNum < curCoreProcessNum_) {      // 每核领 normalCoreProcessNum 个 N
    ScalarCompute(loopNum);               // 算出这是第几个 N、边界在哪
    Forward(); Backward(); CopyOut();
}
```

ScalarCompute 做三件事：
1. **五级分解**：baseBlockIdx 按 N→C→D→H→W 拆出各轴 tile 索引。大 kernel 下 C/D/H/W 的 outer 恒为 1（整面归核），**只有 N 在分核**——所以这个五级分解实际就是"我是第几个 N"
2. **PStart/PEnd**（:334-353）：给定 tile 的输入区间 [yStart, yEnd]，算出**覆盖它的窗口编号范围** `[PStart, PEnd)`：
   - `PStart(x) = 第一个"窗口终点 > x"的窗口号 = (x+pad−effK)/s + 1`
   - `PEnd(x)  = 最后一个"窗口起点 ≤ x"的窗口号 + 1 = (x+pad)/s + 1`
   - 这是**反向专用公式**（正向公式是"窗口起点覆盖"，别混）。数值例子：in=8, k=8, s=7 → 输出 1 个位置，PStart(0)=0、PEnd(7)=min(7/7+1, 1)=1 → 扫 1 个窗口 ✓
3. **派生量**：`yPlaneHw = wOut·cAligned`（y tile 里 H 行跨度）、`yPlaneD = hOut·yPlaneHw`、`inHw/inW`（把 argmax 展平索引拆回 d/h/w 用的除数）、`yTilePerN_`（fp32 y tile 每个 N 的元素数）

**Review 预演 Q：为什么 C/D/H/W 不切分？** 因为"整面归核"是正确性地基：核内所有窗口的 argmax 必然落在本核 y tile 内，散射不需要跨核协调。代价是并行度=N、shape 受 UB 限制（phase-1 已知取舍）。

---

## 4. 正向：找 argmax（:504-:1002）

### 4.1 ForwardBigKernel（:504）——四重标量循环

```cpp
argmax 全量初始化为 -1（后来改为冗余：每窗口必被覆盖写）
for n / d / h / w（遍历 [PStart, PEnd) 的每个池化输出位置）:
    CalcKernelSize(...)          // 该窗口在输入里的真实边界
    if 窗口体积×C ≤ maxCount_: NoSplit（整窗一次进 UB）
    else: SplitKernelProcess(...) // 三级切窗 + 合并（当前 tiling 下不可达，见 §7 Q9）
    bufferOffset = 窗口线性序号 × C   // argmaxBuff_ 里的写位置
```

### 4.2 CalcKernelSize（:740）——pad 裁剪

窗口原点 = `输出位置 × stride − pad`，可能为负（前 pad）或超出输入（后侧）。三维各自夹逼：

```cpp
if (curOriginD < 0) { curKD += curOriginD; curOriginD = 0; }   // 前越界：窗口缩短
if (curOriginD + curKD > dX) { curKD = dX − curOriginD; }      // 后越界：窗口缩短
if (curKD <= 0) continue;   // 整窗都在 pad 里：跳过（argmax 留原值，反向不散射）
```

### 4.3 CopyInMultiRows_3D（:788）——暂存布局（本文件最容易踩坑的函数）

把窗口按 **W 槽为块**搬进 UB：

```
extParams.blockCount = curKW        // 块数 = 窗口宽度的槽位数
extParams.blockLen   = cDim·2B      // 每块 = 一个空间位置的 C 个通道
extParams.dstStride  = 0            // 默认 Normal 模式：每块自动落到 32B 对齐槽位
loop1 (H 行): loop1DstStride = kW·cAlignedC  // 跨 H 行
loop2 (D 面): loop2DstStride = kH·kW·cAlignedC // 跨 D 面
```

**暂存布局 = [d][h][w槽][cAlignedC]**（cAlignedC = C 向上对齐到 32B）。两个历史教训都在这：
- 坑账 #8：Normal 模式逐块 32B 对齐 ↔ Compute 的 `AddrReg(w, cAlignedC)` 必须配套——C 非 16 倍数时紧凑布局会读错位（σ(c)=2c 指纹的来源）
- 32B 块间可能出现对齐空洞，所以 compute 的行距必须用 cAlignedC 而不是 cDim

### 4.4 ComputeSingleArgmax（:960）——模板的心脏

逐 c0 段（C≤128 时只有一段）做向量归约：

```cpp
Reg::Duplicate(maxReg, -inf, mask);        // 每条 lane 的 max 初值
Reg::Duplicate(idxReg, curOriginIndex, mask); // argmax 初值 = 窗口原点（first-occurrence 语义）
for d / h / w:                             // 标量三重循环遍历窗口
    srcAddr = base + d·planeStride + h·rowStride + c0;
    Reg::AddrReg offset = CreateAddrReg<T>(w, cAlignedC);  // w 维按对齐槽距步进
    Reg::LoadAlign(xReg, srcAddr, offset);  // 一次装入 128 元素，lane l = 通道 l
    Compare GT(x, max)   → gtMask          // 严格大于才更新 → 保持首个出现
    Compare NE(x, x)     → neMask          // x≠x 即 NaN → NaN 也要传播
    Select(max, x, max, gt|ne)             // 更新 max
    Select(idx, candReg, idx, gt|ne)       // 同步更新 argmax
    // candReg = curOriginIndex + d·hOut·wOut + h·wOut + w（该元素的输入空间展平索引）
StoreUnAlign(idxDst, idx, 16)              // 每通道一个 int32 argmax 写入 argmaxBuff_
```

**三个必须能脱口而出的点**：
1. **lane 即通道**：LoadAlign 装入槽内的连续 C 个元素，lane l 就是通道 l；归约发生在 (d,h,w) 循环上，lane 之间互不干扰
2. **first-occurrence**：GT 是严格大于，平局不更新 → argmax = 首个最大值位置，与 PyTorch 一致
3. **NaN 语义**：NE(x,x) 为真即 NaN → 会覆盖 idx（NaN 传播），这是继承自库内的口径

---

## 5. 反向：散射累加（:1054-:1160）

### 5.1 BackwardScatter（:1054）——三步走

```cpp
yLocal = Alloc(outputBufferSize); Duplicate(yLocal, 0);   // fp32 y tile 清零
BackwardCompute(...)                                       // 累加（下节）
Cast(yLocal, yLocal, CAST_RINT, n)                         // fp32 → 原 dtype（in-place，安全）
EnQue → CopyOut
```

### 5.2 CopyInGrad（:427）

grads 整 tile 进 UB，布局 [窗口][cAligned]——与 BackwardCompute 的 gather 偏移一致。

### 5.3 BackwardCompute（:1083）——反向的心脏

本批 = 一个输出位置的 32 个通道（concW=1，mk=32 条 lane）。每批四步：

```cpp
// ① lane 分解：lane → 通道号
Arange(laneIdxReg, 0);                       // 0,1,2,...
cLaneReg = laneIdx − (laneIdx/cCnt)·cCnt;    // = lane % C = 通道号
                                             // （64-lane 分块后实际是 cBase + lane，见 §6）

// ② 两个 gather
grads gather:  offset = seg·cAligned + cLane → DataCopyGather(gReg, gradBaseAddr, off)
argmax gather: offset = seg·cCnt + cLane     → DataCopyGather(amReg, amBaseAddr, off)

// ③ rebase：argmax（输入空间展平索引）→ y tile 内偏移
rel  = am − flatBase                          // flatBase = 本 tile 的输入空间起点
dTmp = rel / inHw;  hTmp = (rel%inHw) / inW;  w = rel%inW
off  = w·cAligned + h·yPlaneHw + d·yPlaneD + cLane
//     └ 这就是 y tile 布局 [d][h][w][cAligned] 的线性地址公式

// ④ UB 内读改写累加
LocalMemBar<VEC_STORE, VEC_LOAD>();          // 上一批 scatter 对本批 gather 的内存序
gather(acc, yTileAddr, off);                  // 读旧值
acc += gF32;                                  // 加本批 grads
scatter(yTileAddr, acc, off);                 // 写回
```

**三个必须能脱口而出的点**：
1. **为什么没有写冲突**：本核拥有整个 N，本批所有 argmax ∈ 本核 y tile；不同批之间的累加靠"上一批写完、这一批读"的顺序（LocalMemBar 保证）；同批内 offset 各不相同（通道不同/位置不同）——除非数据病态，见 §7 Q5
2. **为什么 fp32**：散射累加要精度；fp16 加一次就丢精度。所以 y tile 用 fp32，收尾一次 cast
3. **为什么 LocalMemBar**：乱序流水下，上一条 scatter 指令可能还没落 UB，本条 gather 就去读——bar 强制"前面的 VEC 写 对后面的 VEC 读 可见"

---

## 6. 你亲手踩过的 5 个坑（review 里最值钱的经验）

| # | 坑 | 一句话 |
|---|---|---|
| 1 | CopyIn 落槽 32B 对齐 ↔ Compute 寻址必须同款 | C 非 16 倍数时紧凑布局读错位（σ(c)=2c 指纹） |
| 2 | `Reg::Move` 是广播不是逐 lane 拷贝 | 通道号要用 Sub 直接算进独立寄存器 |
| 3 | fp16 gather 的 u16 路径单批 ≤ 64 lane | C>64 必须分块（C−64 定律） |
| 4 | fp16 的 mask/比较/cast 全是半寄存器语义 | per-lane 掩码一律 i32/f32 域 |
| 5 | pads 属性是交错序 [dF,dB,hF,hB,wF,wB] | 用例设计的坑，host 校验"out==grads 维度"是最好的自检器 |

---

## 7. Review 预演问答

**Q1 为什么 argmax 不写 GM？** 每核独占整 N，argmax 生产者（正向）和消费者（反向）在同一个核的同一块 UB 里。落 GM 要多一次往返 + 核间同步，零收益。

**Q2 为什么不用原子加？** 原子加是解决"跨核写同一地址"的。本方案跨核无冲突（整 N 归核），核内用 gather-modify-scatter 的顺序累加，语义清晰且 fp32 精度可控。

**Q3 为什么 y 清零在 UB 而不是 GM？** y tile 是本核私有的 UB buffer，每轮循环重新清零即可；清 GM 才需要 InitGlobalMemory + SyncAll。

**Q4 concW 是什么？为什么恒为 1？** 一批寄存器里打包的窗口数（lane = 窗口×通道）。concW>1 时同批多条 lane 可能写同一地址（overlap 窗口 argmax 重合）→ 批内竞争。phase-1 只有 overlap 场景，强制 1。phase-2 非重叠场景才允许 >1。

**Q5 同批内两个 lane 的 scatter 偏移可能相同吗？** 正常数据不会（不同通道写不同 cLane；同通道的 argmax 唯一）。全 -inf 输入是已知边界：argmax 停在窗口原点，多个通道写原点的不同通道槽，仍不冲突。

**Q6 内存预算怎么算？** `total = argmax + max(forward, backward)`；forward = 窗口×2（双缓冲）+ merge；backward = grads×2 + y(fp32)×2。**瓶颈是 y：整个输入体积 ×4 字节**——这就是 shape 天花板 ~2.4 万元素的来源，也是 phase-2 要解决的点。

**Q7 性能瓶颈在哪？** 正向逐窗口 DataCopy（窗口间无流水重叠）+ 反向逐元素 gather/scatter。phase-1 定位功能模板，性能是 phase-2 的事（非重叠场景 concW>1、窗口批处理）。

**Q8 stride > k 的轴怎么办？** 合法（非重叠方向）。PStart/PEnd 逐轴独立计算，窗口集合照常生成；case 42（s=(2,7,2)）专门覆盖。

**Q9 SplitKernelProcess 什么时候走？** 窗口体积×C > inputBufferSize 时。当前 tiling 的 inputBufferSize = kv·cAligned ≥ 窗口体积，**恒不触发**——是预留的死代码（评审时主动说明，避免被问"这段没测过"）。

**Q10 phase-2 要改哪里？** 两选一：y 累加区下沉 GM（散射改原子加，grads/argmax 分块流式）或 D 轴切分 + halo（窗口跨核归属正面处理）。当前"整面归核"的简单性就是给这两条路让路。

---

## 8. 关键数字速记卡（case 0：6³×32, k=6）

```
窗口槽位     216 个（=整个输入）      argmaxBuff   32 个 int32
暂存窗口     216×32 fp16 = 13824B    grads tile   32 fp16 = 64B
y tile       216×32 fp32 = 27648B    concW        1（overlap 强制）
单批 lane    32（=C）                BlockDim     1（N=1）
UB 总预算    argmax + max(前向, 反向) ≈ 56KB ≤ 191KB
```
