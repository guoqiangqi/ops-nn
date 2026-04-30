# AscendC Reduce 算子中的二分（Tree / Pairwise）累加算法

> 源码位置：`/home/andong/code/opbase/pkg_inc/op_common/atvoss/reduce/reduce_operator.h`

## 1. 核心思想

顺序累加（`acc += x[i]`）是单条串行依赖链：每一步都要等上一步结果写回，吞吐受限于一个 Vector 加法的延迟；同时浮点累加误差按 `O(n)` 累积。二分（pairwise / tree）累加则把长度为 `N` 的归约组织成深度 `log2(N)` 的二叉树：每一层把相邻 / 等距的两段做一次 `Add`/`Mul`，长度减半，下一层再作用在新结果上。优势有三：

- **并行度高**：同一层内的若干对 `Add` 完全互不依赖，编译器/Vector 流水线可以并发发射，吃满 ALU；
- **延迟降低**：总时延从 `O(N)` 降到 `O(log N)`；
- **数值精度更好**：误差按 `O(log N)` 增长，对 FP16/FP32 长归约尤其重要。

`reduce_operator.h:42-47` 中的常量：

```cpp
constexpr uint16_t BASE_FOLD = 4;        // 一轮主循环吃掉 4 层（16:1）
constexpr uint16_t BASE_FOLD_I64 = 3;    // i64 一轮吃掉 3 层（8:1），寄存器更紧
constexpr uint16_t FOLD1 = 1; FOLD2 = 2; FOLD3 = 3;
constexpr uint16_t MAX_OFFSET = 16;
```

## 2. 数据布局：每一步如何"分两半"

以 `ReduceAR` 的 R 轴归约（`reduce_operator.h:815`）为例。设 `mainR` 是 `dimR` 向下取到的最大 2 的幂（`CalcMainR`，`reduce_operator.h:78-92`）；以 `vLElems`（一个向量寄存器装得下的元素数）为粒度，`base = mainR / vLElems`；`folds = log2(base)`（`CalcFolds`，`reduce_operator.h:94-104`）。

每"层"折叠的偏移量 `offsetR = loopRNum * vLElems`：当前层把数据视作 `2k` 段，每段长 `offsetR`，第 `j` 段与第 `j+k` 段两两规约——这就是经典 "src + src+offset" 模式。下一层 `loopRNum >>= 1`，`offsetR` 也随之减半。

## 3. 迭代过程：长度减半的写法

主循环不是经典的 `while(len>1){ len>>=1; ... }`，而是把一次循环展开成 4 层（`BASE_FOLD=4`），每个外层 `loopMain` 把数据缩小 `1/16`：

```cpp
// reduce_operator.h:892-940
uint16_t loopRNum = base;
for (uint16_t loopMain = 0; loopMain < mainTimes; loopMain++) {
    loopRNum = loopRNum >> avgFolds;          // 一次砍 4 层 = /16
    uint16_t offsetR = loopRNum * vLElems;
    for (loopA ...) for (loopR ...) {
        DataCopy(vreg0..vreg15, src + k*offsetR + ...);   // 16 段
        // L1: 8 对 (0-8)(1-9)...(7-15)
        Mul(vreg0,vreg0,vreg8);  ...  Mul(vreg7,vreg7,vreg15);
        // L2: 4 对
        Mul(vreg0,vreg0,vreg4);  ...  Mul(vreg3,vreg3,vreg7);
        // L3: 2 对
        Mul(vreg0,vreg0,vreg2);  Mul(vreg1,vreg1,vreg3);
        // L4: 1 对
        Mul(vreg0,vreg0,vreg1);
        DataCopy(srcAddr + ..., vreg0);
    }
}
```

剩余 `tailFolds = folds % 4`（0/1/2/3 层）由 `ReduceARFoldBase`（`reduce_operator.h:737-812`）的 `fold1/fold2/fold3` 三个分支以同样的二分范式处理，只是各启用 2/4/8 个寄存器。

## 4. 使用的 AscendC API

代码并未使用粗粒度的 `WholeReduceSum / BlockReduceSum / RepeatReduceSum`，而是用 MicroAPI 手写细粒度树形：

- `AscendC::MicroAPI::DataCopy` — 把 UB 中的两段加载到寄存器；带 `LoadDist::DIST_BLK`/`DIST_BRC_B16/B32` 作 block 内广播；
- `AscendC::MicroAPI::Mul` / `Add` — 两段做 element-wise 折叠；
- `AscendC::MicroAPI::CreateMask` / `UpdateMask` — 控制有效 lane（处理尾部）；
- `AscendC::MicroAPI::LocalMemBar<VEC_STORE,VEC_LOAD>` — 每一"轮"折叠之间插入 UB 屏障，保证下轮加载看到上轮写回。

最后一段"小尾巴"（不到一个 vector 的 `reservedR` 元素，`reduce_operator.h:946-963`）改用 `DIST_BRC_B16/B32` 把每个标量广播成向量，再串行折叠到 1，这相当于 `BlockReduce → 1` 的等价实现。

## 5. 边界处理：奇数长度 / 尾部不对齐

把 `dimR` 按 2 的幂截成 `mainR`，剩下 `tailR = dimR - mainR`（必然 `< mainR`）通过一次"原地相加"（`needInplaceAdd`）先合入：

```cpp
// reduce_operator.h:855-868
for (loopR < inplaceRepeats) {
    mask = UpdateMask(sreg0=tailR);                       // 仅 tailR lane 有效
    DataCopy(vregMain, src + loopA*dimR + loopR*vLElems);
    DataCopy(vregTail, src + mainR + loopA*dimR + loopR*vLElems);
    Mul(vregMain, vregMain, vregTail, mask);              // 尾段折回主段
    DataCopy(src + ..., vregMain, mask);
}
```

折叠后 `mainR` 是 2 的幂，后续每层 `>>1` 都对齐。`folds % 4` 残留的层数由 `fold1/fold2/fold3` 收尾，`blkRepeats / isBlkRepeat` 处理 vector 内 block 间的最后一次合并。

## 6. 多级归约组合

完整 R 轴归约由三段叠加：

1. **InplaceAdd**：`tailR → 0`，把非 2 的幂拉齐；
2. **MainFolds（×16:1 / 轮）**：宏观树形，`loopMain` 每轮 4 层，对应 "RepeatReduce" 语义——同一 `vLElems` 宽度内做多 repeat 的两两折叠；
3. **TailFolds + Block 内归约**：`ReduceARFoldBase` 完成不足 4 层的剩余；最后用 `DIST_BLK` 在一个向量寄存器内做 block 内 fold（等价 `BlockReduceSum`），再用 `DIST_BRC_*` 把 `reservedR` 个标量串行收成 1（等价 `WholeReduceSum`）。

`ReduceRA`（A 在外、R 在内但跨 stride，`reduce_operator.h:1159-1277`）结构对称：偏移量从 `vLElems` 换成 `dimA`，沿 R 维做相同的 16 路二分。`I64` 版本（`ReduceARI64 / ReduceRAI64`）因为寄存器视野是 64bit/2 lane，把 `BASE_FOLD` 降为 `3`（一轮 8:1）。

## 7. 关键代码片段索引

| 功能 | file:line |
|---|---|
| `CalcMainR` 取最大 2 的幂 | `reduce_operator.h:78` |
| `CalcFolds` 求 `log2(base)` | `reduce_operator.h:94` |
| `BASE_FOLD=4 / I64=3` 常量 | `reduce_operator.h:42` |
| AR 主循环（16 寄存器 4 层折叠） | `reduce_operator.h:892` |
| AR 残余 1/2/3 层折叠 | `reduce_operator.h:737` |
| AR 尾段 InplaceAdd | `reduce_operator.h:855` |
| AR 末尾 block 内广播折叠到 1 | `reduce_operator.h:946` |
| RA 主循环 | `reduce_operator.h:1221` |
| RA 残余折叠 | `reduce_operator.h:1086` |
| `CalLog2`（aux 工具，`>>=1` 范式） | `reduce_sch_aux_util.h:145` |
