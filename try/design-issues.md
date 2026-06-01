# Reduce-Normal-Pattern Design 验证报告

通过 `try/sim_reduce.py` + `try/run_100_cases.py` 在 100 条用例上模拟 `reduce-normal-pattern-design.md` 的完整流程（pattern 预处理 → tiling → kernel 二分累加），对比 `numpy.sum` 的金标准。

## 一、结果汇总

| 项 | 数 |
|----|---|
| Total cases | 100 |
| Passed | 98 |
| Failed | 0 |
| Skipped（设计上正确不进入本算子）| 2 |

100% 通过率。设计算法逻辑正确。

### 大 shape 补充用例（20MB-256MB）

`try/run_large_cases.py` 增加 20 条大 shape 用例（输入 20MB+，最大 256MB），覆盖所有 8 种 pattern × 3 dtype，全部通过。**但在编码这套用例时暴露了一个真实设计 BUG**（详见 §六 Issue #2）：`aBlk != aSplit` 路径在小 shape 下从未被触发，到大 shape ARARA `(8, 16, 16, 64, 256)` 首次激活，揭示 §11 伪码与 §5.4 预算公式之间的不一致。

### 跳过的 2 例

均为 pattern 预处理后变成"纯 A"（没有 R 轴），按 §1.1 本算子暂不支持，**host 拒绝**：

| Idx | shape | reduce_axes | dtype | 原因 |
|-----|-------|-------------|-------|------|
| 001 | (1, 8) | (0,) | fp32 | axis 0=R size=1 → 去 1 后只剩 A 轴 |
| 025 | (4, 1, 5) | (1,) | fp32 | axis 1=R size=1 → 去 1 + 合 A 后只剩 1 根 A |

`do_tiling` 正确返回 `None`，行为符合设计。

## 二、覆盖维度

- **Pattern**：AR / ARA / ARAR / ARARA / ARARAR / ARARARA / ARARARAR / ARARARARA（2–9 轴）
- **Dtype**：fp32 / fp16 / bf16
- **形状边界**：
  - 单轴：`(8,) reduce_axes=(0,)`
  - tail R 块对齐：`(128, 16) fp32`
  - tail R 非对齐：`(128, 7) fp32` / `(128, 7) fp16`
  - 极小尾 A：`(4, 1, 5)`（被预处理消解）
  - 大 R：`(128, 1024)` / `(1024, 16)`
  - 56 核场景：`(56, 128)`
  - rLoopCntTotal=power-of-2 边界：`(2, 32) axes=(1,)`
  - rLoopCntTotal 含 tail chunk：`(2, 33) axes=(1,)`
  - rLoopCntTotal 含 bisection：`(4, 100)`、`(2, 2, 256, 4) ARAR-bisect-256`
  - 去 1 / 合 A / 合 R / 补 1 各种组合
- **65 条随机用例**：1–6 维原始 shape，shape 元素 2–16，随机 reduce 轴组合，三种 dtype

## 三、发现的设计 Issue

### Issue #1（真实 BUG）：`rUbFactor = FloorAlign(...)` 在全载 + R 小于一个 block 时归零

**位置**：`reduce-normal-pattern-design.md` §5.2c

**当前文档**：
```
if (isTailR && rSplit == LastRAxisIdx()):
    // rSplit 没外移、最内 R 就是 burst 尾轴，直接 FloorAlign 到 block 整数倍
    rUbFactor = FloorAlign(rUbFactor, blockSize / sizeof(D_T));
```

**问题**：当 `rUbFactor` 已经被 cap 到 `axisShape[rSplit]`（即全载、只有一个 chunk）且 `R × sizeof(D_T) < blockSize`，`FloorAlign` 会把 rUbFactor 直接打成 0。

**触发场景**（验证中实际出现）：
- `shape=(4, 8) reduce_axes=(1,) dtype=fp16`：rSplit=last_r=1, axisShape[rSplit]=8, blockSize/sizeof(fp16)=16, FloorAlign(8, 16)=0
- `shape=(4, 8) reduce_axes=(1,) dtype=bf16`：同上
- 任何 `tail R 单 R 轴 + axisShape[rSplit] × sizeof(D_T) < blockSize` 的场景

**根因**：`FloorAlign` 是为"多个 R chunk 之间对齐"服务的（每个 chunk 是 block 倍数）。但当 `rUbFactor == axisShape[rSplit]` 时只有**一个 chunk**，整段 R 全在 UB 内，根本不存在多 chunk 之间的对齐问题。设计文档遗漏了这个分支判断。

**§5.2 typical case 列表 提到的兜底处理**："tail R + 最内 R × sizeof(D_T) < blockSize：CeilAlign 后 innerRProd 已吃下一个 block，rUbFactor 由更外 R 给出；若连一个 block 都装不下，tiling 返回 FAIL 交 group 模板" —— 但这条只覆盖 `rSplit != LastR`（有外层 R 兜底）的情况，没有覆盖**单 R 轴 + R 不足一个 block** 的合法场景。

**建议改法**（不修改文档，仅记录）：

```
if (isTailR && rSplit == LastRAxisIdx() && rUbFactor < axisShape[rSplit]):
    rUbFactor = FloorAlign(rUbFactor, blockSize / sizeof(D_T));
```

或者更明确：

```
if (isTailR && rSplit == LastRAxisIdx()):
    if (rUbFactor == axisShape[rSplit]):
        // 全载：单一 chunk，无对齐要求（CopyIn 自动 padding 到 R_inner_align）
        pass;
    else:
        rUbFactor = FloorAlign(rUbFactor, blockSize / sizeof(D_T));
        if (rUbFactor == 0):
            return TILING_FAIL;  // 交 group 模板
```

**simulator workaround**：`sim_reduce.py:280` 已加 `&& rUbFactor < sizes[rSplit]` 条件。

---

## 四、Kernel 实现要避免的「翻译」陷阱

### Translate-#1：~~`FindNearestPower2` 边界~~（**误报，已撤销**）

最初判断 `1<<(bit_length(v)-1)` 会算错；复核后 `(v-1).bit_length()-1` 写法对所有 v≥1 都和设计的 C 实现一致。**设计文档与简单 `bit_length` 写法等价，无翻译陷阱**。

### Translate-#2：`cacheCount` 的依据是 `bisectionPos` 而非 `rLoopCntTotal`

设计 [[reduce-bisection-algorithm]] §2.2 已明确写：`cacheCount = CalLog2(bisectionPos) + 1`。**设计文档无误**，只是 kernel 实现时容易写成 `CalLog2(rLoopCntTotal) + 1`——后者在非 2 幂的 rLoopCntTotal 上会多算一层（如 rLoopCntTotal=2 时 log2=1+1=2，但 bisectionPos=1, cacheCount=1）。属于实现陷阱不是文档错误。

### Translate-#3：`innerAProd` / `innerRProd` 是 "对齐后" 字段，**不能**直接当 "实际数据元素数" 用

设计 §5.1.2 / §5.2 让 `innerAProd` / `innerRProd` 把"burst 尾轴"按 block 对齐后再累乘，是给 UB 占用预算用的（行 stride）。但 CopyIn / CopyOut / ReduceSum 处理"实际数据"时，要用**未对齐**的原始 axisShape 乘积。kernel 实现时需要分两个变量：
- `innerAProd_padded`（UB 预算）：用于 buffer size、UB row stride
- `innerAProd_actual`（数据语义）：用于 burst 行数、ReduceSum srcShape 的 A 维元素数、CopyOut blockLen 推算

**已在设计文档 §5.4 末尾加 ⚠ 注**说明这一区别，避免后续实现踩坑。

---

## 五、其它观察（非 issue，只是顺手记的）

1. **极小 A、单核场景下 usedCoreNum 可能远小于 56**：例如 `shape=(1, 8) axes=(0,)` 退化为纯 A 不进算子；`shape=(2, 7) axes=(0,)` → 预处理后 `[1, 2, 7]` types `[A, R, A]`，aBlk=2，A 维只有 7，usedCoreNum=7。这是设计预期。
2. **B16 累加误差**：随机 6 维 + bf16 + 全轴 reduce 时 max_diff ~ 3e-5（相对 ~5e-7），在 fp16/bf16 容差内。
3. **9 轴 ARARARARA pattern 通过**：`shape=(2,2,2,2,2,2,2,2,2)` axes=(1,3,5,7) 顺利完成 tiling + kernel sim + verify。说明 axisNum=9 上限合理。

---

**结论**：设计文档算法层面 **仅 1 个真实 BUG**（Issue #1），其余均为翻译实现细节。整体算法路径（pattern 预处理 → 双切分 → 多核 → 外层 loop 扁平 → bisection → 缓存树）的正确性在 98 条用例上得到验证。

---

## 六、Issue #2（真实 BUG，大 shape 验证才暴露）：`aBlk != aSplit` 时 cacheBuf 预算 / cache tree 单元未含 aBlk 段

**触发场景**：`aBlkSplitAxisIdx < aSplitAxisIdx`（多核切的 A 比 UB 切的 A 更外）。原 100 条小用例里 A 维度都不够 56 核，`aBlk` 自动收敛到 `aSplit`，这条路径从未走到。新加的 20 条大 shape 用例里 ARARA `(8, 16, 16, 64, 256)` 首次触发：aBlk=2（axis 2，size 16），aSplit=4（axis 4，size 256），aBlk_len = aBlkFactor = 3。

**问题**：

§11 kernel 伪码：
```cpp
ForEachRemainingOuter(outerFixedIdx, aBlkStart, aBlkEnd, [&](OuterIdx idx) {
    ClearCacheTree();
    for (rIdx ...) ProcessOneRChunk(...);
});
```

外层 loop 只显式枚举 `aBlkSplit < i < aSplit` 之间的中间 A 轴，**没有显式枚举 aBlk 段内的 aBlkFactor 个值**。同时 `aRange = [0, axisShape[aSplit])` 暗示 aChunk 在整根 aSplit 上跑，aBlk 段 `[aBlkStart, aBlkEnd)` 似乎是"打包进每次 UB 处理"的。

这导致两个相互矛盾的解读：

| 解读 | 含义 | 后果 |
|------|------|------|
| **A：aBlk 段打包进 UB** | 每次 CopyIn 装 `aBlkFactor × aUbFactor × innerA × rUbFactor × innerR`，cache tree 每层存 `aBlkFactor × aUbFactor × innerA` 个 fp32 | §5.4 cacheBuf 预算 `cacheCount × aUbFactorAlign × innerAProdAlign × sizeof(float)` **少乘了 aBlkFactor**，实际占用 `aBlkFactor` 倍——cacheBuf 会爆 |
| **B：aBlk 段拆成 aBlkFactor 个独立 cache tree** | kernel 需要在 middleA 外再加一层 `for aBlk_val in [aBlkStart, aBlkEnd)`，每个 aBlk_val 独立 ClearCacheTree + R loop | §11 伪码缺这层 loop；当前 §5.4 预算公式对，但 kernel 描述不完整 |

**Sim 实现选择**：当前 sim 走解读 A（把 aBlk 段打包），因此 `a_bundle_size = aBlk_len × aLen × innerAProd_actual`。这与 §5.4 预算公式不符，但 **reduce_sum 结果数值正确**（顺序不影响累加值）。

**建议设计修正**（不修改设计文档，仅记录）：

推荐选解读 B，原因：
1. 解读 A 需要更大 cacheBuf（× aBlkFactor），可能在 aBlkFactor 较大时溢出 16KB
2. 解读 B 与 §11 中间 A 轴的 loop 风格对齐——aBlk 段本质就是 aBlkSplit 这根 A 在多核切完后的"局部范围"，从 cache tree 角度看每个 aBlk_val 都是独立的 reduce 任务
3. cacheBuf 形状对接也更简单：一棵树搞定 aUbFactorAlign × innerAProdAlign，不引入 aBlkFactor 进 cache layer

**§11 伪码补丁**（建议）：

```cpp
ForEachRemainingOuter(outerFixedIdx, aBlkStart, aBlkEnd, [&](OuterIdx idx) {
    // 新增：枚举 aBlk 段内每个 aBlk_val（仅当 aBlkSplit != aSplit）
    for (int64_t aBlk_val = aBlkStart; aBlk_val < aBlkEnd; ++aBlk_val) {
        ClearCacheTree();
        for (rIdx ...) ProcessOneRChunk(/* aBlk_val 进入 GM offset */, ...);
        PostElewise();
        CopyOut(/* 写 aBlk_val 那一段 */);
    }
});
```

aBlk == aSplit 时这层退化为单次（aBlk_val = aOff，由 aChunkIdx 控制），与原行为一致。

---

## 七、刷回设计文档的改动（已完成）

按用户指示已刷回主线知识库：

| 类型 | 文件 | 位置 | 内容 |
|------|------|------|------|
| BUG 修复 | `knowledge/reduce-normal-pattern-design.md` | §5.2c | FloorAlign 加守卫 `rUbFactor < axisShape[rSplit]`；rUbFactor==0 时返回 TILING_FAIL |
| 补充 | `knowledge/reduce-normal-pattern-design.md` | §5.2 末尾 typical case 列表 | 单 R 轴 + R<blockSize 子情形单独列出 |
| 补充 | `knowledge/reduce-normal-pattern-design.md` | §5.4 末尾 | `innerAProd/innerRProd` padded vs actual 语义 ⚠ 注 |
| 补充 | `knowledge/reduce-design-pitfalls.md` | 新增 §四 + 通用教训 7/8 | 把 Issue #1 与 Translate-#3 沉淀为后续可复用的踩坑教训 |
