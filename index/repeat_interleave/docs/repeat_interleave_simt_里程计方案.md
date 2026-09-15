# RepeatInterleave SIMT 非连续输入支持 — 方案二：里程计（增量进位）

> 状态：**已实施**（分支 simt-odometer，tiling key 301 主拷贝 v2）。覆盖场景与方案一相同，
> 已替换方案一的阶段3（rowMap）与阶段4（无状态主拷贝）；阶段1/2（分块和/段扫描）与路由、aclnn 分支沿用。

## 1. 核心思想

方案一对**每个元素**独立做"div/mod 链 + 点积"。里程计方案观察到一个事实：
线程按固定步长连续遍历输出时，相邻元素的坐标只有最低位在变。因此把坐标与地址维护成
**跨元素的增量状态**——像汽车里程表：最后一位每步 +1，满了归零并向前进一位。

稳态每元素成本降为 **1 加法 + 1 比较**（外加 1 读 1 写），div/mod 只在线程初始化时做一次。

## 2. 状态定义（全部在寄存器）

线程认领输出上的连续区间 `[start, end)`，维护：

```
coord[8]      输出多维坐标（增量进位）
inAddr        当前输入地址（每元素 += s[rank-1]）
i, nextBnd    repeat 轴当前源行 i 与下一次换行边界（寄存器缓存 prefix[i+1]）
```

初始化（每线程一次，允许除法）：

```
对 start 做一串 div/mod 拆出全部坐标；
二分查找（或查 rowMap 反向表）得到 i 使 prefix[i] ≤ r < prefix[i+1]；
inAddr = Σ_{k≠axis} coord[k]·s[k] + i·s[axis];  nextBnd = prefix[i+1];
```

## 3. 主循环

```cpp
for (out = start; out < end; out++) {
    y[out] = xGm[inAddr];
    inAddr += s[rank-1];                       // 最快轮 +1 格
    if (++c[rank-1] == D[rank-1]) {            // 最快轮满 → 归零进位
        c[rank-1] = 0;  inAddr -= D[rank-1] * s[rank-1];
        // 向前进位，直到某个轮未满或遇到 repeat 轮：
        //   普通轮 k：  ++c[k]；满则 c[k]=0, inAddr -= D[k]*s[k]，继续进位
        //   repeat 轮： ++r；
        //       while (r == nextBnd) { i++; inAddr += s[axis]; nextBnd = prefix[i+1]; }
        //       （while 而非 if：repeats=0 的源行被自动连跳）
        //       r == R 时本"外层块"结束，向更外层进位并将行状态复位
    }
}
```

三个机制各司其职：

| 机制 | 解决什么 | 频率 |
|---|---|---|
| `inAddr += s[k]` / `-= D[k]·s[k]` | 任意 stride 读地址，纯加法 | 每元素 1 次 |
| `nextBnd` 寄存器比较 | repeat 语义：区间内地址冻结，跨界才 `+= s[axis]` | 每元素 1 次；换行才读一次 GM 的 prefix |
| `while` 连跳 | repeats 含 0：prefix 前后相等，循环自动跳过 | 极少 |

prefix 的 GM 读总次数 ≈ M + 线程数，与输出规模无关；稳态零除法。

## 4. 与方案一的差异

| | 方案一（无状态） | 方案二（里程计） |
|---|---|---|
| 每元素 ALU | ~15-20（div/mod 链 + 点积） | ~3（1 加 1 比较） |
| 每元素映射读 | 1 次（rowMap） | ≈0（prefix 仅换行时读） |
| 跨元素状态 | 无 | coord/addr/i/nextBnd（约 3×rank 个寄存器） |
| 划分方式约束 | 任意 | 区间连续（起点任意，需初始化状态） |
| 代码复杂度/审计难度 | 低 | 中（进位链边界：axis 在最内/最外层、rank=1、D[k]=1 跳轮） |
| 预计吞吐 | 基准 | 快约 1.5~3× |

## 5. 边界情况

- **axis == rank-1（repeat 在最快维）**：repeat 轮即最快轮，边界检查并入最内层
  `if (++r == nextBnd)`，无外层进位参与；
- **axis == 0（repeat 在最慢维）**：repeat 轮进位即整块结束，行状态复位逻辑在最外层；
- **D[k] == 1 的维度**：轮永不"转满"，进位链自然跳过（比较 `++c[k] == 1` 恒真，等价直通）；
- **rank == 1**：唯一一轮即 repeat 轮；
- **线程区间起点落在某源行中间**：初始化用 div/mod + 查表，正确性不受影响。

## 6. 前缀和阶段（实施形态）

阶段1/2 与方案一完全共用；阶段3 由"填 rowMap"改为"填 prefix[M+1]"（块内以 partials[g] 为起点，
最后一块补 prefix[M]=R；M 次写，比 rowMap 的 R 次写更便宜；rep=0 空行 prefix 前后相等，
初始化二分"最后满足 prefix[i] ≤ rAxis"天然跳过）：

```
VF_CALL(分段和) → SyncAll → VF_CALL(扫描段偏移) → SyncAll → VF_CALL(填 prefix) → SyncAll → VF_CALL(里程计主拷贝)
```

workspace 由 R×4B(rowMap) 降为 (M+1)×8B(prefix)；UB 参数区增补 outDims（进位比较用），
线程连续区间划分参数（chunk/rem）由 Process 预计算经 VF 参数下发。

与 §2-3 的两处实施偏差：初始化用真实除法（每线程一次，不引入魔数）；换行连跳带
`i+1 < M` 防御边界（前提 R==Σrepeats 被破坏时防 prefix OOB 读，对应方案一 rowMap 的
`r<totalRepeatSum` 守卫）。热路径（最快轮）全标量寄存器，仅外层进位（冷路径）访问 coord 数组。

## 7. 实施记录

已于分支 simt-odometer 作为 tiling key 301 的主拷贝 v2 实施（方案一 v1 建立正确性基线后切换）。
正确性验证：host 侧状态机仿真测试（穷举 rank 1..4 × 全 axis × 含 D=1 形状 × rep 模式
[全1/随机含0/首巨量尾零/边零/M=1] × 随机 strides × 分核/线程划分，8040 用例对朴素参考实现
全过）；构建 `--pkg --soc=ascend950` 全过；真机 st 待跑（含零 rep/全 1/单行巨量/axis 覆盖
边界用例，见 tests/st/aclnnRepeatInterleaveWithDimNonContiguous）。
