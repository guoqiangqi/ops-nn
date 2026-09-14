# RepeatInterleave SIMT 非连续输入支持 — 方案二：里程计（增量进位）

> 状态：设计文档（备选方案，未实施）。覆盖场景与方案一相同，可作为主拷贝阶段的后继优化，
> 对外 tiling/kernel 接口不变时可直接替换方案一的主拷贝 VF 函数。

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

## 6. 前缀和阶段

与方案一完全共用（rowMap 可不构建，改为构建 prefix[M+1]，或保留 rowMap 仅用于初始化查表）：

```
VF_CALL(分段和) → SyncAll → VF_CALL(扫描段偏移) → SyncAll → VF_CALL(填 prefix) → SyncAll → VF_CALL(主拷贝)
```

## 7. 实施建议

作为二期优化独立实施：替换 `RepeatInterleaveSimtCopy` 主拷贝函数与 tiling 中的
`outStrides/divMagic` 字段（改为 `xStrides + D[8] + prefix 偏移`），其余链路（路由、扫描阶段、
aclnn 分支）不变。建议先以方案一上线建立正确性基线，再用 perf 数据决定是否切换。
