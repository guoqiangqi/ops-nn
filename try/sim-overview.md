# Reduce Normal Pattern Sim 概览

本目录是一个 CPU 端 Python 模拟器, 用来验证 `knowledge/reduce-normal-pattern-design.md` 描述的 Reduce 算子 (normal 模板) 的算法正确性. 不是硬件仿真器, 不跑 AscendC kernel; 用 numpy 把设计文档定义的 tiling + kernel 流程 1:1 复现一遍, 跟 `numpy.sum(X, axis=reduce_axes)` 比对, 验证设计文档说的算法是对的.

---

## 1. 为什么有这个 sim

设计文档里讲了 ~900 行: 三步预处理 / 双切分 UB / 多核切 A / 二分调度 / 缓存树 / 行内 padding 清零 / chunk extension 清零 / A 方向 garbage 隔离 / ... 这么多约束, 光靠人脑推导很容易漏 (实际上确实漏过 §11.2 chunk extension 这个 bug, 见 §9 历史). sim 的作用:

1. **算法层正确性验证**: tiling 是否能产出可行解; kernel 流程是否能产出与 numpy.sum 一致的结果
2. **设计 invariant 验证**: 把 "tail R 必须清 pad / partial chunk 必须清 extension / A 方向天然隔离" 这些不变约束**主动暴露**给 sim, 通过开关切换 + 跑双轮的方式验证它们是不是真的不可省 (清掉就错, 不清就 fail)
3. **大 shape 覆盖**: 跑 100 条随机 + 27 条人工大 shape, 覆盖各 pattern (AR / ARA / ARAR / ... / ARARARARA), 各 dtype (fp32 / fp16 / bf16), 各 alignment 边界
4. **未来回归基线**: 后续改设计 / 改 kernel 时, sim 这套验证套件可以快速跑一遍, 抓回归

---

## 2. 整体架构

```
原始 (shape, reduce_axes, dtype)
        |
        v
  preprocess (§1.1)        # 去 1, 合轴, 补 1, -> (axisShape, axisType)
        |
        v
  do_tiling                # 算 aSplit / rSplit / aUbFactor / rUbFactor / 多核切分 / rLoopCntTotal
   (§5, §6, §7.2)
        |
        v
  sim_kernel               # 模拟 kernel 流程, 输出 fp32 ndarray
   (§7, §11)
        |
        v
  reshape & verify         # 与 numpy.sum(X, axis=reduce_axes) 对比
```

底层 numpy 不涉及任何硬件概念, 只是把"GM 数据 / UB buffer / reduce" 用 ndarray 抽象掉.

---

## 3. 主要建模决策

### 3.1 Tiling: 完全照搬设计 (§1.1 - §6)

- `preprocess_pattern` 实现三步预处理 (去 1 -> 合轴 -> 补 1)
- `compute_ub_split` 实现 UB 切分 (§6.1 / §6.2 / §6.3 三步反解)
  - 同时维护 actual (`innerAProd` / `innerRProd`) 与 padded (`innerAProdAlign` / `innerRProdAlign`) 两套字段, 严格按设计 §6.4 ⚠ 注
  - aUbFactor 用 `CeilDiv(atmp, innerAProdAlign)` (设计 §6.1.2)
  - FloorAlign(rUbFactor) 归 0 -> 返回 `False` (TILING_FAIL, 设计 §6.2c)
  - 全载扩 A (§6.3) 同样并行维护两套
- `compute_multi_core_split` 实现多核切 A (§5.1 / §5.2)

### 3.2 Kernel: 二分调度 + 缓存树 (§7.2 / §11)

`sim_kernel` 嵌套 loop 结构:

```
for blockIdx in usedCoreNum:
  decode -> outerLeftAVals, [aBlkStart, aBlkEnd)
  for aBlk_val in aBlk_val_range:           # §7.1 aBlk!=aSplit 时显式枚举, 每个独立 cache tree
    for middleA_flat:                       # aBlk 与 aSplit 之间的中间 A 轴
      for aChunkIdx:                        # aSplit 自身的 chunk
        ClearCacheTree
        for rIdx in [0, rLoopCntTotal):     # §7.2 扁平化的 R loop
          ProcessOneRChunk(rIdx)            # CopyIn + pre-elewise + ClearChunkExt + (Merge) + ClearPad + Reduce + DoCaching
        final = GetCacheRoot
        CopyOut(final)
```

二分调度 (Phase A 头尾配对 + Phase B 独立) + `GetCacheID` 路由 + cache 树折叠层叠累加, 与设计 [[reduce-bisection-algorithm]] 完全一致.

### 3.3 UB pad 模型: allocate-then-copy + random stale fill (§11.0 / §11.1 / §11.2)

最关键的建模. 每次 `ProcessOneRChunk` 内部 7 步流水:

```
1. valid_data = X[idx]               # 从 GM 取 valid 数据 (numpy 切片)
2. 算 UB buffer 形状 + pad_regions    # rSplit chunk ext + LastR pad + A direction pad
3. sub = _stale_fill(buf_shape)      # 预分配 UB-shape buffer, 整块填随机垃圾 (std_normal × scale)
4. sub[valid_slicer] = valid_data    # valid 数据 copy 到 buffer 前段
5. for (pad_sl, should_clear) in pad_regions:
       if should_clear: sub[pad_sl] = 0   # 模拟 ClearPadVf / ClearChunkExtensionVf
6. reduced = sub.sum(axis=reduce_dims)   # 模拟 ReduceSum srcShape={rUF, aUFA}
7. if SIM_INJECT_A_GARBAGE: reduced = reduced[a_actual_slicer]  # 模拟 CopyOut 按 actual 取
```

跟真机一一对应:

| 真机阶段 | sim 步骤 |
|----------|---------|
| tmpBuf 分配 (内含上轮残留) | 3: 预分配 + 随机填充 |
| DataCopyPad 写 valid, pad zone 保留 dummy | 4: copy valid (pad zone 自然保留 step 3 的随机) |
| ClearPadVf (§11.1) | 5: `should_clear = SIM_CLEAR_PAD` |
| ClearChunkExtensionVf (§11.2) | 5: `should_clear = SIM_CLEAR_CHUNK_EXT` |
| MergeTmpBuf + ReduceSum | 6: 整 UB shape 上 sum |
| CopyOut 按 actual A 取 | 7: slice 截断 |

**为什么用 random fill 而不是固定 1.0**: 固定值可能"恰好"和某些位置无关, 掩盖 bug. 用 `standard_normal × scale` 让每个位置不同, 任何漏清的 pad 在 reduce 时都会以可观察的扰动暴露.

### 3.4 A direction isolation 验证 (§11.0)

A 方向的 garbage 来源有三处:
- aSplit partial chunk 尾段 (aLen < aUbFactor)
- aUbFactorAlign padding (aSplit == LastA 且 aUbFactor 不齐时)
- innerAProdAlign padding (aSplit < LastA 且 axisShape[LastA] 不齐时)

设计 §11.0 论证这三处 garbage 不需要清零, 由 (a) 主-尾必同 aLen / (b) ReduceSum 沿 R 走 A 独立 / (c) CopyOut 按 actual 取 三条机制天然隔离. sim 通过 `SIM_INJECT_A_GARBAGE=True` 主动把 A 方向 pad 物化并填垃圾, 验证最终输出仍与 numpy.sum 一致 (隔离没破).

默认 `SIM_INJECT_A_GARBAGE=False` (不物化 A pad, sim 走简化路径), `verify_a_isolation.py` 切换开关跑双轮.

### 3.5 reduce-then-merge 简化 (数学等价)

设计 §11 二分调度 Phase A 是 "merge 两块 tmpBuf -> ReduceSum -> DoCaching"; sim 是 "每块各自 ReduceSum -> 加两个标量 -> DoCaching". ReduceSum 是线性算子, 两种顺序数学等价.

**为什么简化**: sim 操作的是 numpy ndarray, 没有 "两半 tmpBuf 物理槽" 的概念. 简化能少一层抽象, 代码更清晰. 副作用是某些 layout 错位的 bug (比如最早发现的 §11.2 chunk extension) sim 不靠这条路暴露, 改靠 §11.2 那条建模路径暴露 (allocate-then-copy 让主尾在 UB 里形状必须一致).

### 3.6 不模拟的硬件细节

| 不模拟的 | 替代方式 | 影响 |
|----------|---------|------|
| DataCopyPad 字段 (blockLen/blockCount/srcStride/loop1Size/loop2Size) | 直接 numpy 切片 | 不验证 DataCopyPad 参数算错 |
| MTE/VF pipeline, double buffer, 同步原语 | sim sequential | 不验证流水竞争 / race |
| UB 字节布局 (起始地址, stride 计算) | numpy ndarray 抽象 | 不验证地址/stride 越界 |
| Cast 精度损失 (b16 -> fp32) | astype(float32) 元素数守恒 | 不验证 cast 边界数值精度 |
| ClearPadVf / ClearChunkExtensionVf VF kernel 内部实现 | 直接 np 操作填 0 | 不验证 VF mask 构造 / StoreAlign / UpdateMask 自动递减陷阱等 |

简言之: **sim 强项是算法层语义, 盲区是硬件实现层**.

---

## 4. 文件清单

```
try/
|-- sim_reduce.py                    sim 本体: preprocess + tiling + kernel + run_case
|-- run_100_cases.py                 100 条 (35 人工 + 65 随机) 小 shape 用例
|-- run_100_issues.log               最后一次跑 100 case 的 skip / issue 日志
|-- run_large_cases.py               27 条大 shape (20MB-256MB) 用例
|-- verify_pad_clearing.py           §11.1 LastR per-row pad 必要性验证
|-- verify_chunk_extension.py        §11.2 rSplit chunk extension 必要性验证
|-- verify_a_isolation.py            §11.0 A 方向 isolation 验证
|-- demo_phase_a_chunk_mismatch.py   §11.2 bug 量化 demo (历史遗留)
|-- design-issues.md                 历史: 早期 sim 跑 100 case 时发现的设计问题
|-- sim-overview.md                  本文件
```

---

## 5. 开关与参数 (sim_reduce.py 文件头)

| 常量/开关 | 默认 | 含义 |
|-----------|------|------|
| `UB_SIZE` | 248 KB | UB 总大小 |
| `CORE_NUM` | 56 | aicore 数 |
| `BLOCK_SIZE` | 32 B | 一个 datablock 大小 |
| `CACHE_BUF_SIZE` | 16 KB | 缓存树 buffer 固定大小 |
| `MAX_INNER_A_INIT` | 512 B | atmp 上限 (`MAX_INNER_A_INIT / sizeof(D_T)`) |
| `SIM_PAD_GARBAGE_SCALE` | 10.0 | pad zone 随机垃圾幅度 (`std_normal × scale`) |
| `_STALE_RNG` | seed 20260514 | 模块级 RNG, 确保 sim 跑结果可复现 |
| `SIM_CLEAR_PAD` | True | 模拟 ClearPadVf (§11.1). False 时不清, 暴露 §11.1 漏掉的污染 |
| `SIM_CLEAR_CHUNK_EXT` | True | 模拟 ClearChunkExtensionVf (§11.2). False 时不清, 暴露 §11.2 漏掉的污染 |
| `SIM_INJECT_A_GARBAGE` | False | 是否物化 A 方向 pad (默认不物化, 走简化路径; True 时填垃圾验证 isolation) |

---

## 6. 验证套件

跑全套大致 30 秒:

| 脚本 | case 数 | 跑法 | 验证什么 |
|------|---------|------|----------|
| `python sim_reduce.py` | 1 (smoke) | 一遍 | 基本 sanity |
| `python run_100_cases.py` | 100 (35 人工 + 65 随机) | 一遍 | 算法正确性, 各 pattern / dtype / 边界覆盖 |
| `python run_large_cases.py` | 27 (大 shape 20MB-256MB) | 一遍 | 大 shape 触发 partial chunk / aBlk!=aSplit / 二分深度 |
| `python verify_pad_clearing.py` | 6 (2 trigger + 4 control) | 双轮 (SIM_CLEAR_PAD True/False) | §11.1 LastR per-row pad 不可省 (多 R 轴) |
| `python verify_chunk_extension.py` | 5 (4 trigger + 1 control) | 双轮 (SIM_CLEAR_CHUNK_EXT True/False) | §11.2 rSplit chunk extension 不可省 |
| `python verify_a_isolation.py` | 5 (4 trigger + 1 control) | 双轮 (SIM_INJECT_A_GARBAGE False/True) | §11.0 A 方向 garbage isolation 成立 |

trigger case 是"应当暴露问题的 case", control 是"不应当被影响的 case", 双轮分别确认 fix 必要时它真的必要、不必要时它真的不必要.

期望结果: 全套 168 (1+100+27+6+5+5) 个 sub-test 全过. 现状: 全过, 跑约 30 秒.

---

## 7. 能验证什么 vs 不能

### 能验证

| 验证维度 | 怎么验 |
|----------|--------|
| Tiling 算法正确性 (各 pattern 都能产出可行 tiling) | run_100 / run_large 覆盖 |
| Kernel 输出与 numpy.sum 一致 | run_case 内置对比 |
| 二分调度 + 缓存树正确性 | run_large 含 rLoopCntTotal 大、深 cache tree 的 case |
| 多核切分 + aBlk!=aSplit 路径 | run_large 含 ARARA (8,16,16,64,256) 这种触发 case |
| §11.1 LastR pad 清零必要性 | verify_pad_clearing 双轮 |
| §11.2 rSplit chunk extension 清零必要性 | verify_chunk_extension 双轮 |
| §11.0 A 方向 garbage isolation | verify_a_isolation 双轮 |

### 不能验证

| 验证维度 | 原因 |
|----------|------|
| DataCopyPad 参数 (blockLen 等) 算对没 | sim 用 numpy 切片绕开 |
| MTE/VF pipeline 时序 | sim sequential |
| VF kernel 内部实现 (mask 构造, StoreAlign, UpdateMask 自动递减陷阱) | sim 直接 np.zeros 不走 VF |
| UB 字节布局 / 地址越界 | sim 用 ndarray 抽象 |
| Cast 精度边界 | sim astype 假设元素数守恒 |
| 真机硬件性能 (icache miss, bank conflict 等) | sim 不模拟硬件 |

---

## 8. 关键历史 / 发现

### 8.1 §11.2 chunk extension bug (sim 验出来的真 bug)

早期 sim 只模拟 LastR per-row pad, 跑 27 大 shape 全过. 但用户问 "主尾 chunk size 不一致时清 pad 还对吗", 推出: Phase A 配对的两块 rChunkIdx 可能不同, partial chunk 的 [rLen, rUbFactor) 段是上轮残留, MergeTmpBuf 整 rUbFactor 行 vadd 会把残留混进主块, ReduceSum 再读进结果 -> 错.

设计 §11.1 没覆盖这条, sim 早期也没建模 [rLen, rUbFactor) 段. 用户提示 + demo (`demo_phase_a_chunk_mismatch.py`) 量化复现 (+35 stale lane × 1.0 = +35 偏差) 后, 落地修复:

- 设计加 §11.0 "搬到 UB 后主块尾块形状必须一致" 不变约束 + §11.2 ClearChunkExtensionVf
- sim 加 SIM_CLEAR_CHUNK_EXT 开关 + chunk extension 模拟
- 加 verify_chunk_extension.py 双轮验证

### 8.2 A 方向 isolation (sim 验证后不是 bug)

发现 §11.2 后, 顺手推了 aSplit partial / aUbFactorAlign / innerAProdAlign 三处 A 方向的 garbage 来源. 理论分析: 主-尾必同 aLen + reduce 沿 R 走 A 独立 + CopyOut 按 actual 取 = 三条机制隔离 garbage. 不需要清.

sim 通过 `SIM_INJECT_A_GARBAGE=True` 主动注入 + reduce 后截断, 验证 5 个 case (含三种 trigger + 控制), 全过 = isolation 成立. 把结论写进 §11.0 "A 方向 garbage 隔离机制" 节.

### 8.3 pad 模型升级 (allocate-then-copy + random)

原始 sim 用 `np.concatenate([sub, np.full(shape, SIM_PAD_GARBAGE=1.0)])`, 等价于 pad 都填同一个数. 用户提示这个不够真: "搞个新 numpy, copy valid 进去, pad 留随机垃圾". 改成 `_stale_fill(buf_shape)` -> `sub[valid_slicer] = valid_data` -> 视开关 `sub[pad_sl] = 0` 的 allocate-then-copy 流水. 现在 pad 是每位置不同的随机值, 任何漏清都会以更明显的扰动暴露 (verify 脚本 dirty_diff 量级显著变大).

---

## 9. 怎么扩展

### 9.1 加新 case

- 小 shape: 改 `run_100_cases.py` 的 case 列表 (或 random 范围)
- 大 shape: 改 `run_large_cases.py`, 注意保持 20MB-100MB 量级
- pad 必要性验证: 改 `verify_pad_clearing.py` / `verify_chunk_extension.py` 的 case 表, 区分 trigger vs control
- A isolation: 改 `verify_a_isolation.py`

### 9.2 加新 invariant 验证

模板 (参考 `verify_chunk_extension.py`):

1. 在 sim_reduce.py 加一个 `SIM_<X>` 开关 (默认 True = 清/不注入)
2. 在 `process_one_rchunk` 把 invariant 对应的 pad/garbage 段加进 `pad_regions` 列表 (or in step 5)
3. 加 `verify_<x>.py`: trigger case + control case + 双轮 (开关 True/False) + assertion threshold

### 9.3 改 sim 后 / 改设计后回归

跑 6 件套:
```
python sim_reduce.py                  # smoke
python run_100_cases.py               # 算法正确性
python run_large_cases.py             # 大 shape
python verify_pad_clearing.py         # §11.1
python verify_chunk_extension.py      # §11.2
python verify_a_isolation.py          # §11.0 A iso
```

期望全 pass.

---

## 10. 一个核心观察

sim 暴露了一个有意思的事: **"sim 不报错" 不等于 "设计没问题"**. 早期 sim (没建模 chunk extension) 在 27 大 shape 上全过, 看起来设计完美. 实际上 sim 因为用 numpy 切片直接拿 valid 数据, 物理上根本不存在 stale 段, 自然不会被它污染. bug 是真的, 只是 sim 用了一条"恰好绕开 bug"的简化路径.

教训:

- sim 的建模忠实于"设计文档明写的语义", 不忠实于"真机的物理内存视图"
- 设计没写到的 stale 段, sim 也不会自动冒出来
- 要让 sim 暴露隐藏 bug, 需要主动建模物理层细节 (像现在的 allocate-then-copy + random stale fill)
- 单靠 sim 跑通不能证明设计对, 但 sim 跑挂能直接定位问题

这个文档之后如果有人接手 sim, 看这一节就能知道**sim 现在覆盖到哪一层、还有哪些层没覆盖**.
