# DynamicBlockMxQuant 设计（增量）

## 1. 计算策略

沿用现有"一个 UB tile = rowUbBlockLoopNum×(2×32 行) × colUbBlockLoopNum×256 列"的切分，只把三条 scale 计算按 dtype 分支：

```
Compute() 每个 (rowBlock, colBlock)：
  row1 = 前 32 行（或尾块），row2 = 后 32 行
  ┌ alg=1                          → ComputeScaleFp32<T>        (新增，FP8)
  ├ alg=2 && U==e2m1 && T==bf16    → ComputeDdr               (不变)
  ├ alg=2 && U==e2m1 && T!=bf16    → ComputeScaleFp32<T>        (新增, fp16→fp32)
  └ 其他 (alg=0)
        T==float                   → ComputeScaleFp32<T>        (新增)
        T!=float                   → ComputeOcp                 (不变)
  之后 ComputeYVf()：
    T==float → fp32 数据路（新）；T!=float → 现有
```

`ComputeScaleFp32<T>`（T = half / float）内部一个 `__VEC_SCOPE__`：

1. 逐行装入 256 个元素并整理成 4 个 64-lane fp32 寄存器，lane 映射为"每 8 lane 对应一个 32 元素块"：
   - T=float：2×`DINTLV_B32`(128 elt) + 2×`DeInterleave`
   - T=half ：1×`DINTLV_B16`(256 elt) + `Cast<Zero/One>` 拆成 4 个 fp32
2. 逐行 `Max` 累加到 4 个 acc 寄存器
3. `Max` 合并 4 个 acc → `ReduceDataBlock<MAX>`（32B 粒度 = 8 lane = 一个 32 元素块）→ 前 8 lane 为 8 个块结果
4. 按算法取字节 d（8 lane，`UpdateMask<uint32_t>(8)`）：
   - alg0：`And(0x7f800000)` 后 `>>23` 得 biased exp，与 emax 比较钳位、相减
   - alg1/alg2：`Muls(amax, invDstTypeMax)` → `>>23` / `&0x7fffff` → `cond`（正规 man>0、非正规 man>2^22）→ `d = exp + cond`；`exp==255` → 255；`amax==0` → 0
5. `Pack` 到 u16 / u8：`scale1` 每行 8 字节（步长 32B），共 32 行；`Gather`+交织写 `scale2`（与现有完全一致）
6. recip = `(254-d)<<7` 存 uint16（8 个，步长 32 element slot）；`d==255`→`0x7f81`，`d==0`→0，`d==254`→`0x0040`（沿用现有特判）

`ComputeYVf` 的 fp32 分支：
- FP4：4 个 64-lane fp32 寄存器 → `Mul(recipBf16→fp32)` → `ComputeFP4FromHalf`（fp32 版本）→ cast bf16 → `Pack/Interleave` → `Cast<U,bf16>` → 2×64B store（与 fp16 分支同构，仅装载不同）
- FP8：同上装载/Mul → `Interleave` 还原自然序 → `Cast<U,float,SAT,rint>` → 4×64B store

## 2. UB buffer 清单（liveBytesPerElem）

| buffer | 元素/字节 | 说明 |
|---|---|---|
| inQueue_ | rowUbFactor×colUbFactor×sizeof(T) ×2 | T=float 时 4B |
| outQueue_ | rowUbFactor×colUbFactor ×2 | 1B/elem |
| scale1Queue_ | rowUbFactor×colUbBlockLoopNum×32 ×2 | 1B/scale |
| scale2RawBuf_ | rowUbBlockLoopNum×2×colUbBlockLoopNum×256 | 1B/scale |
| scale2InterleaveQueue_ | 同上 ×2 | |
| mxScaleReciprocalBuf_ | rowUbBlockLoopNum×2×colUbBlockLoopNum×32×**2**(uint16) | 每块 32 槽、用前 8 |
| tempIndexBuf_ | 256 B | gather 索引 |

**修正**：reciprocal buffer 原以 `sizeof(T)` 计，T=float 时多算一倍且偏移步长 `oneBlockCountB16_=32/sizeof(T)=8` 与存储布局不符 → 统一改为 `sizeof(uint16_t)`、步长固定 32 element。

UB 预算（blockH=64, blockW=256）：
- 2 字节输入：perBlock = 104064 B → UB 253952 时 `maxUbAvailable=2`
- 4 字节输入：perBlock = 169600 B → `maxUbAvailable=1`（`colUbBlockLoopNum=rowUbBlockLoopNum=1, rowUbFactor=64, colUbFactor=256`）
- SplitCore 增加 `max(1, ...)` 兜底，避免小 UB 下除 0

## 3. 确定性校验（必须项）

1. `count*sizeof(T) >= 32`：`DataCopyPad` 以字节计，最小块宽 32 元素 → fp32 128B / fp16 64B / bf16 64B，均 ≥32B；尾列列宽可 <32 元素，走 `DataCopyPad` 非对齐路径（现有）。
2. UB 预算：见上表，含 6 个 buffer 与 2 份 double buffer，`ubSize - 256(gather) - 1024(reserved)` 内。
3. Cast 链：fp32→e4m3/e5m2 必须 `SAT + CAST_RINT`（fp8 只允许 rint，tiling 已校验）；fp32→fp4 经 bf16 中间量（`Cast<U,bfloat16_t,SAT>`），与现有 fp16 路一致；fp16→fp32 用 `RegLayout::ZERO/ONE`（偶/奇 lane 拆分），无精度损失。
4. 禁用 API：仅使用 `Reg::*` + `__VEC_SCOPE__`，未引入 `AscendC::MicroAPI` / 裸 `asc_*` / 经典计算 API（与现有文件一致）。

## 4. tiling 变更

- `struct.h`：`TPL_SCALE_ALG_1`，DECL/SEL 列表 **追加在末尾**（`{0,2,1}`），alg0/alg2 的 tilingKey 不变（0/1/2 与 8/9/10），alg1 = 16/17/18
- `CheckDtype`：x 允许 `DT_FLOAT`
- `GetAttr`：scale_alg ∈ {0,1,2}；alg1 仅 FP8；alg2 仅 e2m1；`dst_type_max` 规则不变
- `SplitCore`：输入字节数按 dtype（2/4）；`maxUbAvailable` 兜底
- `AutoTiling`：`C%n==0` 分支 `* n` → `* colNormalBlock`（不均衡度 = max−min 块数），补 `allTiling.empty()` 检查
- `def.cpp` + 4 个 `config/*_binary.json`：x 增加 float32 × 4 dst（组合 8→12）

## 5. 数值验证手段（无 NPU）

1. Python 位精确模型 vs 更新后的 golden（覆盖 bf16/fp16/fp32 × alg0/1/2 × dst，随机 + 边界 amax）
2. op_host UT（tiling / infershape）
3. op_kernel UT（CPU debug，模板实例化 + 冒烟）
4. bisheng 内核二进制编译（dav-3510，验证 Reg API 使用合法性）
