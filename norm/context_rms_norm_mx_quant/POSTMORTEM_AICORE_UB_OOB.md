# Postmortem: AICore UB Access Address Overflow (errcode 341)

**算子**：`context_rms_norm_mx_quant` (ascend950 regbase full_load)
**日期**：2026-04-15
**严重度**：高 — `fail2.csv` 10/10 用例 VEC_ERROR，kernel 运行时 trap
**状态**：已修复

---

## 1. 现象

`fail2.csv` 全部 10 条用例在 TTK (卡 1) 上出现：

```
STATUS: FAIL    PRECISION_STATUS: FAIL
BIN_GOLD: NO_OUTPUT    BIN_PERF: UNKNOWN
ERROR ... VEC_ERROR encountered
```

失败 shape 分布：
- headDim ∈ {50, 70, 100, 150, 250, 300} —— **全部非 32B 对齐**
- dtype 组合（bf16/fp16 × fp32/bf16/fp16 × e4m3/e5m2）全部命中
- scaleAlg ∈ {OCP, cuBLAS} 都命中，与 smooth_scale 无关

## 2. 根因

**`CompactAndTailPad` 错误地把 `xTmpBuf` aliased 成 DX 紧凑 scratch，写穿 UB**。

### 2.1 xTmpBuf 的原始语义

`xTmpBuf` 是 `CalculateSquareReduceSumRCommon` 路径的 binary-fold partial-sum scratch，容量：

```
xTmpBufSize = curMMax * headNum * firstVcaddNumCeilAlign * sizeof(float)
```

其中 `firstVcaddNumCeilAlign` 是 VL 级（≥8）的小常数——整个 buffer 设计为**每行只放每个 sub-row 的单次规约结果**，体积小。

### 2.2 CompactAndTailPad 的错误假设

原代码注释：

```
// Reuse xTmpBuf as the scratch compact buffer. xTmpBuf is curM * headNum *
// firstVcaddNumCeilAlign floats which is larger than curM * perRowElems * DX
// for typical cases (firstVcaddNumCeilAlign is VL-aligned ≥ 8).
LocalTensor<DX> compactLocal = xTmpLocal.template ReinterpretCast<DX>();
```

隐含要求：

```
headNum * firstVcaddNumCeilAlign * sizeof(float)   ≥   quantRowFp32Aligned * sizeof(DX)
```

实测反例（fail2.csv）：

| Case | 左 (B) | 右 (B) | 比值 |
|---|---|---|---|
| `2x35683x4x70` (fp16, nMx=9→10) | `4*8*4 = 128` | `10*32*2 = 640` | **1:5** |
| `4x3689x4x300` (fp16, nMx=38)    | `4*8*4 = 128` | `38*32*2 = 2432` | **1:19** |
| `2x15539x12x50` (fp16, nMx=19→20)| `12*8*4 = 384`| `20*32*2 = 1280` | **1:3.3** |

假设**从不成立**——只要 `headNum < quantRowFp32Aligned/firstVcaddNumCeilAlign*sizeof(DX)/4` 就会越界，也就是几乎所有真实 shape。

### 2.3 进入 compact path 的前提

```cpp
alignedAndTight = (headDim == headDimAligned) && (perRowElems == quantRowLen)
```

fail2.csv 里所有用例 `headDim != headDimAligned`，`alignedAndTight = false`，全部进入 compact path 立即触发越界。

### 2.4 越界放大链

进入 compact path 后按顺序执行：

1. `Duplicate(compactLocal, 0, curM * perRowElems)` —— 一次性写 curM*(320~2432) DX 字节；xTmpBuf 只够前几行，后续**直接写到 UB 邻接的其他 TBuf**（normOutBuf / workBuf / 甚至 TQue 元数据区）
2. `DeletePadDataBytes(...)` —— 对每行 headNum 个 head 做 DataCopyUnAlign 字节级搬运，进一步把 "tight 压缩数据" 写到相同的越界区域
3. `DataCopy(normOutLocal, compactLocal, ...)` —— 把越界的污染数据再拷回 normOutBuf

硬件检测到 AICore Vector 访问 UB 地址越界，立即 trap：

```
errcode: 341    errorStr: UB access address overflow    subErrType: 0x4
exception: aivec error (all cores)
```

所有 core 同时 trap（因为相同的 kernel 对每个 core 的 curM 行做相同操作），每条用例必崩。

## 3. 定位过程

1. **抓 10/10 VEC_ERROR 的原始 plog** (`/root/ascend/log/debug/plog/plog-5317*.log`)
   - 10 个 plog 全部同一 `errcode: 341 UB access address overflow`
2. **排除 tiling/dtype 条件分支差异**——10 个 shape dtype 组合都崩 → 定位到通用代码路径
3. **对比 Tiling 预算 vs Init 真实分配**
   - 顺带发现 Tiling 里 `qrAligned = nMx*32` 而 Init 里 `quantRowFp32Aligned = nMxBlockAligned*32`，奇数 nMx 时每行少预留 32 elements（约 ~7KB per 85 行），是次要 bug
4. **审 kernel CompactAndTailPad 源码**——注释里明写复用 xTmpBuf 的大小假设，代入 Case 10 (1:5)、Case 8 (1:19) 立即证伪
5. **结论**：compactBuf 必须独立分配，不能复用 xTmpBuf

## 4. 修复（方案 A：独立 compactBuf）

### 4.1 kernel 改动 `op_kernel/arch35/context_rms_norm_mx_quant_full_load.h`

```cpp
// 成员
TBuf<TPosition::VECCALC> compactBuf;

// Init
uint64_t compactBufSize = curMMax * quantRowFp32Aligned * sizeof(DX);
compactBufSize = CeilAlign32(compactBufSize);
pipe.InitBuffer(compactBuf, compactBufSize);

// CompactAndTailPad
LocalTensor<DX> compactLocal = compactBuf.Get<DX>();  // 替换原来的 xTmpBuf.ReinterpretCast
```

### 4.2 tiling 改动 `op_host/arch35/context_rms_norm_mx_quant_full_load_tiling.cpp`

```cpp
int64_t nMxBlockAligned = (nMx + 1) / 2 * 2;    // 与 Init 口径统一（修次要 bug）
int64_t qrAligned = nMxBlockAligned * MX_BLK;   // 原来用 nMx*MX_BLK
int64_t compactBufSize = CeilAlign(qrAligned * xElem, BLOCK_BYTES);
int64_t scaleBufSize = CeilAlign(nMxBlockAligned * 2, BLOCK_BYTES);

perRowUbSize = DB_NUM * xBufSize
             + DB_NUM * yBufSize
             + DB_NUM * scaleBufSize
             + maxExpBufSize
             + maxExpBufSize
             + normOutBufSize
             + compactBufSize   // <-- 新增
             + xTmpBufSize;
```

### 4.3 rf 回算效果（Case 10）

| | 修复前 | 修复后 |
|---|---|---|
| perRowUbSize (B) | 2688 | 3456 |
| rowFactorMaxByUb | 93 | 72 |
| 实际 rf（被 blockFactor 整除修正后）| **85** (超 UB 崩) | **51** (安全) |

## 5. 验证

**fail2.csv 回归**（ascend950 wangpengbo 容器，卡 1）：

```
10/10 STATUS:PASS  PRECISION_STATUS:PASS  BIN_GOLD 100.0%,100%
BIN_PERF: 575.88 ~ 2493.94 us
VEC_ERROR count: 0
```

## 6. 教训

1. **跨 buffer 的 reinterpret 复用必须有 size 断言**
   把 `xTmpBuf` 作为 float scratch 设计，然后 reinterpret 成 DX 紧凑 buffer 是**两套完全不同的 size 语义**。复用时必须：
   - 要么在 Init 阶段取 max 后按大的分配（但会浪费内存）
   - 要么编译期 / 运行期断言 `sizeof(A_design) >= sizeof(B_usage)`（本 case 不成立）
   - 要么**用独立 buffer**（我们选的方案）

2. **tiling 预算与 kernel Init 必须同口径**
   本 case 里 `qrAligned` (nMx 和 nMxBlockAligned) 的不一致漂移了 ~7KB，单独不致崩但会把 rf 推到危险边界，放大第 1 条的越界后果。新加 buffer 时，tiling 预算里任何中间变量都必须与 Init 表达式字面对齐。

3. **AICore errcode 341 UB access overflow 在 plog 里有完整 errorStr**
   `/root/ascend/log/debug/plog/plog-<pid>_*.log` 是查 VEC_ERROR 根因的第一手资料，grep `errcode\|errorStr\|subErrType` 就能看到。不需要 msprof / cannsim 就能定位 UB 越界。subErrType 0x4 对应 UB 访问越界（非 L1/MTE/cube）。

4. **fail 用例筛选 dtype/scaleAlg 组合都无差异 → 定位 code path 而非数据路径**
   如果 fail 和 pass 的唯一区别是 `headDim` 是否对齐，就应该立刻去看 align 分支的代码差异，而不是怀疑 dtype 分支。本 case 最快的路径是从 `alignedAndTight` 早返回反推。

## 7. 受影响文件 / 相关文档

- `op_kernel/arch35/context_rms_norm_mx_quant_full_load.h` (member + Init + CompactAndTailPad)
- `op_host/arch35/context_rms_norm_mx_quant_full_load_tiling.cpp` (nMxBlockAligned + compactBufSize)
- TTK 远程验证流程见 `.claude/skills/ascendc-remote-exec/TTK_RUNBOOK.md`
