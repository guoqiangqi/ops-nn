# 输出点位 → 计算核 反算工具（32 核场景）

压测错误点位定位用途：给定 aclnnMatmul 用例输出张量的坐标点，反算该点由哪个 AIC 核计算。
适用于 **32 核目标机器**（32 AIC + 64 AIV，即 UT 平台 `CORE_NUM=32, vector_core_cnt=64` 的 Ascend950），
CANN 版本 9.2.0（目录名 cann-9.3.0），设备 arch35 / DAV_3510。

本目录记录两个反算公式（均已上板实测 + 源码逐行推导），脚本见 `point_to_core.py`。

---

## 公式一：aclnnMatmul 2D → MatMulV3（key 2 / 24578）

### 适用条件

| 项 | 值 |
|---|---|
| 输入 shape | x1 `[4096, K]` × x2 `[K, 4096]`，K ∈ {4096, 11056}，输出 `[4096, 4096]` |
| dtype | FLOAT32 / FLOAT16 / BFLOAT16（三种均可，公式统一） |
| format | ND；无 bias、无转置、无标量 alpha 之外的属性 |
| 核数 | 32 AIC |
| 执行单算子 | MatMulV3（FP32 → tilingKey **24578** BASIC_SPLIT_K；FP16/BF16 → tilingKey **2** BASIC；分块映射相同） |
| 二进制 | `MatMulV3_ND_ND_ND_ND_<DT>_..._high_performance.o` |

### 分块模型（32 核）

- 输出切分为 **16×16 = 256 个 256×256 的 L1 块**（mL1=nL1=256；256%32=0 → 无尾块重切，
  mTailCnt=nTailCnt=1，每核恰好 8 块，32 核全用满）
- 核迭代为**轮转**（`for (tileIdx = 核号; tileIdx < 256; tileIdx += 32)`）→ **块 b 由核 b mod 32 计算**
- 块号→块坐标用 **WINDOW_LEN=4 滑窗 swizzle**（同窗 4 个 M 块共享 A 数据提升 L2 命中，奇数窗行 N 反向扫描）
- FP32 的 BASIC_SPLIT_K 仅是**核内** K 轴切片（fixpipe 累加），不改变块归属：每块由唯一核完整算完并写出

### 反算公式

```
输入: (row, col)，0 ≤ row, col < 4096

m    = row // 256            # M 块坐标 0..15
n    = col // 256            # N 块坐标 0..15
R    = m // 4                # 滑窗行 0..3
mOff = m % 4                 # 窗内 M 偏移
n'   = n          （R 为偶数）
    = 15 - n      （R 为奇数） # 奇数窗行 N 反向
b    = 64*R + 4*n' + mOff     # 块号 0..255
核号 = b % 32
```

反向：核 c 拥有块 {c, c+32, …, c+224}（8 块），块 (m, n) 覆盖行 [256m, 256m+256) × 列 [256n, 256n+256)。

### 推导与验证依据

- 路由：`mat_mul_v3/op_host/op_api/aclnn_matmul.cpp` `CreateMatmulGraphImpl`（2D×2D →
  `MatMulDimNum2And2Graph` → `MatmulProcess` → l0op MatMulV3）
- 调度：Blaze/CMCT `BlockSchedulerMatmulBasic`（`third_party/ops-tensor/include/blaze/gemm/block/
  block_scheduler_matmul_basic.h`，`WINDOW_LEN=4` 常量）+ `kernel_matmul_basic.h` 轮转循环
- tiling 实测（28 核本机 dump，L1 参数与核数无关）：mL1=nL1=256、baseM=baseN=256、
  tailCnt=1×1（块数整除核数时）、kL1=128（K=4096/11056 与 FP32/FP16 均实测一致）
- 32 核 tilingKey：源码推演（256%32=0 → streamK 不可达 → BASIC/splitK）+ 真机 UT 交叉验证
- 点位验证：case 58（FP32 [4096,11056]）9 个点位问答实测一致，见 `point_to_core.py --selftest`

---

## 公式二：aclnnMatmul 3D → BatchMatMulV3（key 2，CSV case 28）

### 适用条件

| 项 | 值 |
|---|---|
| 输入 shape | x1 `[768,128,768]` × x2 `[768,768,128]`，输出 `[768,128,128]` |
| dtype | FLOAT16 |
| format | ND；无 bias |
| 核数 | 32 AIC |
| 执行单算子 | **BatchMatMulV3**（aclnnMatmul 对双 3D 输入自动路由，非 MatMulV3），tilingKey **2** |
| 二进制 | `BatchMatMulV3_ND_ND_ND_ND_FP16_FP16_FP16_FP16_high_performance.o` |

### 分块模型与推导

- tiling 实测解码：m=n=128, k=768, **mL1=nL1=128**（每 batch 恰 1 个 128×128 tile）、
  skSingleCoreK=768（整 K，FP16 不切 K）、batchDimAll=768、tailCnt=1×1
- kernel 链：`batch_mat_mul_v3.cpp`（BASIC_LEVEL+BASIC+FOR_BATCH 分支）→ `MatMulActKernel` →
  `KernelMatmulWithoutQue` + `BlockSchedulerAswtBuiltIn`
- 循环：`for (tileIdx = 核号; tileIdx < 768; tileIdx += 32)`；`batchIdx = tileIdx / tileNum`，
  tileNum = mTileNum×nTileNum = 1 → **tile 号 = batch 号**；滑窗 swizzle 退化为 (0,0)
- 768 % 32 = 0 → 每核恰好 24 个 batch，无余数；batch>1 时尾块重切逻辑整体跳过

### 反算公式

```
输入: (batch, row, col)，batch ∈ [0,768)，row, col ∈ [0,128)

核号 = batch % 32        # row、col 不影响归属
```

反向：核 c 独占 batch {c, c+32, c+64, …, c+736}（24 个），每个 batch 的完整 128×128 输出由该核算完写出。

### 验证依据

- 路由：`aclnn_matmul.cpp`（dimTensor1≥3 && dimTensor2≥3 → `MatMulDimNumBothGe3Graph` →
  `BatchMatmulProcess`）；MatMulV3 注册校验强制 2D，3D 必然走 BatchMatMulV3
- tiling 实测：case 28 本机 dump（100 字节逐字段解码，usedCoreNum=28、batchDimAll=768）
- kernel 源码：`kernel_matmul_without_que.h` 轮转循环 + `block_scheduler_aswt.h` GetBlockCoord

---

## 公式三：WeightQuantBatchMatmulV2 INT8 per-group（key 4345319426，CSV case 16/17）

### 适用条件

| 项 | 值 |
|---|---|
| 输入 | x `[8192,512]` FP16/BF16 × w `[512,8192]` INT8，scale/offset `[16,8192]` FLOAT，group_size=32（per-group 反量化） |
| 输出 | y `[8192,8192]`，dtype 同 x |
| format | ND；无 bias、无转置 |
| 核数 | 32 AIC |
| 执行单算子 | **WeightQuantBatchMatmulV2**，tilingKey **4345319426**（ANTI_REG / RegBase 路径） |
| 二进制 | `WeightQuantBatchMatmulV2_fp16_int8_weight_nd_fp16_high_performance.o`（BF16 同构） |

### 分块模型（32 核）

- RegBase tiling 求解（离线重放真平台参数：UB 253952 / L1 524288 / L0C 262144）：
  **cubeNumBlocksM=4，cubeNumBlocksN=8**（mDim=1<<2 枚举命中，4×8=32 恰好用满核）
- 核内映射（`weight_quant_batch_matmul_v2_reg_base_common.h`）：
  `nDimIdx = blockIdx / cubeNumBlocksM`，`mDimIdx = blockIdx % cubeNumBlocksM`（**M 为快索引**）
- 每核输出块：行 `[mIdx*singleM, mIdx*singleM+singleM)` × 列 `[nIdx*singleN, (nIdx+1)*singleN)`
  其中 singleM = CeilAlign(⌈8192/4⌉,16) = **2048**，singleN = ⌈8192/8⌉ = **1024**（均整除，无尾块）

### 反算公式

```
输入: (row, col)，0 ≤ row, col < 8192

核号 = (row // 2048) + 4 * (col // 1024)
```

反向：核 c 覆盖行 [2048*(c%4), 2048*(c%4+1)) × 列 [1024*(c/4), 1024*(c/4+1))，恰好 2048×1024 一整块。

### 推导与验证依据

- 32 核 tiling 由**离线 UT 重放**求解（611 个 ophost tiling 对象 + CANN faker 框架链接为
  `wqbmm_ut2`，平台参数取自真机）；同一 runner 的 28 核对照完整复现了真机实测
  （mDim=7、nDim=4、singleM=1184、singleN=2048、key 4345319426），保真度经过验证
- 28 核公式不同（mDim=7, nDim=4, singleM=1184, singleN=2048，带尾块）：
  `核号 = (row//1184) + 7*(col//2048)` 仅当块内、尾块行需夹取 `min(mIdx*1184 + 1184, 8192)`，
  见 ops-nn UT `test_weight_quant_batch_matmul_v2_reg_base_tiling.cpp`

---

## 公式四：WeightQuantBatchMatmulV2 HIFLOAT8 per-channel（key 302198786，CSV case 18/19）

### 适用条件

| 项 | 值 |
|---|---|
| 输入 | x `[8192,512]` FP16/BF16 × w `[512,8192]` HIFLOAT8，scale `[1,8192]` FLOAT，group_size=0（per-channel） |
| 输出 | y `[8192,8192]`，dtype 同 x |
| format | ND；无 bias、无转置、无 offset |
| 核数 | 32 AIC |
| 执行单算子 | **WeightQuantBatchMatmulV2**，tilingKey **302198786**（N_FIRST_BASIC_BLOCK 路径） |
| 二进制 | `WeightQuantBatchMatmulV2_fp16_hifloat8_weight_nd_fp16_high_performance.o`（BF16 同构） |

### 分块模型（32 核）

- N_FIRST_BASIC_BLOCK tiling：输出仅按 **N 列切 32 个主块 × 256 列**（mainBlockCount=32，
  8192/256=32 恰好整除 → tailBlockCount=0），M 轴不切（每核算全部 8192 行，K 轴分步循环）
- 核内映射（`weight_quant_batch_matmul_v2_basic_block_controller.h`）：
  `nDimIdx = blockIdx % cubeNumBlocksN`，主块轮转

### 反算公式

```
输入: (row, col)，0 ≤ row < 8192, 0 ≤ col < 8192

核号 = col // 256        # row 不影响归属
```

反向：核 c 独占列 [256c, 256c+256) 的全部行。

### 推导与验证依据

- 32 核 tiling 由同一离线 runner 求解（key 302198786、mainBlockCount=32、tailBlockCount=0）；
  28 核对照同 key 且 tailBlockCount=4（28 主块 + 4 尾块），与源码 `ComputeBasicTiling`
  的 32/28 核推演结构一致
- 28 核时列块 [28,32) 为尾块（col//256 ∈ [28,32) 需按尾块调度二次分派），公式仅 32 核严格成立

---

## 脚本使用

单文件 `point_to_core.py`，纯 Python 标准库、零依赖，拷走即用。

```bash
# 2D MatMul（支持一行多点：ROW COL 成对出现）
python3 point_to_core.py mm2d 63 705 539 1729
# (63,705) -> core 8
# (539,1729) -> core 26

# 3D BatchMatMul（BATCH ROW COL 三元组）
python3 point_to_core.py bmm3d 5 63 705 767 0 0
# (5,63,705) -> core 5
# (767,0,0) -> core 31

# WeightQuantBatchMatmulV2 case16/17（INT8 per-group）
python3 point_to_core.py wqbmm_int8 2048 1024
# (2048,1024) -> core 5

# WeightQuantBatchMatmulV2 case18/19（HIFLOAT8 per-channel）
python3 point_to_core.py wqbmm_hif8 1234 1024
# (1234,1024) -> core 4

# 内置验证点位
python3 point_to_core.py check
```

作为库导入（移植到其它脚本/机器）：

```python
from point_to_core import mm2d_core, bmm3d_core, wqbmm_int8_core, wqbmm_hif8_core

mm2d_core(539, 1729)          # -> 26
bmm3d_core(767, 0, 0)         # -> 31
wqbmm_int8_core(2048, 1024)   # -> 5
wqbmm_hif8_core(1234, 1024)   # -> 4
mm2d_core(63, 705, cores=32)  # cores 为可选参数, 默认 32
```

---

## 边界与注意事项

1. **CSV 的 "Op Name" 列是 aclnn 名，不是实际执行单算子**（MatMul 2D→MatMulV3、3D→BatchMatMulV3）。
2. **公式一仅严格适用 32 核**：256 块整除 32。28 核时 256%28=12 → host 会下发 mTailCnt×nTailCnt
   尾块重切（本机实测 3×2），最后一轮块会被 M/N 拆分，简单轮转公式失效，需另行推导。
3. **公式二对非整除核数仍成立**（core = batch % cores；余数只造成各核 batch 数差 1，
   batch>1 时无尾块重切），但每核 batch 数不再均匀（28 核时前 12 核 28 个、后 16 核 27 个）。
4. **shape/dtype/attr 变化需重推**：换输出尺寸会改变 mL1/nL1/块数/窗行；换 bias/转置/NZ 格式会
   走不同 kernel 分支。本公式的参数化版本见脚本函数签名，但仅对已验证组合保证正确。
5. **32 核真机闭环确认方法**：开 `ASCEND_GLOBAL_LOG_LEVEL=0 ASCEND_SLOG_PRINT_TO_STDOUT=1` 跑用例，
   `DefaultTilingInfoDump` 中第 5/6 个数应为 mL1/nL1（256 或 128），第 12/13 个数应为
   mTailCnt/nTailCnt（1/1），即可确认分块前提成立。
6. **公式三/四仅 32 核成立**：WQBMV2 的 RegBase 求解器按核数枚举 mDim∈{1,2,4,8,16,32}，
   28 核命中默认回退切分（mDim=7×nDim=4，带尾块），公式不同；HIF8 的 N_FIRST 在 28 核时
   产生 4 个尾块（列块 28..31），尾块由主块核按轮转二次分派，简单整除公式失效。
7. **离线求解方法可复现**：611 个 ophost tiling 对象（`ops-nn/build/**/ophost_nn_tiling_obj.dir`
   全量 + opbase extra）与 CANN faker（`tests/ut/common`）链接，`-D_GLIBCXX_USE_CXX11_ABI=0`
   编译，去掉 `librt2_registry.a`（避免注册表双实例），即可在 x86 上按任意核数重放 host tiling。

## 附注

本会话中同样推导过的其它映射（未含在本工具内，如需可扩展）：
- Equal（AIV 算子，tilingKey=8）：按元素总量分块，`core = ⌊(row×4096+col) / blockFormer⌋`，
  blockFormer 随 AIV 核数变化（64 AIV: 266752；32 AIV: 524288 行对齐）
