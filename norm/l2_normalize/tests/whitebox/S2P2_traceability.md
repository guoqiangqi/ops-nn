# 参数推导可追溯性报告：l2_normalize (DAV_3510 / ASCEND950, Ascend950PR, 64 AIV, UB 248KB)

> 源码基线：op_host/arch35/l2_normalize_tiling.cpp（下文行号均指该文件，另有标注者除外）。
> 平台常量代入：ubSize=248KB=253952B → ubBudget = ubSize - UB_RESERVED(8KB) = 245760B（:770, :62）；
> es = 2 (float16) / 4 (float32)（:764, :123）；REDUCE_TMPBUF_MIN=4096（:67）；AR_ROW_ALIGN_2VL=128（:65）；VL_FP32=64（:66）。

## Group: G1 (empty, key=1)

### 触发条件（tiling 源码）

| 条件 | tiling 源码位置 | 说明 |
|------|----------------|------|
| `static_cast<int64_t>(info.totalNum) == 0` | l2_normalize_tiling.cpp:794 | 任一 dim 为 0 → totalNum=0，优先级最高，路由 EMPTY（FillEmptyTiling :369-382，ASCENDC_TPL_SEL_PARAM :378） |

### 内部变量 → params 等价推导

本 group 无内部变量回溯（info.totalNum 为 shape 直接派生量，无中间计算）。

## Group: G2 (elewise, key=256)

### 触发条件（tiling 源码）

| 条件 | tiling 源码位置 | 说明 |
|------|----------------|------|
| `axisList.empty()` | l2_normalize_tiling.cpp:798 | axis 属性经折叠/校验/去重后为空列表（axis 缺省 {} 或显式空），路由 ELEWISE（FillElewiseTiling :326-367，SEL :361） |

### 内部变量 → params 等价推导

本 group 无内部变量回溯（axisList.empty() 为 axis 属性直接判定）。
隐式前置：totalNum != 0（否则已被 G1 接管），故 info.totalNum ∈ [1, 500]。

## Group: G3 (ar, keys 513/769)

### 触发条件（tiling 源码）

| 条件 | tiling 源码位置 | 说明 |
|------|----------------|------|
| `info.segCount == 1 && info.a0Size == 1` | l2_normalize_tiling.cpp:802 | 折叠后恰一个 R 段且位于最内层（尾轴） |
| `ubFactorN >= 1` | l2_normalize_tiling.cpp:806 | 单行可全量驻留 UB → AR_FULLLOAD（FillArFullLoadTiling :411-444，SEL :437） |
| `ubFactorN == 0`（else 分支） | l2_normalize_tiling.cpp:809 | 单行超出 UB → AR_SPLIT_D（FillArSplitDTiling :446-488，SEL :482） |

### 内部变量 → params 等价推导

| 内部变量条件 | 计算链 | 等价 params 条件 | 写入位置 |
|-------------|--------|-----------------|---------|
| `ubFactorN >= 1` | :805 `ubFactorN = SolveArFullLoadRows(CeilAlign(info.rSize, AR_ROW_ALIGN_2VL), es, ubBudget)`；:270-287 求解器：bytes(u) = (4*es+4)*u*cols + CeilAlign(u,64)*4 + max(ComputeReduceBufSize(u*cols), 4096) ≤ ubBudget 的最大 u；u=1 不满足则返回 0 | float16: 12*cols + 256 + 4096 ≤ 245760 ⟺ cols ≤ 20096（128 对齐）⟺ **info.rSize ≤ 20096**；float32: 20*cols + 256 + 4096 ≤ 245760 ⟺ cols ≤ 12032 ⟺ **info.rSize ≤ 12032** | per_dtype.float16/float32.info.rSize（取值边界：fp16 hi=20096 / fp32 hi=12032，T3K1） |
| `ubFactorN == 0` | 同上（求解器返回 0 ⟺ bytes(1) > ubBudget） | float16: **info.rSize ≥ 20097**（cols ≥ 20160 → bytes(1)=246272 > 245760）；float32: **info.rSize ≥ 12033**（cols ≥ 12160 → bytes(1)=247552 > 245760） | per_dtype.float16/float32.info.rSize（取值边界：fp16 lo=20097 / fp32 lo=12033，T3K2） |
| `ubFactorN >= 1` / `== 0`（文字形式） | 同上 | "float16 时 info.rSize ≤ 20096 → key 513，≥ 20097 → key 769；float32 时 ≤ 12032 → 513，≥ 12033 → 769" | constraint_note（约束文字） |

边界数值验证（代入验算）：
- fp16 rSize=20096: cols=CeilAlign(20096,128)=20096，bytes(1)=12×20096+64×4+max(1280,4096)=241152+256+4096=245504 ≤ 245760 ✓ fullload；
- fp16 rSize=20097: cols=20160，bytes(1)=241920+256+4096=246272 > 245760 ✓ split-D；
- fp32 rSize=12032: cols=12032，bytes(1)=20×12032+256+4096=244992 ≤ 245760 ✓ fullload；
- fp32 rSize=12033: cols=12160，bytes(1)=243200+256+4096=247552 > 245760 ✓ split-D。

### 复合维度映射

本 group 无耦合维度（info.segCount / info.a0Size 退化为常量 1，info.rSize 独立采样，info.a1Size 为 group_dims 独立采样）。

## Group: G4 (ara_strided, key=1025)

### 触发条件（tiling 源码）

| 条件 | tiling 源码位置 | 说明 |
|------|----------------|------|
| `info.segCount == 1 && info.a0Size > 1` | l2_normalize_tiling.cpp:811 | 单 R 段非尾轴（内侧仍有 A 维），路由 ARA_STRIDED（FillAraStridedTiling :513-553，SEL :545） |

### 内部变量 → params 等价推导

| 内部变量条件 | 计算链 | 等价 params 条件 | 写入位置 |
|-------------|--------|-----------------|---------|
| `params.rChunk == rSize`（full 形态）/ `params.rChunk < rSize`（行分块形态） | :510 `params.rChunk = std::min(rSize, params.rChunkMax)`；:311 `rChunkMax = min(rSize, ARA_REPEAT_MAX=255, rUb)` | **info.rSize ≤ 255** ⟹ rChunk==rSize（full-load 形态，rUb ≥ 255 时）；**info.rSize > 255** ⟹ rChunk=255 < rSize（行分块形态） | group_dims.info.rSize（取值范围 [1, 320] 跨越 255，覆盖两种形态）+ constraint_note（约束文字） |

注：rChunk 形态不影响 tiling key（同 1025），属于同 key 参数变体；rUb 由 UB 预算求解（:300-310），在 info.a0Size ≤ 256、info.rSize ≤ 320 的用例范围内 rUb ≥ 255 恒成立（验证：rUb 下界 ≈ (245760 - 256×4 - 4096)/(12×256) ≈ 77（fp16 最紧情形 a0Size=256）——此时 rSize > 255 且 rChunkMax=min(rSize,255,77)=77 < rSize 仍为行分块形态，两种形态的判定不受影响）。

### 复合维度映射

本 group 无耦合维度（info.segCount 退化常量 1；info.a0Size 路由范围 [2,256]；info.rSize / info.a1Size 为 group_dims 独立采样）。

## Group: G5 (multi_seg, key=1281)

### 触发条件（tiling 源码）

| 条件 | tiling 源码位置 | 说明 |
|------|----------------|------|
| else（前述分支均不满足） | l2_normalize_tiling.cpp:815-816 | info.segCount >= 2（≥2 个 R 段），路由 MULTI_SEG（FillMultiSegTiling :603-755，SEL :747） |

### 内部变量 → params 等价推导

| 内部变量条件 | 计算链 | 等价 params 条件 | 写入位置 |
|-------------|--------|-----------------|---------|
| `info.dimNum > 0 && info.isReduce[0]`（R 前导 → 前插 A[1]） | :608-609 | **info.a1Size == 1** ⟺ 折叠序列以 R 开头（首个 R 段左侧无 A 维） | group_dims.info.a1Size（取值范围 [1,8]，含 1）+ constraint_note |
| `endsWithA = !seq.back().second` | :615 | **info.innerA0Size == 1** ⟺ 序列以 R 结尾（AR 内层块形态）；**info.innerA0Size ≥ 2** ⟺ 以 A 结尾（ARA 内层 tile 形态） | group_dims.info.innerA0Size（取值范围 [1,8]，含 1）+ constraint_note |
| rank ≤ 8（RANK_MAX） | :776 `rank < RANK_MIN \|\| rank > RANK_MAX` | 最深结构 rank = (info.a1Size>1) + info.segCount + (info.segCount-1) + (info.innerA0Size>1) ≤ 8：info.segCount=4 时 info.a1Size 与 info.innerA0Size 不可同时 >1 | per_dtype 条目切分（segCount=4 的两个 entry 分别固定 info.a1Size==1 / info.innerA0Size==1）+ constraint_note |

注：endsWithA 与 a1Size 前导形态不影响 tiling key（同 1281），属于同 key 参数/子形态变体（源码注释 :606-614、:615、kernel 分支 C12）。

### 复合维度映射

本 group 无耦合维度（info.segCount 离散 [2,3,4]；info.a1Size / info.rSize / info.innerA0Size 为 group_dims 独立采样）。

## 约束核验（constraint_note 一致性）

- G3 constraint_note 中 "≤ 20096 / ≥ 20097 / ≤ 12032 / ≥ 12033" 与上表 per_dtype.info.rSize 边界行一一对应 ✓（无中间变量 ubFactorN 残留）
- G4 constraint_note 中 "255（repeatTimes uint8 上界）" 与 rChunk 推导行对应 ✓（无 rChunkMax/rUb 残留）
- G5 constraint_note 中 "A[1] 前插 / 以 R 结尾 / 以 A 结尾" 与 a1Size/innerA0Size 推导行对应 ✓（无 seq/endsWithA 残留）
- G1/G2 constraint_note 无中间变量 ✓
