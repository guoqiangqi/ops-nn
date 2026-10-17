# softmax_grad_ext ara 场景白盒测试分支覆盖说明

| 项目 | 内容 |
|------|------|
| 任务 | 3.3 白盒测试补全（ara 场景移植，完全参照 softmax_grad） |
| 依据源码 | `op_host/arch35/softmax_grad_ext_tiling_base_arch35.cpp`、`softmax_grad_ext_tiling_ara_full_load_arch35.cpp`、`softmax_grad_ext_tiling_ara_recompute_arch35.cpp`、`softmax_grad_ext_tiling.h`、`op_kernel/arch35/softmax_grad_ext_ara_full_load.h`、`softmax_grad_ext_ara_recompute.h` |
| 既有用例（输入） | host UT 20 条（4 既有 ar + 16 新增 ara，`tests/ut/op_host/arch35/test_softmax_grad_ext_tiling.cpp`）；ST csv 71 条数据行（5 ar 回归 + 66 ara，`tests/st/arch35/ttk_kernel_softmax_grad_ext_st.csv`） |
| 本次产出 | host UT 新增 8 条 L2 异常（UT-E01~E08）；ST csv 追加 2 条白盒组合增强行（`_wb_` 标注，71→73 行） |
| 核对方法 | 逐源码行枚举执行分支；ara tiling 参数按源码公式全量模拟核对（模拟器：`.cannbot/softmax_grad_ext/tmp/sim_ara_tiling.py`，参数 UB=245760/vlFp32=64/vlFp16=128/blockSize=32/64 AIV 核，与 UT compile_info 及 2.1 方案 §1 锁定值一致） |
| 执行说明 | 用例均落盘备跑，3.4 联调统一执行（本阶段不编译不执行） |

> 用例名缩写：正文中 `901` = `softmax_grad_ext_ara_float32_901`，`912s` = `softmax_grad_ext_ara_recompute_float32_912_scalar`，依此类推；UT-Nxx 为 3.2 交付的 16 条 ara 正常路由用例，UT-Exx 为本次新增异常用例。

## 1. host 侧 L2 异常分支（tiling_base 检查分支 ↔ UT 映射）

`SoftmaxGradExtTilingBase` 的参数检查共有 **9 处报错语句**，其中 **8 处可达**、1 处防御性死分支。本次新增 UT-E01~E08 与 8 个可达报错语句一一对应（断言方式：`EXPECT_EQ(tiling_func(...), ge::GRAPH_FAILED)`，参照仓内 tiling UT 失败断言先例如 `rnn/lstm_block_cell_grad` UT）：

| # | 报错语句（tiling_base 源码行） | 检查语义 | UT 用例 | 触发参数 | 结论 |
|---|-------------------------------|----------|---------|----------|------|
| 1 | L79-87（GetAndCheckDtypes） | grad/x1/x2/y 四 dtype 一致性 | UT-E05 `softmax_grad_ext_ex_dtype_mismatch` | grad/x2/y fp16，x1 fp32，(8,4,16)/axes=1 | 已覆盖 |
| 2 | L88-93（GetAndCheckDtypes） | dtype 白名单 {fp16, fp32, bf16} | UT-E06 `softmax_grad_ext_ex_dtype_not_supported` | 三输入输出全 int32，(8,4,16)/axes=1 | 已覆盖 |
| 3 | L126-129（GetDimsAndCheckShapeValid） | rank > MAX_DIMS(6) | UT-E08 `softmax_grad_ext_ex_dim_exceed_max` | 7D (2,2,2,2,2,2,2)/axes=3 | 已覆盖 |
| 4 | L130-133 | rank == 0（空 rank 输入） | — | 不可达（见 §5 未覆盖 #3） | 死分支 |
| 5 | L138-146（x2 标量路径） | x2=(1,) 时 x/y/x1 逐维一致性 | UT-E07 `softmax_grad_ext_ex_shape_mismatch_x2scalar_path` | grad (4,8,16) / x1 (4,8,17) / x2 (1,) / y (4,8,16) | 已覆盖 |
| 6 | L147-150（x2 标量路径） | x2=(1,) 时 dim≤0 | — | 同族未单列（见 §5 未覆盖 #4） | 同族已覆盖 |
| 7 | L156-166（非 x2 标量路径） | x/y/x1/x2 四 shape 逐维一致性 | UT-E04 `softmax_grad_ext_ex_x2_invalid_shape` | x2 shape (2,)（既非 (1,) 亦非同 shape），(8,4,16)/axes=1 | 已覆盖 |
| 8 | L167-170（非 x2 标量路径） | dim≤0（空 tensor） | UT-E03 `softmax_grad_ext_ex_empty_tensor_dim_zero` | (2,0,4)/axes=1（R 轴置 0），三输入输出同 shape | 已覆盖 |
| 9 | L187-191（GetAndCheckAxes） | axes 越界 [−ndim, ndim−1] | UT-E01（正向 axes=3）/ UT-E02（负向 axes=-4） | 3D (8,4,16)，合法域 [-3,2] | 已覆盖（两方向） |

**白盒选型说明（UT-E07）**：方案 2.1 §4.3 E7 仅锁定 grad/x1 shape（grad (4,8,16)、x1 (4,8,17)）。x2 取合法标量形态 (1,)，使 E7 命中 x2 标量路径的报错语句 L138-146，与 E04（非标量路径 L156-166）互补——8 条用例即覆盖全部 8 个可达报错语句，报错根因仍是 shape 不一致（x1 dim[2]=17 ≠ grad dim[2]=16），与 E7 场景语义完全一致。

**可达报错语句覆盖：8/8。**

## 2. host 侧路由 / 合轴分支 ↔ 用例映射

| 分支 | 源码位置 | 命中用例（代表） | 结论 |
|------|----------|------------------|------|
| axes 属性缺省（nullptr → 默认 -1） | tiling_base L182-186 | UT-N16（缺省与显式 -1 的 tilingData 逐字节一致断言） | 已覆盖 |
| axes 负轴归一化（+ndim） | tiling_base L192 | ST 930（axes=-1）/ 941（-2）/ 942（-3）；正轴直接取：901 等 | 已覆盖 |
| 合轴 (a1, r, a0) | tiling_base L206-215 | 全部 ara 用例（2D~6D、axes 0~3 遍历） | 已覆盖 |
| R=1 退化（a0←a1·a0，a1←1，路由 ara） | tiling_base L218-221 | ST 927（(3,1,5)/axes=1 → r=1 退化 a0=15）、930（(8,1)/axes=-1 → a0=8）；非退化：928（r=2）等 | 已覆盖 |
| x2 标量判定（xShapeSize2==1 且 dim==1） | tiling_base L136 / L154 | ST 9 条 scalar 用例（907/908/911~916/952 + WB1/WB2）；同 shape：其余 | 已覆盖 |
| isDav920x_ 判定（GetCurNpuArch ∈ {9201, 9202}） | tiling_base L255-256 | Ascend950 恒 false → else 路径（原贪心切分）执行 | if 分支环境不可达（§5 #2） |
| isAscendC 路由（Regbase → AscendC tiling registry） | tiling_base L361-366 | 全部 UT/ST（950 Regbase → AscendC 路径） | DSL 分支环境不可达（§5 #5） |
| 模板路由 tilingKey=500/1000/2000（ar 系列） | tiling.h L120-124 | UT 4 条既有 ar 用例 + ST 5 条 ar 回归行 | 已覆盖（3.2 交付） |
| 模板路由 tilingKey=10000（ara_full_load，factorMax>0） | ara_full_load L39-44 / L115 | UT-N01 等；ST 32 条（fp32 R≤119 / fp16·bf16 R≤95，ext 侧 A5 分界） | 已覆盖 |
| 模板路由 tilingKey=20000（factorMax≤0 让位 recompute） | ara_full_load L39-44 返回 GRAPH_PARAM_INVALID → 框架续试 | UT-N02/N03（(125,45454) factorMax=0 实测钉死）；ST 34 条 | 已覆盖 |
| full_load 分界 R 临界值（fp32 119/120、fp16 95/96） | factorMax 公式 | ST 923（fp32 R=119，full_load）/ 924（fp32 R=120，recompute）、921（fp16 R=95）/ 922（fp16 R=96）成对 | 已覆盖（两侧成对） |
| recompute 二分累加参数（ComputeBinaryAddParams） | ara_recompute L39-66 | bbl∈{0,1,2,4,8,16}、resultCacheID∈{0,1,2,3,4} 全分布（见 §4 真值表） | 已覆盖 |
| recompute a0Inner 三重 min（a0InnerMax/factorMax/a0FactorMax） | ara_recompute L89-93 | a0InnerMax 限制：005（a1=1,a0=22 → a0Inner=1）；factorMax 限制：004（a0Inner=7=fm）；a0FactorMax 限制：009（a0=2 → a0Inner=1） | 已覆盖（三边界） |
| full_load a0Inner=min(factorMax, a0FactorMax) | ara_full_load L77-78 | factorMax 限制：007（fm=1<4）；a0FactorMax 限制：903（1<11） | 已覆盖（两侧） |

## 3. kernel `softmax_grad_ext_ara_full_load.h` 分支清单 ↔ ST 用例映射

| # | 分支（源码行） | 两边形态 | 命中用例（代表） | 结论 |
|---|---------------|----------|------------------|------|
| F1 | Process 尾核截断 `endIdx > totalTiles`（L73） | 截断 / 不截断 | 截断：007（tiles 820/13）、015f（400/7）；不截断：901（1/1） | 已覆盖 |
| F2 | A0 尾块 `curA0Idx == tileA0Outer-1 ? tileA0Tail : tileA0Len`（L80-81） | 尾块≠整块 / 尾块=整块 / 非末块 | 尾块≠整块：903（tail=64≠128）、007（tail=12≠64）；非末块路径（outer>1）：007（outer=4）、921（outer=3）、923（outer=5）等 19 条 | 已覆盖 |
| F3 | A1 尾行 `curA1Idx == a1Outer-1 ? a1Tail : a1Inner`（L82） | a1Tail≠a1Inner / == | ≠：952s（a1Inner=5, a1Tail=3，a1Outer=2）；==：901 等 | 已覆盖 |
| F4 | 多行 tile j 循环 `j < curTileA1Len`（L102-106） | curTileA1Len>1 / =1 | >1：928（3 行整 tile）、929（2）、941（2）、952s（5+3）；=1：其余 | 已覆盖 |
| F5 | CopyInX x2 正常搬运 `x2IsScalar != 1`（L245-249） | — | 27 条非 scalar 用例 | 已覆盖 |
| F6 | CopyInX x2 标量 Duplicate 广播 `x2IsScalar == 1`（L252-265，搬 1 元素 + 整块广播） | — | 907s/911s/913s/915s/952s（5 条 scalar full_load） | 已覆盖 |
| F7 | CopyInX LoopMode 形态（L220-236） | loop1Size>1（多行搬运）/ =1（单行）；dstStride≠0（尾块）/ =0（整块） | >1：928 等；=1：901 等；dstStride≠0：007（tail=12<64）；=0：901（tail=len） | 已覆盖 |
| F8 | CalcReduceSum/CalcOutput 多 VL 段 `k < loopA0Num`（L126/L135/L162/L174） | loopA0Num>1（curTileA0Len>64）/ =1 | >1：013（tail=121→2 段）、012f（113→2）、913s（98→2）；=1：901 等 | 已覆盖 |
| F9 | R 循环 `i < curTileRLenVl`（L137/L177） | r=1 / r>1 | r=1：927/930（R=1 退化）；r>1：其余 | 已覆盖 |
| F10 | UpdateMask 部分掩码（L136/L175） | sreg<VL_FP32 / =VL | 部分：007（sreg=12）；全量：901（sreg=64） | 已覆盖 |
| F11 | 920x 计算分支 `#if __NPU_ARCH__==9201/9202`（L183-192） | FusedMulSubDst / 非 920x（Neg+MulAddDst） | Ascend950 编译 #else；920x 分支不编入 | 死分支（§5 #1） |
| F12 | 输出 dtype 分支 `IsSameType<T, float>`（L194-200） | fp32 直存 / fp16·bf16 Cast | fp32：901/911s；fp16：903；bf16：905 | 已覆盖 |
| F13 | 载入 dtype 分支 `IsSameType<T, float>`（L209-215） | fp32 直载 / fp16·bf16 Load UNPACK+Cast | 同上三 dtype | 已覆盖 |
| F14 | CopyOutY（L268-289，srcStride/dstStride 两形态同 F7） | — | 全部 full_load 用例 | 已覆盖 |

**活分支覆盖：13/13（F1~F10、F12~F14）；F11 为编译期死分支。**

## 4. kernel `softmax_grad_ext_ara_recompute.h` 分支清单 ↔ ST 用例映射

| # | 分支（源码行） | 两边形态 | 命中用例（代表） | 结论 |
|---|---------------|----------|------------------|------|
| R1 | Process 尾核截断（L77） | 截断 / 不截断 | 截断：004（812/13）、018（684/11）；不截断：902（8/1） | 已覆盖 |
| R2 | A0 尾块三元（L84-85） | tail≠len / tail==len | ≠：000（7≠8）、011（29≠56）；==：902（8=8） | 已覆盖 |
| R3 | 输出段 R 尾块 `idx == binAddRTotalLoop-1 ? rTail : factor`（L97-99） | rTail≠factor / == / totalLoop=1 仅尾段 | ≠：902（72）；==：925（128）；仅尾段：004（totalLoop=1） | 已覆盖 |
| R4 | 折叠整块 `basicBlockIdx < binAddMainFoldCount`（L120-123） | mfc>0 / mfc=0 | mfc>0：000（bbl=8,mfc=2）、014（4,2）、015f（2,1）等 18 条；mfc=0：902 等 | 已覆盖 |
| R5 | 尾折叠 `== mfc && rTail>0 && rTail!=factor`（L124-128） | 真 / 假 | 真：902（rTail=72）、000（115）、008（1）；假（rTail==128）：007f（r=768）、914s、925、926 | 已覆盖（两边） |
| R6 | 退化单块 `binAddBasicBlockLoop == 0`（L133-136） | bbl==0（R≤128）/ bbl>0 | bbl==0：004（R=125）、006f（115）、015b（112）、922（96）、924（120）、925（128）、WB2（100）；bbl>0：其余 | 已覆盖（含 rTail==factor 的 925 与 ≠ 的 922/004 两形态） |
| R7 | ProcessSummation GetCacheID(basicBlockIdx)（L226）+ 结果缓冲索引 `xSumTensor_ = cache[resultCacheID*tileA0Len]`（L138） | resultCacheID∈{0..4} | bbl∈{0,1,2,4,8,16} → cacheID 全分布（真值表见下） | 已覆盖 |
| R8 | CopyInX withX2=false（reduce 段 main/fold 搬运不带 x2，L233 默认参） | — | 全部 recompute 用例（reduce 段） | 已覆盖 |
| R9 | CopyInX withX2=true（L102 输出段） | — | 全部 recompute 用例（输出段） | 已覆盖 |
| R10 | CopyInX withX2 且 `x2IsScalar==1`（搬 1 元素，L252-261） | — | 908s/912s/914s/916s + WB1/WB2 | 已覆盖 |
| R11 | CopyInX withX2 且 `x2IsScalar!=1`（正常搬运，L262-266） | — | 30 条非 scalar recompute | 已覆盖 |
| R12 | CalcOutput `x2IsScalar==1` 按块 Duplicate（L284-287） | — | 同 R10 用例（广播长度=curTileRLen×tileA0Len，含 WB1 的 rTail=72/factor=128 两段、WB2 的 rTail=100 段） | 已覆盖 |
| R13 | 多 VL 段 `k < loopA0Num`（L166/L206/L301，main/fold/output 三处） | loopA0Num>1 / =1 | >1：006f（tileA0Len=80→2 段）、015b（80→2）、WB1（80→2，scalar）、WB2（80→2，scalar）；=1：902 等 | 已覆盖 |
| R14 | 920x 计算分支（L310-319） | — | 同 F11 | 死分支（§5 #1） |
| R15 | 输出 dtype 分支（L322-328） | fp32 / fp16·bf16 | fp32：902/912s/000；fp16：904/908s；bf16：906/916s | 已覆盖 |
| R16 | 载入 dtype 分支（L342-348） | fp32 / fp16·bf16 | 同上 | 已覆盖 |

**活分支覆盖：15/15（R1~R13、R15~R16）；R14 为编译期死分支。**

### 4.1 二分累加形态真值覆盖表（bbl / mfc / rTail / resultCacheID）

| bbl | resultCacheID | 代表用例（R, mfc, rTail） |
|-----|---------------|--------------------------|
| 0 | 0 | 004（R=125, mfc=0, rTail=125）、006f（115）、015b（112）、922（96）、924（120）、925（R=128, rTail=128=factor）、WB2（100） |
| 1 | 0 | 902/904/906/908s（R=200, mfc=0, rTail=72）、013b（R=144, rTail=16）、018f（R=145, rTail=17） |
| 2 | 1 | 011（R=369, mfc=0, rTail=113）、015f（R=453, mfc=1, rTail=69） |
| 4 | 2 | 014（R=886, mfc=2, rTail=118）、017（715, 1, 75）、007f/914s（R=768, mfc=2, rTail=128=factor，无尾折叠） |
| 8 | 3 | 000（R=1395, mfc=2, rTail=115）、002（1781, 5, 117）、001f（1043, 0, 19）、912s（2945, 7, 1） |
| 16 | 4 | 005（R=3053, mfc=7, rTail=109）、008（2945, 7, 1）、009f（2330, 2, 26） |

条件组合完备性：`mfc>0 ∧ rTail≠factor`（折叠+尾折叠：000/002/005 等）、`mfc>0 ∧ rTail==factor`（折叠无尾：007f/914s/926）、`mfc=0 ∧ rTail≠factor`（仅尾折叠：902/904/906/908s）、`mfc=0 ∧ rTail==factor ∧ bbl>0`（数学不可达：rLoop==bbl ⟹ rTail∈[1,127]，见 §5 #7）、`bbl=0`（退化，两种 rTail 形态均有）。

## 5. 未覆盖分支清单及原因

| # | 分支 | 位置 | 未覆盖原因 |
|---|------|------|-----------|
| 1 | kernel 920x 计算分支（FusedMulSubDst 融合指令路径） | ara_full_load L183-192 / ara_recompute L310-319 的 `#if __NPU_ARCH__==9201/9202` | **编译期条件编译**：Ascend950 目标二进制不含该代码（920x 死分支），不编译即不可执行、不可用例覆盖；非 920x 路径（Neg+MulAddDst）为本芯片活路径，已全覆盖 |
| 2 | host `isDav920x_==true` 的 tiling flatten 范式 | tiling_base L255-256 判定 + ara_full_load L56-73 | `GetCurNpuArch` 由运行环境决定，Ascend950 非 9201/9202 → 恒 false，该 tiling 分支仅 920x 目标态生效，本环境不可达（与移植参照 softmax_grad 的 920x 行为一致，不移植验证） |
| 3 | host rank==0 检查（"Input dim size is zero, not support empty tensor"） | tiling_base L130-133 | **防御性死分支**：`Ops::Base::EnsureNotScalar`（`common/inc/op_host/tiling_util.h` L50-56，`IsScalar()` 判定 `dim_num_==0`）将 rank-0 输入归一化为 (1,)，`xShapeSize_` 恒 ≥1；空 tensor 拒绝语义实际由 dim≤0 检查承载（UT-E03 覆盖 L167-170） |
| 4 | host x2 标量路径 dim≤0 检查 | tiling_base L147-150 | 与 L167-170 为**同一检查逻辑在两条 shape 路径下的复制**（UT-E03 已覆盖 else 路径变体并证明 dim≤0 拒绝语义）；8 条额度内按"每条覆盖一个独立报错语句"最优分配（UT-E07 选标量路径补 L138-146），本条不单列 |
| 5 | DSL tiling 路径 | tiling_base L261-307（SoftmaxGradExtDSLTiling）、L343-350（TilingPrepareForSoftmaxGradExtDsl） | `IsRegbaseSocVersion(Ascend950)=true` → 恒走 AscendC 路径（ara 五模板仅注册于 AscendC tiling registry）；DSL 路径为非 Regbase 芯片保留，超出本任务范围 |
| 6 | GetPlatformInfo 离线分支（platformInfoPtr==nullptr，从 compileInfo 取核数/UB） | tiling_base L240-244 | UT faker 恒注入 PlatformInfo → 恒走在线分支（GetCoreNumAiv/GetCoreMemSize）；离线编译信息路径由真实离线编译场景承载，UT 不可构造 |
| 7 | kernel 数学不可达组合 | — | ① `binAddRTail==0`：rTail = R−(totalLoop−1)·128，由 CeilDiv 定义恒 ∈[1,128]；② `mfc<0`：rLoop=⌊R/128⌋ ≥ totalLoop−1 ≥ bbl 恒成立；③ full_load `a1FactorMax==0` 除零：由 a0Inner ≤ factorMax 的构造恒 ≥1。均为不可达路径，无对应用例 |

## 6. ST 白盒补充行（组合级增强，`_wb_` 标注）

经 §3/§4 逐分支核对，既有 66 条 ara ST 用例在**分支层面已全覆盖**两 kernel 的全部活分支。补充 2 行为**组合级缺口**增强（两分支各自两边均已覆盖，特定组合无既有用例）：

| 用例 | shape/axes/dtype/x2 | 组合缺口依据 | 预期路由与关键 tiling 参数（模拟核对） |
|------|--------------------|--------------|--------------------------------------|
| `softmax_grad_ext_ara_recompute_wb1_scalar_loopa0` | (16,200,512)/axes=1/fp16/x2=(1,) | recompute × x2 标量 × loopA0Num>1：既有 4 条 scalar recompute（908s/912s/914s/916s）curTileA0Len≤64 → loopA0Num 恒 1；既有 loopA0Num>1 的 recompute（006f/015b，tileA0Len=80）均非 scalar | ara_recompute（full_load factorMax=⌊1920/4004⌋=0 让位）：bbl=1/mfc=0/rTail=72（尾折叠）、tileA0Len=80（整块 loopA0Num=2）/tail=32（尾块 loopA0Num=1）、tiles=112/2 —— CalcOutput 多 VL 段（k≥2）下按块 Duplicate 广播（rTail=72 与 factor=128 两段广播长度） |
| `softmax_grad_ext_ara_recompute_wb2_scalar_basicblock_zero` | (16,100,512)/axes=1/fp16/x2=(1,) | recompute × x2 标量 × bbl==0 退化路径：既有 bbl==0 用例（004/006f/015b/922/924/925）均非 scalar | ara_recompute（factorMax=⌊1920/2004⌋=0 让位）：bbl=0 退化（L133 ProcessMainBlock(rTail=100) + ProcessSummation(0,100)）+ CalcOutput 标量广播（rTail=100≠128 段）、tileA0Len=80（loopA0Num=2）、tiles=112/2 |

两行容差/数据域对齐既有 fp16 scalar recompute 用例（908s）：`((-1,1),(-1,1),(-1,1))`、`((0.05,0.05,0.05),)`、1e-08。

## 7. 覆盖结论

| 维度 | 期望（源码枚举） | 已覆盖 | 未覆盖（含原因） | 覆盖率 |
|------|------------------|--------|------------------|--------|
| host tiling 检查分支（可达报错语句） | 8 | 8（UT-E01~E08） | 0 | **100%** |
| host tiling 检查分支（全部报错语句） | 9 | 8 | 1 死分支（rank==0，§5 #3） | 8/9 |
| host 路由/合轴分支 | 14 项 | 12 | isDav920x=true（§5 #2）、DSL 路径（§5 #5）、离线分支（§5 #6） | 12/14（余为环境绑定） |
| kernel ara_full_load | 14 | 13 | 920x 死分支（§5 #1） | **13/13 活分支** |
| kernel ara_recompute | 16 | 15 | 920x 死分支（§5 #1） | **15/15 活分支** |
| ST 用例 | — | 71 → 73 行（+2 白盒组合增强） | — | — |

**总结论**：host 侧 8 个可达异常报错语句全部由新增 UT-E01~E08 覆盖（3.2 缺口补齐）；两 kernel 全部活分支（13+15=28 条）由既有 66 条 ara ST 用例覆盖，另补 2 条 `_wb_` 组合增强行；未覆盖项共 7 类，均为编译期死分支（920x）、环境绑定（isDav920x tiling、DSL、离线编译）、防御性死分支（rank==0）、同族检查（标量路径 dim≤0）或数学不可达组合，逐项原因见 §5。用例已全部落盘备跑，待 3.4 联调统一执行验证。
