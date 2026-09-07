# BlockLSTM 算子代码解读（对照公式，从 Tiling 到 Kernel）

> 解读对象：`/home/t00951754/ops-nn/rnn/block_lstm`
> 目标平台：Ascend 950PR/950DT（dav_3510 / arch35，regbase 路线），MIX_AIC_1_2（1 Cube + 2 Vector）
> 本文所有 `file:line` 引用均相对算子根目录。

---

## 1. 算子语义与数学公式

### 1.1 功能

统一实现 TF `BlockLSTM`(V1) 与 `BlockLSTMV2`(V2) 的**前向**计算：在 T 个时间步上递推 LSTM 的细胞状态 `cs` 与隐状态 `h`，同时输出每个时间步的四个门（i/f/ci/o）、co 与 h，共 **7 个输出**，shape 均为 `[T, B, H]`（README.md:16-66）。

### 1.2 数学公式（README.md:21-63）

门控预激活（`w` 为融合权重 `[I+H, 4H]`，行 `[0,I)` 是输入权重 `W_x`，行 `[I,I+H)` 是隐藏权重 `W_hh`）：

```
gates = x_t · W_x + h_{t-1} · W_hh + b          # [B, 4H]

i    = σ(gates_i)
f    = σ(gates_f + forget_bias)
ci   = tanh(gates_c)                              # 候选状态 g
o    = σ(gates_o)

cs   = f ⊙ cs_prev + i ⊙ ci                      # 细胞状态更新
cs   = min(max(cs, -cell_clip), cell_clip)        # 仅 cell_clip > 0 时

co   = tanh(cs)
h    = o ⊙ co                                     # 隐状态
```

窥孔连接（`use_peephole=true`，README.md:57-63）：

```
i = σ(gates_i + wci ⊙ cs_prev)
f = σ(gates_f + forget_bias + wcf ⊙ cs_prev)
o = σ(gates_o + wco ⊙ cs)                         # 注意：用的是【新】cs
```

`gate_order` 属性（V1/V2 的唯一本质差别，是 `w`/`b` 中 4H 列块的物理排布）：

| gate_order | 对应 TF 算子 | w/b 的 4 个列块顺序 | forget_bias 默认 | cell_clip 默认 |
|---|---|---|---|---|
| `"icfo"` | BlockLSTM (V1) | i, **c**, f, o | 1.0 | 3.0 |
| `"ifco"` | BlockLSTMV2 (V2) | i, **f**, c, o | 0.0 | 0.0 |

`seq_len_max ∈ [0, T]`：时间步 `t >= seq_len_max` 的输出全部置零（TF 掩码契约）。

### 1.3 接口（op_graph/block_lstm_proto.h:9-30 / op_host/block_lstm_def.cpp:54-108）

| 类别 | 名称 | shape | 说明 |
|---|---|---|---|
| 输入 | `seq_len_max` | 标量 int64 | 实际序列长度上限 |
| 输入 | `x` | `[T,B,I]` | 输入序列 |
| 输入 | `cs_prev` / `h_prev` | `[B,H]` | 初始状态 |
| 输入 | `w` | `[I+H, 4H]` | 融合权重（TF 布局） |
| 输入 | `wci/wcf/wco` | `[H]` | 窥孔权重（不用时传全零） |
| 输入 | `b` | `[4H]` | 偏置 |
| 属性 | `forget_bias/cell_clip/use_peephole/gate_order` | - | 见上表 |
| 输出 | `i, cs, f, o, ci, co, h` | `[T,B,H]` ×7 | 逐时间步输出 |

dtype：全部 fp32 或全部 fp16（dtype 一致性由 tiling 强制校验）。

### 1.4 公式 → 计算分相（kernel 四阶段，block_lstm.cpp:4-8）

LSTM 递推的串行依赖只在 `h_{t-1} → h_t` 上；`x` 侧投影对全部 T 步时间无关。因此拆成：

```
Phase 0   对齐重排：x/w/b → 零填充的 workspace 副本（任意 I/H 的形状归一化）
Phase A   输入投影（时间无关，一次性批量 GEMM）：
            igates[t,r,g] = x[t,r,:] · w[0:I, g·H:(g+1)·H] + b[g·H:(g+1)·H]
Phase B   T 步递推（持久 kernel，单次 launch）：
            每步 t: hgates_g = h_{t-1} · w[I:I+H, g·H:(g+1)·H]        ← Cube GEMM
                    gates_g  = igates_g + hgates_g                    ← 向量 Add
                    元素级 LSTM 单元公式（§6）                          ← 向量链
Phase C   把 7 个 WS 平面 scatter 到 TF 输出布局，并按 seq_len_max 掩码
```

这是整个实现的核心分解：**串行递归（Phase B）与时间无关投影（Phase A）分离**，Phase A 做成一个普通批量 GEMM，Phase B 做成一个"W_hh 常驻 L1、c/h 常驻 UB、单次启动"的持久循环。

---

## 2. 文件地图

```
block_lstm/
├── README.md                              算子说明（公式/参数/约束）——语义真值源
├── CMakeLists.txt                         工程挂载（aclnn_exclude：无 aclnn 直调入口）
├── op_graph/block_lstm_proto.h            GE 原型注册（REG_OP，GEIR 图模式用）
├── op_host/                               ★ Host 侧（g++ 编译）
│   ├── block_lstm_def.cpp                 OpDef 注册 + InferShape/InferDataType
│   ├── block_lstm_infershape.cpp          IMPL_OP_INFERSHAPE（另一注册通路）
│   ├── block_lstm_tiling.h                TilingData + 片上容量 + fwd::Layout/SlabLayout
│   ├── block_lstm_tiling.cpp              TilingFunc（tiling 决策总入口）
│   ├── proj_budget.h                      Phase A/B 片上预算与 tiling picker
│   └── config/ascend950/block_lstm_binary.json  二进制构建管线的 dtype 变体清单
├── op_kernel/arch35/                      ★ Kernel 侧（bisheng 编译）
│   ├── block_lstm.cpp                     入口 + Phase 0（PadInputsToWs）+ Phase C（ScatterPlanes）
│   └── block_lstm_impl.h                  全部实现：ch::/odda::/vh::/sh::/fwd::/proj:: 六个命名空间
├── framework/block_lstm_tf_plugin.cpp     TF→CANN 插件（V1/V2 → gate_order 映射）
├── examples/test_geir_block_lstm.cpp      GEIR 图模式调用示例
└── tests/ut/                              tiling UT + kernel UT（含 CPU golden）
```

---

## 3. Host 侧逐文件解读（Tiling）

### 3.1 op_graph/block_lstm_proto.h —— GE 原型注册

`REG_OP(BlockLstm)`（block_lstm_proto.h:9-30）：声明 9 输入 / 7 输出 / 4 属性的 GE 算子原型，供 GEIR 建图与 FE 加载。属性默认值 `forget_bias=0.0, cell_clip=0.0, use_peephole=false, gate_order="ifco"`（V2 默认）。

### 3.2 op_host/block_lstm_def.cpp —— OpDef 与 InferShape

- 新式 `OpDef` 注册（block_lstm_def.cpp:54-111）：`seq_len_max` 限定 INT64；其余输入/输出限定 `{DT_FLOAT, DT_FLOAT16}`、ND 格式；`AICore().AddConfig("ascend950", ...)` 且开启动态 shape/rank 支持（104-107 行）。
- `InferShape4BlockLstmDef`（21-39 行）：7 个输出统一推导为 `[T, B, H]`——T/B 取自 `x`（输入 1），H 取自 `cs_prev` 的 dim1（输入 2）；`InferDataType` 全部跟随 `x` 的 dtype。
- 头部注释（9-10 行）固化 V1/V2 语义：`icfo→V1（forget_bias 默认1.0, cell_clip 默认3.0）`，`ifco→V2（0.0/0.0）`。注意：**默认值的差异由框架/前端负责**，本算子 tiling 只原样读取属性值。

### 3.3 op_host/block_lstm_infershape.cpp —— InferShape 实现

与 def.cpp 中完全相同的两个函数，通过 `IMPL_OP_INFERSHAPE(BlockLstm)`（41 行）注册到 op_impl_registry——这是 GEIR/GE FE 加载路径收集 InferShape 的通道。两处保持一致（构建系统会把本文件收进 proto .so）。

### 3.4 op_host/block_lstm_tiling.h —— TilingData、片上预算与布局

该文件由三个历史头文件合并而成，是 **host 与 kernel 共享的唯一布局真值源**（"host 必须算出与 kernel 相同的布局，在 launch 之前拒绝放不下的 shape，而不是让 kernel 在片上静默溢出"）。

#### (a) `ch::` 命名空间 —— 片上容量与纯标量布局算术（12-104 行）

```
CUBE_BLOCK = 16      // fractal 的 M 边（元素数，与 dtype 无关）
C0_BYTES   = 32      // fractal 的 K 边按字节固定 32B → C0 元素数 = 32/sizeof(T)
CAP_L1  = 512KB      CAP_L0A = 64KB      CAP_L0B = 64KB
CAP_L0C = 256KB      CAP_BT  = 4KB       CAP_UB  = 248KB（每 AIV）
```

- `CH_BOTH` 宏（44-48 行）：bisheng 对 `.asc` 编译两遍（设备遍定义 `__CCE_AICORE__`，host 遍不定义），一个定义同时服务两遍（设备遍加 `__aicore__`）。**本文件不得引入任何 AscendC 依赖**，否则 g++ 编译的 op_host 无法包含（21-28 行的纪律说明）。
- `Bump`（85-101 行）：bump allocator，每次分配按 32B 对齐。存在理由：运行时 shape 下偏移必须计算，"少算一个 plane 的偏移会静默别名两个 buffer"——bump 分配让这种错误**不可表示**；其高水位 `cur` 直接就是容量检查需要的值。
- `C0<T>()`（70-71 行）：fractal 宽度随 dtype 变化的唯一落点（fp32=8 元素，fp16=16 元素）。

#### (b) `fwd::PickRowsPerBlock`（132-144 行）—— 批量行分区

选 `mBlk`（每 cluster 拥有的 batch 行数）：取 B 的**最大因子**使 cluster 数 `B/mBlk ≤ MAX_CLUSTERS(32)` 且每 AIV 至少 2 行。**必须整除 B**：SplitM 的 srcStride 要求全块一致，不允许有毛边尾块（166-171 行注释）。这是整个并行化的根基——**批量行是唯一合法的分区轴**（递推按行独立：`h_t[b]` 只依赖 `h_{t-1}[b]`），任何其它分区都需要按时间步的跨 block barrier。

#### (c) `fwd::Layout`（150-241 行）—— 常驻递归（v1.0）的片上布局

kernel 两侧（AIC/AIV）从同一组标量各自构造此对象，从而**不交换任何地址就达成一致**。关键量：

- `m = mBlk`（本 cluster 行数），`k = n = padH`（每 gate 的 GEMM 是 `[m,H] × [H,H]`）；
- `kTot`：fp16 时为 `2*H`（split-A 双捕获，见 §7.2），fp32 为 `H`；
- `rowsMax = CeilDiv(m,2)`（SPLIT=1，M 拆给两个 AIV）；
- `plane = rowsMax * padH`（每 AIV 的 UB 平面大小）；
- L1：共享 A tile（h_{t-1}，offset 0）+ 4 个 gate 的 `W_hh^T` B tile（常驻整个序列，202-205 行）；
- L0C：4 个独立 fp32 累加 tile（一个 `[m,4H]` 大 tile 会依赖 L0C 内部分块，4 个同形 tile 与调用约定一致，210-213 行）；
- UB：4 个 drain 目的平面 `cub[]` + gi/gf/gg/go/cc/hh/co/t1-t4 共 15 个 fp32 平面 + msk + tBuf（T 型 cast 暂存，**独立槽位**：Cast 不能在同一字节上跨元素宽度就地做）+ 3 个窥孔平面。

#### (d) `fwd::SlabLayout`（256-323 行）—— v1.1 slab 递归布局（大 H/B 用）

把"整驻留"改为分块流式：A 是 `[m, kTile]` 的 K 块（每轮换入），B 是 4 个 `[kTile, hSlab]` 暂存槽，UB 平面全部按 slab 尺寸（`slab = rowsMax * hSlab`）。分工声明（243-255 行）：**hh 全宽**（反馈 A tile 需要 K=整 H），**cc 列可分**（c_t[:,j] 只依赖 gates[:,j]，列独立）；v1.2 起 c/h 的跨步携带走 GM 的 WS 平面，不再放大 UB。

#### (e) `BlockLstmTilingData`（333-395 行）—— tiling 传参结构

- 基本量：`batch/inputSize/hiddenSize`（真实 I/H）、`padI/padH`（C0 对齐后）、`isFp16`、`timeStep/seqLenMax`；
- 分区：`rowsPerBlock(mBlk)`、`blockDim = B/mBlk`；
- v1.0 常驻参数：`tChunk/kChunk`（Phase A 时间块/K 块）；
- V1+V2 统一属性：`forgetBias/cellClip/usePeephole/gateOrder(0=IFCO,1=ICFO)`；
- workspace 偏移（**字节，u64**——v1.2 修复 u32 在 H=16384 处 4.29GB 回绕，362-366 行）：`offPadX/offPadW/offPadB/offIgates/offHAll/offCAll/offStore/offCo`，一律按 padded 宽度计（`4*padH` 行距），GM 输出仍用真实 H；
- v1.1 wave 字段：`tiledA/mWaveA/kTileA/nTileA`（Phase A 波次）、`xDirect/wDirect/bDirect`（对齐直读免 restage）、`tiledB/rowChunkB/hSlabB/kTileB`（Phase B 分块/slab）。
- `offIgates` **恒为 fp32 区域**（两种 dtype 都是）——fp16 往返会让近对消点携带 6% 误差（tiling.cpp:318-323 行实测），与 bidirection_lstm 的约定一致。

### 3.5 op_host/proj_budget.h —— 片上预算 picker（tiling 与 UT 共用）

四个函数，全部只依赖 `block_lstm_tiling.h` 的纯 C++（g++ 可编译），保证 **tiling 决策与 kernel 布局读同一份公式**（"两份容量公式漂移 = 一次静默片上溢出，而溢出没有任何报错"）：

| 函数 | 行号 | 作用 | 关键约束 |
|---|---|---|---|
| `PickProjTiling` | 39-104 | v1.0 Phase A 常驻 tiling：最大 `tChunk`（整除 T）+ 最大 `kChunk`（整除 padI 且 B tile 放进 L0B） | A tile `[m,padI]` 全 K 驻留 L1；tChunk 必须整除 T（A tile 行序 (r,t)，非整块会在行间留洞） |
| `RecurrenceFits` | 108-120 | v1.0 Phase B 是否放得下：**直接构造 `fwd::Layout` 读其 `l1Bytes/ubBytes` 等**，不做二次推导 | 4 个 `[H,H]` gate tile 驻留 L1 → `4H²·esz ≤ L1`（fp32 H≤128 量级的由来） |
| `PickProjWave` | 139-211 | v1.1 Phase A 波次 picker：`mWave × kTile × nTile`（M 波 × K 流 × N slab）独立装箱 | 实测 envelope：L0B 减半（ZN 镜像需要余量）、`mWave ≤ 128`、`nTile ≤ 64` 等（151-190 行注释） |
| `PickRecurWave` | 237-325 | v1.1 Phase B 分块/slab picker：**代价导向搜索**（`CeilDiv(mBlk,mC)·CeilDiv(padH,hs)·CeilDiv(padH,kt)` 最小 = 握手轮次最少；旧"首个可行解"在 H=16K 给出 2 万轮 Mmad、20 分钟级 kernel） | `hSlab ≤ 128`（SplitB 已验证 N 列表 16/32/48/64/128）、kt 跳过黑名单 {64,96}、hs 跳过 96 |

### 3.6 op_host/block_lstm_tiling.cpp —— TilingFunc（tiling.cpp:23-383）

执行序（每步失败即 `BLSTM_REFUSE` 带名拒绝）：

1. **取 shape**（26-48 行）：`x→T,B,I`，`cs_prev→H`；`w` 必须严格等于 `[I+H, 4H]`。
2. **v1.2 输入 schema 校验**（50-139 行）：dtype 一致性（所有 fp 操作数与 x 同 dtype；seq_len_max 必须 INT64）、格式（只接受稠密连续 ND/NCHW/NHWC/...——TF/ATC 的格式标注只是轴命名，存储是连续的；真 NZ/ZN 分形存储仍拒绝）、逐输入 rank/维度（h_prev=[B,H]、wci/wcf/wco=[H]、b=[4H]）、7 个输出必须 `[T,B,H]`。
3. **属性解析**（141-163 行）：forget_bias/cell_clip/use_peephole 原样读取；`gate_order` 只接受 `icfo/ICFO→1`、`ifco/IFCO→0`。
4. **seq_len_max**（165-175 行）：优先从 host 可见的输入 tensor 读 int64 值，并校验 `0 ≤ slm ≤ T`。（kernel 侧还会再从 GM 读一次并回退到 tiling 值，见 §5.1——两种喂入路径各有覆盖不到的场景。）
5. **dtype 尺寸与 padding**（177-197 行）：`c0 = 32/dtypeSize`；`padI = CeilAlign(I,c0)`、`padH = CeilAlign(H,c0)`。TF 接受任意 I/H，但片上 NZ tile 与 UB 跨距拷贝都要求 C0 倍数（**THE TAIL CONTRACT**，见 §5.2）——host 一次性 pad 模型常量（权重零填充），输出侧再切回真实 H。K 尾是"免费"的（Mmad 精确执行 mp.k），M 尾在 kernel 内处理。
6. **不设 tiling key**（199-208 行）：实测二进制构建管线用同一个 fp16 wrapper 编译所有 dtype 变体，dtype 相关 key 会盖错符号；dtype 走 `TilingData::isFp16`，由入口运行时分派模板实例。
7. **mBlk 分区**（210-213 行）：`PickRowsPerBlock(B, 32)`，必须整除 B。
8. **v1.1 wave tiling 偏好序**（214-270 行）：
   - 先试 v1.0 常驻路径（`RecurrenceFits && PickProjTiling`）——历史语料全部走它；
   - 不行则 `PickProjWave`（Phase A 波次）+ `PickRecurWave`（Phase B 分块）；Phase B 只要常驻放得下仍优先常驻（`tiledB=0`）；`kTileA` 下限 128；
   - v1.1 的 "NS-INTERACTION/WAVE GUARD" 已删除（264-269 行）：其拒绝过的 shape 在真正的 bug（scatter 的 UB 越界、u32 workspace 包络）修复后全部复验通过。
9. **direct 快路径标志**（298-305 行）：`padI==I → xDirect`（x 免 restage，B=16384/T=4/I=2048 时省 512MB 拷贝）；`padI==I && padH==H → wDirect`；`padH==H → bDirect`。
10. **workspace 布局**（329-345 行，全 u64 字节偏移，按 padded 宽度）：
    ```
    offPadX   [T, B, padI]           x 零填充副本（A-tile 源）
    offPadW   [padI+padH, 4·padH]    w 行列都 pad（条件分配：wDirect 时跳过，H=16384 省 4.3GB）
    offPadB   [4·padH]               b 每 gate 行 pad（bDirect 跳过）
    offIgates [T, B, 4·padH]         恒 fp32
    offHAll   [T+1, B, padH]         h 历史：slot 0 = h_prev（fp16 split-A 的 lo 捕获源）
    offCAll   [T+1, B, padH]         c 历史：slot 0 = cs_prev
    offStore  [T, B, 4·padH]         激活后的 i/f/ci/g/o（kernel 内固定 i,f,ci,o 顺序）
    offCo     [T+1, B, padH]         co（t+1 槽，奇 shape scatter 源）
    ```
    `[T+1]` 槽位设计的意义：slot 0 放初值、slot t+1 放 h_t/c_t，反向传播要的 4 个张量（y/h_prev/c_prev/c_cur）全是这两个平面的连续切片，免 stack/cat。
11. **launch 参数与守卫**（350-381 行）：`SetBlockDim(blockDim)`、`SetScheduleMode(1)`（AIC:AIV 批调度）、workspace = `sysWs + off`；最后把 workspace + 输入输出总量对 platform HBM 容量做守卫，超限在**这里**具名拒绝而不是留给分配失败。

### 3.7 op_host/config/ascend950/block_lstm_binary.json

二进制构建管线的清单：两个变体 `BlockLstm`(fp32) / `BlockLstm_fp16`(fp16)，逐输入/输出声明 dtype（shape 全 `-2` 动态）、format ND、attrs 默认值。配合 §3.6 第 6 条——运行时不设 tiling key，两侧都以 key 0 落/查符号 `base_0`，按构造保持一致。

### 3.8 CMakeLists.txt

根 CMakeLists 只有一行 `add_modules_sources(... OPTYPE block_lstm ACLNNTYPE aclnn_exclude)`：挂载进模块构建，且**不生成 aclnn 直调入口**（调用方式只有 GEIR/GE 图模式 + TF parser 通路）。

---

## 4. Kernel 侧解读（一）：block_lstm.cpp —— 入口、Phase 0、Phase C

### 4.1 入口与运行时 dtype 分派（block_lstm.cpp:720-741）

```cpp
extern "C" __global__ __aicore__ void block_lstm(...) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);   // 1 AIC + 2 AIV
    ...
    if (tdp.isFp16 != 0)  block_lstm_impl<half>(...);    // 唯一 dtype 决策点
    else                  block_lstm_impl<float>(...);
}
```

单 TU 双 dtype 运行时分派（layer_norm_v3/dynamic_rnn 风格）。**不用 tiling key** 的原因见 §3.6-6。

### 4.2 block_lstm_impl\<T\> 主体（525-718 行）

1. **tiling/cluster 身份**（532-550 行）：`GetTilingDataWith_STRUCT` 取 tiling；AIV 的 `GetBlockIdx()/GetTaskRation()` 折算 cluster id（AIC 直接是 block id）；`blockBase = cluster*mBlk`，越界（多余核）直接返回。
2. **workspace 视图**（553-589 行）：按 tiling 偏移建全部 GlobalTensor（`igGM` 恒 float；其余 T 型）；构造三个布局对象：
   - `proj::Layout PL`（Phase A 常驻）、`fwd::Layout L`（Phase B 常驻）、`fwd::SlabLayout SL`（Phase B 分块，`tiledB` 时用 `rowChunkB/hSlabB/kTileB`，mAll=B 供全局寻址）。
3. **AIV 分支**（591-614 行）：Phase 0（除非三个 direct 标志全置位）→ `DataCacheCleanAndInvalid`（padX 落地）→ `SyncAll<true>`（grid 栅栏）→ `VecSignalCube/VecWaitCube`（把"padX/padW/padB 已就绪"通知 cube）。
4. **AIC 分支**（615-661 行）：`CubeWaitVec/CubeSignalVec` 收 phase-0 轮 → 按直读标志选源（`xSrc/wSrc/bSrc` = 用户 tensor 或 padded 副本）→ **Phase A**：`!tiledA ? CubeProject : CubeProjectWaves` + `CubeBoundary` → **Phase B 的 W_hh 源**：`wDirect` 时直接用用户 `w + I*4H`（此时 padH==H，行距 4H 即 4·padH），否则用 `padW + padI*4H*esz` → **Phase B**：`!tiledB ? CubeLoop : CubeLoopSlab` → **`SyncAll<true>`**（必须从 cube 侧也到达：已退出的 AIC 不算"到达"，否则 AIV 的栅栏提前放行、scatter 读到半落的 WS 行——656-660 行实测记录）。
5. **AIV 后半**（662-716 行）：
   - **seq_len_max 运行时读取**（675-683 行）：优先从 GM 输入 tensor 标量读 + clamp 到 `[0,T]`；越界（GEIR 下 Const 是 host placement，GM 读到垃圾）则回退 tiling 值。优先级：真实 GM 值（动态喂入）> tiling 值（host-Const 喂入）。
   - **Phase A 向量半**：`VectorProject / VectorProjectWaves` + `VectorBoundary`；
   - **Phase B 向量半**：`VectorLoop / VectorLoopSlab`（stripe 按实际模式取 `SL.m` 或 `L.m`）；
   - `SyncAll<true>` 后 **Phase C**：`ScatterPlanes`（workerId = cluster*2+subBlockIdx，共 blockDim*2 个 worker）。

### 4.3 Phase 0：PadInputsToWs（92-283 行）

把 x/w/b 重排进零填充 workspace（语义见 §3.6-10 的布局）。要点：

- **x**（118-161 行）：本 cluster 的 batch 条带 × 全部 t，按 subcore 奇偶分摊 t（`for t = sub; t < T; t += 2`）。行对齐（`I*esz % 32 == 0`）走 `DataCopyPad` 直拷 + 标量补零尾；奇 I 走 `odda::ReadRowUnaligned`（§5.3）。
- **w**（163-249 行，仅 cluster 0 且 `!wDirect`）：
  - **行映射**：真实 Wx 行 r(<I) → padW 行 r；真实 Whh 行（= 原行 I+q）→ padW 行 `padI+q`。K 轴在 I→padI 处有行间隙，平移拷贝会错位 Whh 并留下未写的间隙行；
  - **per-gate 列重排**（`padH > H` 时，197-219 行）：cube 按"每 gate 一个 `[g·padH,(g+1)·padH)` 的 padded 列块"读 padW，而原始 w 行是 4 段 H 连排（无间隙）——平拷会让 gate1..3 全部错位（实测 gate3 整段落进零尾、投影贡献恰为 0）。标量重排进另一段不相交 staging 后再整行写出；
  - 两个零填间隙：行 `[I,padI)` 与尾行 `[padI+H, padI+padH)`。
- **b**（250-281 行，sub==1 且 `!bDirect`）：逐 gate 经 `ReadRowUnaligned` 读 `[H]`、补零到 `[padH]`、整行写出。每 gate 紧凑两行 staging（旧方案缓冲整个 `[4H]` 在 padH=5464 时写越 256KB 物理 UB——实测记录）。

### 4.4 Phase C：ScatterPlanes（298-520 行）

7 个 TF 输出 `[T,B,H]`，源是 4 个 store gate 列片 + hAll/cAll/coAll 的 `[1..T]` 槽。

- **staging 位置**（313-321 行）：放 UB 基址 offset 0（v1.2 实测：旧位置在常驻 Layout 的 t1 处，H>5461 时写端越过 256KB 物理 UB——精确测得 H=5456 通过 / H=5504 陷阱）。
- **对齐 H 快路径**：
  - `seqLenMax >= T`（330-401 行）：按 worker 分片行区间、整平面 chunked 拷贝（chunk 行数被钳制使 stage ≤ ~160KB）。gate 列片复用 `fwd::LoadGatePlane` 的跨距读（自写 `blockCount>1` 的跨距 DataCopy 在 B≥1024 实测陷阱 core 37）。cs/h/co 是 `[T*B,padH]` 连续平面，注意读源偏移 `+L.mAll`（跳过 slot 0）。
  - `slm < T`（402-456 行）：逐行循环，`t >= seqLenMax` 的行 7 个平面全写零（TF 掩码契约）。
- **奇 H**（459-519 行）：全局 32B 段 scatter。每个输出张量按全局 32 字节段划分，段 k 唯一属主 `k % workers`，属主从对齐 WS 平面标量汇聚该段字节（一段至多跨 2 行），一次对齐 burst 写出；死步（`t ≥ seqLenMax`）写零。所有权全局不交叠，每次写都合法。

---

## 5. Kernel 侧解读（二）：block_lstm_impl.h —— 六个命名空间

impl.h 由 6 个历史头文件合并（cube_helper / vec_helper / sync_helper / fwd_loop_impl / proj_impl + odd-shape 方案），3332 行。**无 TPipe、无 `Matmul<>`、无 REGIST_MATMUL_OBJ**：buffer 用 `(TPosition, offset, size)` 直接命名，同步全部是显式类型化硬件事件——"没有什么是隐式的，没有东西会被静默丢失"。

### 5.1 文件头：THE TAIL CONTRACT（impl.h:39-57）

实测固化的尾块契约，是理解"为什么 host 要 pad"的钥匙：

| 轴 | 约束 | 处理方式 |
|---|---|---|
| M（batch） | **任意**（含奇数与 1） | kernel 内两处修正：`DrainStripe` 用 `CeilDiv(m,2)` 分半（硬件实际行为）；`MmadM` 把 m=1 抬到 2（m=1 时 Mmad 静默返回垃圾，510-526 行实测） |
| K（=I+H） | **任意** | `mp.k` 被硬件精确执行，pad 通道不贡献（496-507 行双側投毒实测）——K 尾零填充纪律因此**不需要** |
| I、H 各自 | **必须 C0 倍数** | 两个独立硬件原因：(a) x/h 由不同核写入同一 L1 NZ tile 的不相交列块，边界必须落在块边；(b) epilogue 的跨距 UB 拷贝行距以 32B 块计。二者都是模型常量 → host pad（最多浪费 15 列，一次性），输出侧切回真实 H |

另有三条"测量事实"（31-37 行）：cube 每操作数只有一种原生布局（**L0A=NZ、L0B=ZN、L0C=NZ**，16 组组合实测唯一胜者）→ `SplitA` 是直拷、`SplitB` 必须转置，这个不对称**不许"清理统一"**；C0 随 dtype（32B 固定 → 16×16 只是 fp16 事实，fp32 是 16×8）。

### 5.2 `ch::` —— Cube 数据通路（60-794 行）

| 组件 | 行号 | 解读 |
|---|---|---|
| `StepDims` | 81-110 | 单步 GEMM 形状一次推导；`rowsMax/plane` 是 Fixpipe 分半后**单 AIV 的分配上界** |
| `PassSlots/MakePassSlots` | 148-194 | L0 乒乓槽（NSLOT=2）。⚠ 元素数 vs 字节两套单位显式分离（LocalTensor 的 offset 是字节、size 是元素——搞混时 slot-1 地址差 sizeof(T)，且不是处处失败） |
| `FitsPass/Fits` | 218-282 | host-only 容量报告（设备遍 string literal 不能编译）。指出**单 tile L0B 装整个 [K,N] 才是 H 上限的真身**：I=H 时 H≤64（LSTM 4 gate）——动态 shape 不解锁真实模型，N/K tiling 才解锁（这就是 v1.1 wave 的动机） |
| `NzLayout` | 297-315 | CuTe 风格 NZ 寻址 `(m,k) → (k/c0)·rowsAligned·c0 + m·c0 + (k%c0)`；`rowsAligned` 独立于 `rows` 是为了区分"紧凑 tile"与"大 tile 的列块切片"——`Nd2NzParams` 表达不了的外层跨距 |
| `CopyInNd2Nz` | 323-338 | GM ND `[rows,cols]` → L1 NZ；`dstNzC0Stride=CeilAlign(parentRows,16)` 让列块写进"更大父 tile 的切片" |
| `CopyInFlat` | 342-352 | 平拷 GM→L1（bias 行用） |
| `SplitA` | 360-370 | L1(NZ)→L0A(NZ) **直拷**（两側同布局） |
| `SplitB` | 395-426 | L1(NZ)→L0B(ZN) **必须转置**。fp32 与 fp16 是**两条不同指令**：硬件转置粒度恒 16×16 元素，fp32 一个 repeat 吃两个源 fractal，所需 pair 间隔 `kFrac`，只有 `LoadData2dTransposeParamsV2` 的 `srcFracGap` 能表达（V1 构造器硬编码 0 会抓相邻对）；fp16 用 `LoadData2DParams` 转置。两分支**不许统一**（fp32 形式跑 fp16 实测 bad=512/1024）。gap 公式 `srcFracGap=kFrac-1 / dstFracGap=nRep-1` 最初都被写死成"恰好对的常数"，在第二、第三个 shape 才分离出来 |
| `SplitBFromNK` | 463-473 | 第三角：L1 已是 `[n,k]` 的 NZ 像 → L0B 当 B[K=k,N=n] 用，**不转置**（参数同 SplitA）。⚠ 不存在 `SplitAFromKM`：转置写 L0A 编译运行都不报错但 L0A **不变**（乘出的是上次 launch 的残留）——探针四臂共享状态时全部"通过"，换每臂独立操作数后两臂变红 |
| `LoadBiasToBT/BtElems` | 479-493 | L1→BT：bias 表硬件把一行广播到全部 M 行（替代"UB 里按行复制 bias"整块代码） |
| `MmadBias/MmadPlain/MmadAccum` | 534-607 | 三兄弟只差两个布尔：`cmatrixInitVal`(是否用乘积播种 L0C) 与 bias 表源。`MmadM(m)` m=1 抬 2；`mp.n = CeilAlign(n, CUBE_BLOCK)`（**16 元素**，不是 32 字节——旧代码用错单位，N=16 时 Mmad 写 32 列进 16 列 tile，drain 全错址）。三者选错不是编译错：静默只留最后一个 k 块 / 每 k 块加一次 bias |
| `DrainToUB` | 644-691 | L0C→UB（T 型目的）。⚠ **quant 与 dualDst（M 拆双目的）互斥**（工具链断言）。fp32：走 dualDstCtl=0b01 硬件 M 拆分；fp16：需 quantPre=F322F16 → 禁 dualDst → cube 发**两次**单目的 Fixpipe，各指向所属 subcore 的 VECOUT（目的偏移为 0：各 subcore 的 VECOUT 是**独立物理 buffer**，只有 L0C 源前进 half 行） |
| `DrainToF32` | 698-723 | 主循环专用：fp32 目的、不量化、硬件 M 拆分恒合法（向量链恒 fp32，§7.1）。⚠ `subBlockId` 两分支都必须初始化——splitM 分支曾留着栈上垃圾，wave 投影的 AIV1 半平面整体错一格（gate g 的行写成 g+1 的数据，确定性 1e-7 精确错位） |
| `RowStripe/DrainStripe` | 746-792 | Fixpipe M 拆分的**硬件真实分法**：每 AIV `CeilDiv(m,2)` 行、AIV k 从 `k·CeilDiv(m,2)` 起。⚠ 我们曾发版 m/2 分法：m=65 时 AIV1 整体差一行、m=1 时两核都拿到 0 行（kernel 什么都没算）；偶 m 全对所以语料看不见。`!splitM` 时 subcore1 count=0 但**必须继续参与每个握手轮**（V2C 是 barrier，缺一个 set 对端死等）。反馈写回必须用**同一个 stripe**（L1 无写仲裁，唯一安全是地址按构造不交叠） |

### 5.3 `odda::` —— 奇数 shape 的 GM 访问（798-989 行）

MTE 实测规则：burst 拷贝的 **GM 起址必须 32B 对齐**（长度可字节粒度）。奇 H/奇 I 的行基址 `r·H·esz` 不满足 → 逐行 DataCopyPad 直接 AICORE_EXCEPTION。两类修复，全部纯 MTE+向量（对齐 shape 一律早退，快路径零开销）：

- `ReadRowUnaligned`（852-895 行）：对齐块读 `[start&~31, end|31]`（邻行字节在同一张量分配内、按张量自身边界钳制），再按元素对齐偏移**标量**滑动（`dst[i] = stage[shiftE+i]`）。标量的原因：未对齐 src 基址的向量 Add 陷阱 AIV；非 32B 倍数元素数的 UB→UB DataCopy 静默坏数据（实测只有 shiftE==0 的行错、标量滑过的行精确）。
- `ScatterPlaneOdd`（917-987 行）：输出侧 32B 段 scatter（Phase C 奇 H 路径的原型）：段跨至多 2 行，标量汇聚 + 一次对齐 burst。

### 5.4 `vh::` —— 向量侧：激活与 LSTM 单元（公式核心落点，1002-1363 行）

#### SigmoidVec（1037-1049 行）

```cpp
Muls(t1, dst, -1.0);  [fp16: Maxs(t1,t1,-11)]  // exp 溢出钳制
Exp(t1, t1);  Adds(t1, t1, 1.0);
Duplicate(t2, 1.0);  Div(dst, t2, t1);          // σ(x) = 1/(1+e^{-x})
```

用 Div 而非 Reciprocal（`vrec` 是 ~4e-3 快速近似）；与 AscendC::Sigmoid 自身实现同式，golden 比对测的才是设备 ULP。

⚠ **链式向量操作间无 `PipeBarrier<PIPE_V>`——这是 950PR-only 且实测过的**（1011-1032 行）：同 pipe 的 V 写读 RAW（Muls→Exp→Adds→Div），在 A2/A3 是真竞争（REP=1 100% 失败），在 950PR REP=1..32 全绿（bad=0，maxerr~1.5e-07）= 硬件互锁证据。**本头文件因此不可向后移植**。

#### TanhVec（1076-1112 行）——分段 tanh

- 近零段（|x|<0.55）：奇多项式 `tanh(x) ≈ x + x³·P(x²)`（P 为 devkit 自己的 minimax 系数 0.0157296831/-0.0523029624/0.133152977/-0.333327681）。**结果 ~ x·(1+O(x²))，相对精度在零点存活**。
- 远零段：`(e^{2x}-1)/(e^{2x}+1)`，该段答案不近零、无对消（fp32 上限钳 20，fp16 钳 11）。
- `Select` 按 |x|<0.55 掩码拼接。

为什么必须分段（1052-1075 行的教训）：
- 朴素公式在 x→0 时分子对消，|x|≲6e-8 时 `e^{2x}` 舍入到 1.0f，tanh **硬零**——对双精度 oracle 实测 **1.67e7 ULP**；
- `AscendC::Tanh` **不是逃生门**：devkit 默认 `TanhAlgo::INTRINSIC` 恰是那个坏公式，正确的 `SUBSECTION_COMPENSATION` 要传没人会猜的模板参；
- 单个无分支有理式不可行：tanh 奇阶衰减，x² 的有理式只能偶阶——拟合 [0,9] 随次数**变差**（P3/Q3 405 ULP → P5/Q5 3.2e7）。分段是必需品，不是优化。实测 2 ULP。

#### GatherPlane（1129-1140 行）

从行主序 `[rows, 4H]` tile 跨距抽取第 k 个 gate 的 `[rows,H]` 平面（drain 是 ROW_MAJOR、gate 在行内交织）。`gates` 次跨距拷贝代替逐行窄拷贝；换 NZ 布局并不省（累加器 fp32 C0=8 与操作数 C0 不同，反馈重分块从 4 次变 8 次正好吃掉节省）。

#### LstmGates / LstmGatesFull（1158-1267 行）——**公式 1:1 落点**

基础版（PyTorch 序 i,f,g,o）：

```cpp
SigmoidVec(gi);  SigmoidVec(gf);  TanhVec(gg);  SigmoidVec(go);   // i, f, g=tanh(ci), o
Mul(t1, gi, gg);        // i·ci
Mul(cc, gf, cc);        // f·cs_prev
Add(cc, cc, t1);        // cs = f⊙cs_prev + i⊙ci
TanhVec(co, cc);        // co = tanh(cs)
Mul(hh, go, co);        // h = o⊙co
```

`cc` 原地更新、全程不出 UB（循环携带）；`co` 平面存活出函数（TF 第 7 输出，反向传播否则每步重算一次完整 TanhVec）。`co == hh` 合法（h 最后写）。

统一版 `LstmGatesFull`（1198-1267 行）在相同骨架上加入三个属性，**与 README 公式逐步对应**：

| 代码 | 公式 |
|---|---|
| `Adds(gf, gf, forgetBias)` | `f = σ(gates_f + forget_bias)` |
| per-row `Mul/Add: gi += wci·cc; gf += wcf·cc`（cc 此刻仍是 cs_prev） | `i = σ(gates_i + wci⊙cs_prev)`、`f = σ(gates_f + wcf⊙cs_prev)` |
| `SigmoidVec(gi/gf)`、`TanhVec(gg)`、`SigmoidVec(go)` 之前完成上述加法 | 激活次序正确（先窥孔后激活） |
| `Mul(t1,gi,gg); Mul(cc,gf,cc); Add(cc,cc,t1)` | `cs = f⊙cs_prev + i⊙ci` |
| `Mins(cc,cellClip); Muls(t1,cc,-1); Mins(t1,cellClip); Muls(cc,t1,-1)` | `cs = clamp(cs, ±cell_clip)`（无 MinMax 复合时的三次翻转实现） |
| per-row `go += wco·cc`（**此刻 cc 已是新 cs**） | `o = σ(gates_o + wco⊙cs)` —— 用新 cs |
| `SigmoidVec(go); TanhVec(co,cc); Mul(hh,go,co)` | `o`、`co=tanh(cs)`、`h=o⊙co` |

⚠ 窥孔权重是 `[nRow]` 向量、gate 是 `[rows,nRow]` 平面：`AscendC::Mul` 纯逐元素**无广播**——整段平 Mul 会越界读 wci（B=241 实测 AIC_ERROR）且行 r 用了行 0 的权重。**必须逐行乘**。

#### FeedbackToL1（1345-1361 行）

UB→L1 反馈（h_t 写回 A tile 的 NZ 列块）：不用 `DataCopy(l1,ub,Nd2NzParams)`（它经 TransND2NZ 建紧凑 tile，列块跨距不可表达，且断言 TPipe 非空）——用平拷 overload，布局自己声明：逐列块 `blockCount=stripe.count, blockLen=1(=c0 元素=32B)`。⚠ `srcCols` 必须是 C0 倍数（`srcStride` 以 32B 块计，非倍数不可表达，且**每行**都错而不是只错尾块——行 0 对、后面全烂正是参数混用的签名）。⚠ 直达硬件路径依赖 `-D__MIX_CORE_AIC_RATION__=2` 等宏（1300-1317 行）：丢了宏同一行源码静默变成 GM 往返 + 跨核 RPC。

### 5.5 `sh::` —— 同步协议（1365-1501 行）

两类次序，不分家（协议的两端必须贴在一起读）：

- **核内**（1431-1459 行）：typed HardEvent 的 Set+Wait 全停对——`WaitMte2ToMte1 / WaitMte1ToM / WaitMToFix / WaitFixToM / WaitVToMte3 / WaitMte1ToFix / WaitMToMte1 / WaitMte1ToMte2`。后两个是 wave 循环必需：L0B/L1 复用时 M/MTE1 的读必须先于下一次 MTE1/MTE2 写。
- **跨核**（1464-1499 行）：
  - `FLAG_C2V=8`：cube 在 **FIX pipe** 上升旗（drain 已落 UB），两 AIV 等；
  - `FLAG_V2C=9`：AIV 在 **MTE3 pipe** 上升旗（h_t 已落 L1 / WS），cube 在 M pipe 等 + 全屏障。⚠ **这是 barrier 不是计数信号量**（实测一格一构建，因为死锁无法自报）："仅 AIV0 set / cube 等 1 次 → 死锁；两 AIV set / cube 等 1 次 → 通过（正确形态）；两 AIV set / cube 等 2 次 → 死锁"。计数规则不跨方向通用。
  - 循环中这对旗**一旗两用**：既是"h_t 已落"，也阻止 cube 的 t+1 步 drain 覆盖 AIV 还在读的 UB tile（WAR）。
  - `SetScheduleMode`（1387-1421 行）：op 框架侧已由 tiling 设置（§3.6-11）；raw launch 的 `__schedmode__` 属性存在但 toolkit 无他人使用、语义未行使——本仓不设，依据是 BlockLstmV2 探针 360 次零挂的实测边界。

### 5.6 `fwd::` —— Phase B：T 步递推（1580-2795 行）

#### 设计论证（1503-1574 行的"为什么"）

- **为什么持久 kernel**：实测同 profile（T=32 B=64 I=128 H=128）里反向（更算量）单 launch 176.7µs，正向每步一 launch 共 64 次约 248µs——唯一结构差别是持久性。于是 W_hh^T 全程驻 L1、c/h 驻 UB、h_t 经 L0C→UB→L1 反馈**不回 GM**，2T 次 launch 变 1 次。
- **为什么按批量行分区**：递推按行独立 ⇒ 不需要任何跨 block barrier；任何别的分区都需要**每时间步**一次 grid barrier（`SyncAll` 实测 ~0.30µs 真栅栏）。
- **为什么按 gate 切 N**：GEMM 是 `[B,H]×[H,4H]`，fp32 下 L0B 装不下 `[H,4H]`（H=128 时 256KB>64KB），天然 tile = 一个 gate（N=H）：4 个独立 `[m,H]` 积各进各的 L0C、drain 到各自 UB 平面；A 对 4 gate 共享 → **SplitA 每步只发一次**（比反向的 K 切分便宜），且正好交出向量 epilogue 想要的布局。
- **B 操作数是转置的 W_hh**：`B[k][n] = W_hh[g·H+n][k]`（w 的列块 g 经 `SplitB` 转置进 L0B）⇒ `c[m,n] = Σ_k h[m,k]·W_hh[k, g·H+n]`，即 `(h·W_hh)[:, g列块]`，与 §1.2 公式 `h_{t-1}·W_hh` 一致。
- 握手（AIV 先行）：`AIV: feed h_{t-1}→L1 → VecSignalCube → VecWaitCube → 读 4 gate 平面`；`AIC: CubeWaitVec → SplitA×1 + SplitB/Mmad×4 → drain×4 → CubeSignalVec`。

#### CubeLoop（常驻版，1655-1717 行）

```
W_hh^T 4 个 gate tile → L1（一次性，整个序列驻留）
for s in 0..T-1:
    CubeWaitVec                        # h_{t-1} 已落 L1，且 AIV 已读完上轮 drain
    [fp32: SplitA 提到 gate 循环外]    # fp16 的 hi SplitA 必须在 gate 循环内（见 §7.2）
    for g in 0..3:
        SplitB(b2, b1[g])              # W_hh^T 列块 g → L0B
        WaitMte1ToM; MmadPlain(c[g], a2, b2, m, H, H)
        PipeBarrier                    # 下一 gate 复用 L0B，MTE1 不得越过本 Mmad 的读
    WaitMToFix
    for g: DrainToF32(cub[g], c[g], m, H, SPLIT)   # M 拆双 AIV
    PipeBarrier; CubeSignalVec         # 4 个 gate 全落才放行
```

#### VectorLoop（常驻版，1730-2081 行）

- **buffer**：gi/gf/gg/go/cc/hh/co/t1-t4/msk 全 fp32 平面 + T 型 `tBufT`（GM↔fp32 链边界，逐次串行复用）+ `a1`（L1 A tile 视图）+ 窥孔平面。
- **零行核也要跑完每一轮**（1779-1785 行）：V2C 是 barrier，缺 set 对端死等。
- **种子**（1787-1966 行）：h_prev/cs_prev 逐行真实长度入 UB（奇 H 走 ReadRowUnaligned；fp16 经 tBufT Cast），pad 列预置零并永远保持零（权重的 pad 列也是零 → pad 通道的 gate 值是 σ(0)=0.5 但永远碰不到真实通道：所有平面操作逐元素、反馈 Mmad 的 pad 列乘零权重）。写 hAll/cAll 的 slot 0；fp16 做 split-A 双捕获反馈（§7.2）。
- **主循环**（1969-2080 行）每步：
  1. `VecSignalCube → VecWaitCube`（本步 A 已反馈、drain 已落）；
  2. 读 4 个 drain 平面 u0..u3 + igates 的 4 个平面——**gateOrder 在此决定物理平面到逻辑门的映射**（1983-1999 行）：
     - `ICFO(V1)`：u1→gg、u2→gf；igates 平面 0/1/2/3 → t1(i)/t3(c)/t2(f)/t4(o)；
     - `IFCO(V2)`：u1→gf、u2→gg；平面 0/1/2/3 → t1(i)/t2(f)/t3(c)/t4(o)；
  3. `Add(gi,gi,t1)` 等 4 次 —— **公式 `gates = x·W_x + h·W_hh + b` 的合成点**（Phase A 已含 b）；
  4. `LstmGatesFull(...)` —— §5.4 的元素级公式（含 peephole/forget_bias/cell_clip）；
  5. 存 hAll/cAll 的 slot t+1、store 的 4 个 gate 平面（**kernel 内固定 i,f,ci,o 顺序**，与 gateOrder 无关）、coAll slot t+1（`wantCo`）；
  6. `FeedbackToL1(h_t)`（fp16 双捕获）→ 下一轮。
- 注释 2034-2045 行解释 `co` 为何走 WS 而非直写 GM：奇 shape scatter 需要"一切 scatter 源都在 WS"，单一代码路径简化存储次序。

#### CubeLoopSlab / VectorLoopSlab（2104-2793 行，v1.1/v1.2 大 shape 路径）

结构：`for ck(row chunks) { for t { for ns(N slabs) { for kb(K blocks) { A块+B块×4 → Mmad×4 } drain×4 } } }`。

v1.2 的两个关键改动（相对 v1.1 注释里描述的形态）：
- **A 源从 L1 反馈改为 GM**（2108-2118 行）：AIV 反正会把 h_t 存进 hAll WS（slot t），V2C 旗走 MTE3（在该存储之后有序）→ cube 直接 `CopyInNd2Nz` 读 hAll 的 `[m, k]` K 切片。**删掉了 `[m,H]` L1 反馈墙**（H=16K fp32 时单 tile 1MB），一个循环服务所有 H，握手计数逐字节不变。
- **c 携带走 cAll WS**（2486-2508 行）：每 (t,ns) 轮从 cAll 的槽 t 重载本 slab 窗口（fp16 经 tBufT 展宽）——多 slab 的 UB cc 数组（随 rowsMax·H 增长）被删，H~2K 的墙移除。

其余要点（每条都有实测编号）：
- 尾块钳制 `mChunk`（2139-2156 行）：mBlk 不必被 chunk 整除（picker 减半：241→120+120+1）；单行尾块借一行（1 行 Nd2Nz fractal 拷贝未验证为合法配置，实测真权重下 gate 为垃圾）。
- `SplitA/SplitA/Mmad 三处必须同一 m`（2205-2214 行）：mismatch 时 fractal 跨距错位，mmad 吃到新鲜/陈旧混合。
- B 块基址必须带 `k0`、`parentRows = k`（实际块宽，绝不能给 kTile：SplitB 的 gap 数学按 `CeilAlign(k,16)` 的 pitch 推导，更高父 tile 会让第一个之后的源 fractal 全错位——实测 kTile=128 超过 padI=32 时 gate 列 8+ 全错、0-7 精确）。
- 信号记账（2461-2469 行）：每 chunk `steps·nSlabs` 次 wait（入口 1 + 轮前奏 n-1），AIV 恰好同数（种子 1 + 每轮 1 但 chunk 最后一轮不发）；尾轮旗留给下一 chunk 的种子释放，且退出时不得残留 set（污染下一 launch 的 wave 冷启动）。**轮 0 无前奏 wait**：它的 WAR 由 chunk 入口 wait 覆盖，加前奏会循环死等（实测每个 tiledB launch 都挂在 chunk0 round0）。
- 全局行寻址用 `mAll`（2472-2475 行）：用 `L.m` 在 B=8192/chunk=128 时读写错 64 倍远的行，越界 GM 流量把 kernel 挂 20+ 分钟。
- 向量侧每轮：重载 c-slab → 读 4 drain slab → igates 本 slab 的 4 个列片（一次跨距 2D 拷贝/gate，代替逐行——B=16384 曾 21 分钟超时）→ 非末轮提前 `VecSignalCube`（WAR 释放）→ 窥孔本 slab 装载 → `Add` 合成 → `LstmGatesFull`（**hh 槽与 co 槽必须是不同平面**：共享平面会让 coAll 发货 `o·tanh(c)`——实测 cs 精确 2e-8 而 co 差 ~0.5·tanh(c)）→ h/c/store/co 全部**列窗写出**（连续写会在 hSlab<hid 时把 slab 行 r 抹到 GM 行 r·hSlab/hid——实测 H=64/hs=32 时 cs 98% 错含 NaN；整 slab 用跨距拷贝、尾 slab 逐行字节粒度）。

### 5.7 `proj::` —— Phase A：输入投影（2839-3330 行）

目标公式：`igates[t,r,g] = x[t,r,:]·w[0:I, g·H:(g+1)H] + b[g]`（本 cluster 的行）。

- **同样按批量行分区**（2820-2825 行）：投影本无时间依赖、按 T·B 分区更"显然"，但那会把 Phase B 的输入放进别的 cluster 的笔下——单 launch 无 grid barrier 的设计就不成立了。
- **bias 走 BT**（2830-2832 行）：硬件广播一行到全部 M 行，"UB 里按 M 复制 bias"的整块代码被**删除**而不是翻译。
- **K 分块**（2834-2835 行）：`[I,4H]` 的 B tile 在 I=256/H=128 时 128KB > L0B 64KB；`kChunk | padI` 精确整除（毛边 K 尾需要第二套寻址路径，直接用整除消掉它）。

#### CubeProject（常驻版，2889-2966 行）

- A tile **行序 (r,t)**：行号 = `r·tChunk + t`（2826-2828 行）——让每行在 igates 的落点成等跨距，且 Fixpipe 的 M 拆分与递归的行拆分对齐。每 batch row 一次 `CopyInNd2Nz`（该行 tChunk 个时间步在 L1 NZ 行 r·tChunk 处连续）；⚠ NZ 行偏移以元素计（一行 = c0 元素），把行数当元素偏移用会每行叠到前 1/c0 槽位上、错 O(1)（2915-2919 行）。
- 每 gate：bias 行进 BT（`MmadBias` 播种 L0C）→ K 块循环 `MmadAccum` 累加 → `DrainToF32` → `CubeSignalVec`。首个 drain 不等（还没有轮可等），此后每个 drain 前都 `CubeWaitVec`（V2C 同时是 UB tile 的 WAR 屏障）。
- `SplitA` 恒用 `L.m`（父 tile 的行距属于 L1 分配，不是本 chunk 的活行数——给小 m 会静默按错跨距读，2937-2941 行）。

#### VectorProject（2970-3009 行）

每轮 `VecWaitCube` → 把 drain 平面按行 scatter 到 `igates[t,r,g·H..]`（行号反解 r/t，L0C 填充行跳过）→ `VecSignalCube`；结尾 **producer 侧** `DataCacheCleanAndInvalid(igGM)`——Phase B 的行拆分不是 Phase A 的 M 拆分，AIV 会读别的核产的行；实测 consumer 侧清更糟。

#### CubeBoundary / VectorBoundary（3014-3025 行）

一整轮空握手，当 AIV↔AIV 栅栏用：两个 subcore 没有直接握手，只能**穿过 cube** 同步。必要因为 Phase A 按 (r,t) 拆 M、Phase B 按 r 拆，mBlk==1 时两者不同。

#### Wave 版（WaveLayout 3056-3100 / CubeProjectWaves 3103-3254 / VectorProjectWaves 3258-3328）

循环形状（3055 行注释）：`for t { for r0(步进 mWaveA) { for ns(nTileA 列) { for g { for kb(kTileA) { A块载入+SplitA一次; B块载入+SplitB; MmadBias/Accum } } drain; 信号 } } } }`——L0C 同时持有 4 gate 槽 `[m,nTile]`，A 块每 (ns,kb) 载入一次、4 gate 复用（v1.0 的经济性保留）。

实测钉死的细节：
- **v1.0 投影协议**（3159-3164 行）：gate 循环在外、每 gate 自己 kb 累加完立刻 drain 进**唯一共享** C tile/VECOUT 平面。批量 drain 形态（4 tile 攒齐一起 drain）曾把每个 gate 都发货成 gate3 的积、4-tile 形态把 n≥16 的两半洗乱。
- 冷启动卫生（3134-3141 行）：跨核旗**跨 launch 存活**——上一 launch 残留的 V2C 会让本次首个 `CubeWaitVec` 立即放行。开跑前发一轮空握手把旗态清已知。（AIC 无向量 pipe，不能 Duplicate 清 L1。）
- VectorProjectWaves 的**前奏信号**（3270-3273 行）配平账本：末轮不发 + cube 冷启动多等一次。
- 每 kb 边界的保守 `PipeBarrier`（BISECT-E，3166-3171 行）：padI≥4096 时 wave 路径非确定性坏数据，M/MTE1/MTE2 排序洞嫌疑未钉死前全部加栅。
- K 尾读 `kRd = CeilAlign(k, c0)`、Mmad 仍给精确 k（3180-3183 行）：A 的 pad 通道被 Mmad 的精确 k 掩掉，但 CopyIn 不越界读 GM。
- 尾 ns 的 drain 落点按**实际 n**  packed（`dstStride=n`），向量侧读源 pitch 也必须用 n 而非 nTile（3306-3311 行实测：H=1025/nTile=64 时恰好每个 gate 的最后一实列出垃圾）。

---

## 6. 公式 ↔ 代码总对照表

| 公式项 | 代码落点 |
|---|---|
| `gates = x·W_x + b` | proj::CubeProject/CubeProjectWaves（MmadBias：b 走 BT 硬件广播）+ VectorProject/Waves（scatter 到 offIgates，恒 fp32） |
| `+ h_{t-1}·W_hh` | fwd::CubeLoop/CubeLoopSlab：`SplitA(h_{t-1})` + `SplitB(W_hh 列块 g)` + `MmadPlain` → `DrainToF32(cub[g])` |
| 两半相加 | fwd::VectorLoop 2002-2005 行 `Add(gi,gi,t1)` ×4（物理平面→逻辑门的映射由 gateOrder 分支 1983-1999 行决定） |
| `i=σ(·)`、`o=σ(·)` | vh::SigmoidVec（`1/(1+e^{-x})`，Div 不用 Reciprocal） |
| `f=σ(·+forget_bias)` | LstmGatesFull 1217-1220 行 `Adds(gf,gf,forgetBias)` 后 SigmoidVec |
| `ci=tanh(gates_c)` | LstmGatesFull 1241 行 `TanhVec(gg,gg,...)`（分段 minimax tanh） |
| `cs=f⊙cs_prev+i⊙ci` | LstmGatesFull 1242-1244 行 `Mul/Mul/Add`（cc 原地携带） |
| `clamp(±cell_clip)` | LstmGatesFull 1246-1255 行 `Mins/Muls(-1)/Mins/Muls(-1)` 三翻 |
| `co=tanh(cs)` | LstmGatesFull 1265 行 `TanhVec(co,cc,...)`（独立平面，存 offCo） |
| `h=o⊙co` | LstmGatesFull 1266 行 `Mul(hh,go,co)` |
| 窥孔 i/f（用 cs_prev） | LstmGatesFull 1221-1237 行（激活**之前**、cc 尚为 cs_prev；逐行 Mul——向量 Mul 无广播） |
| 窥孔 o（用**新** cs） | LstmGatesFull 1256-1262 行（clamp 之后、SigmoidVec(go) 之前） |
| gate_order 语义 | tiling.cpp:153-162 解析 → TilingData.gateOrder → VectorLoop/Slab 的平面映射分支（w/b 的列块物理顺序即 gate_order） |
| `t ≥ seq_len_max` 输出置零 | ScatterPlanes（对齐：421/432/441/450 行 Duplicate(0)；奇 H：505 行 `live ? src : 0`） |
| 7 输出 `[T,B,H]` | Phase C：store(4 gate，kernel 内序 i,f,ci,o) + cAll/hAll/coAll 的 slot t+1 → oI/oCs/oF/oO/oCi/oCo/oH |
| fp16 入口分派 | block_lstm.cpp:732-740 `tdp.isFp16 ? impl<half> : impl<float>` |

---

## 7. 精度设计（本算子的三条主线）

### 7.1 向量链恒 fp32

L0C 本来就按 fp32 累加；`DrainToF32` 让主循环 drain **不量化**落地。gi/gf/gg/go/cc/hh/co 全 fp32 平面，GM/WS/L1 操作数保持 T 型，**每个 fp16 交叉都经独立 tBufT 平面显式 Cast——绝不就地**（Cast 不能在同一字节上跨元素宽度：fp16 的写会砸坏还在被读的 fp32 数据）。igates 工作区对两种 dtype 都恒 fp32（fp16 往返在近对消点实测 6% 误差、118× 于远端 fp32 累加三方）。对齐输出用 `CAST_RINT`（round-to-nearest-even）。

### 7.2 fp16 split-A 双捕获（反馈 GEMM 的 fp32 级精度）

fp16 反馈 `h @ W_hh^T` 若用单次 fp16 捕获，每步携带 2^-11 相对误差，在近对消的 cs 点爆放大（实测 mare 479-2159 vs fp32 golden）。方案：

```
hi = fp16(h)            # RINT 捕获
lo = h - hi             # 残差，再捕获为 fp16
A tile K 扩为 2H：列块 [0, H/c0) 放 hi，[H/c0, 2H/c0) 放 lo
cube: MmadPlain(hi) + MmadAccum(lo) 进同一 L0C   → fp32 级求和
```

落点：`fwd::Layout.kTot = 2H`（fp16）；VectorLoop 种子与每步反馈的两次 `FeedbackToL1`（1946-1959、2063-2075 行）；CubeLoop 里 hi 的 `SplitA` **必须在 gate 循环内**（lo 的 SplitA 把 LO 留在 a2，提出循环会让 gate1..3 只吃到残差——实测 gate0 精确、gate1-3 塌掉，1673-1676 行）。

### 7.3 激活函数的正确性选型

- Sigmoid：Div 式（非 Reciprocal 近似）；
- Tanh：分段（近零奇多项式 + 远零 exp 式 + Select 拼接），**不信任 `AscendC::Tanh` 默认实现**（其默认 INTRINSIC 恰是近零灾难公式）；fp16 的 exp 输入钳 ±11（溢出界 ~11.09）。

---

## 8. 同步协议速查

| 阶段 | AIV（×2） | AIC | 语义 |
|---|---|---|---|
| Phase 0 | PadInputsToWs → CacheClean → SyncAll → `VecSignalCube` → `VecWaitCube` | `CubeWaitVec` → `CubeSignalVec` | padX/padW/padB 全局落地（w/b 由 cluster0 的两个 subcore 分摊） |
| Phase A | `VecWaitCube` → scatter igates → `VecSignalCube`（每 gate 一轮；wave 版首尾有冷启动/账本配平轮） | Mmad+Drain 每 gate → `CubeSignalVec`（首轮 drain 前不 wait） | drain 平面 WAR + 数据就绪 |
| A/B 边界 | `VectorBoundary`（signal→wait） | `CubeBoundary`（wait→signal） | 借 cube 做两 subcore 间的 AIV↔AIV 栅栏（Phase A 按 (r,t) 拆 M、Phase B 按 r 拆，mBlk=1 时不一致） |
| Phase B 每步 | seed: 反馈 h0→L1 → signal；每轮 signal→wait→读 drain | 每轮 `CubeWaitVec` → GEMM×4 → drain×4 → `CubeSignalVec` | h_t 数据就绪 + drain 平面 WAR 一旗两用 |
| Phase B slab 版 | 每 (t,ns) 轮：非末轮读后即 signal（WAR 提前释放）；末 slab 存完 hAll 才 signal；chunk 尾轮不发 | chunk 入口 wait ×1 + 每轮前奏 wait（轮 0 除外） | 账本：每 chunk `steps·nSlabs` 次 wait = AIV 的种子 + 每轮 signal（尾轮除外） |
| Phase C 前 | `SyncAll<true>` | **同样 `SyncAll<true>`**（cube 也必须到达：已退出的 AIC 不算到达） | 全栅栏：7 平面 scatter 前所有 WS 必须落地 |

跨核旗：C2V=8（FIX pipe 升）、V2C=9（MTE3 pipe 升 = 排序在其后的 UB→GM/L1 存储之后）；V2C 是 barrier（两 AIV set、cube 消费一次），count==0 的 subcore 也必须搭每一轮。

---

## 9. 测试与调用生态

- **tiling UT**（tests/ut/op_host/test_block_lstm_tiling.cpp）：TilingContextFaker + 950 平台信息串（UB 256KB/L0C 256KB/CORE_NUM 32），直接调注册的 tiling 函数断言 GRAPH_SUCCESS；覆盖 dtype 变体、大 H/T、奇 I/H（pad 路径）、batch 1/64。
- **kernel UT**（tests/ut/op_kernel/test_block_lstm.cpp）：ICPU_RUN_KF 跑真入口 × 10 case（V1/V2 × fp32/fp16 × peephole × 奇 I/H × batch1），对**测试内 CPU golden**（`BlockLstmGolden` 164-223 行——公式直译，含 icfo 的 f/c 交换、peephole 新旧 cs 之别）逐元素比对（fp32 1e-4 / fp16 5e-3）。当前整体 `GTEST_SKIP`：ICPU 模拟器不支持 MIX 内核的 grid `wait_intra_block`（两代尝试的记录在 237-246 行）；真机覆盖由 TTK kernel + GEIR 套件（396 case，cross_check L0）与 GEIR example 承担。UT 内 `FillTiling` 是 TilingFunc 的一比一副本（pad/picker/offset），注释明确其"faithful replica"定位。
- **GEIR example**（examples/test_geir_block_lstm.cpp）：ge::Graph 建图 + `op::BlockLstm` 原型（op_graph/block_lstm_proto.h），Const（host placement）/Data 混合喂数，跑图后 dump 输出。
- **TF plugin**（framework/block_lstm_tf_plugin.cpp）：`tf.raw_ops.BlockLSTM/V2` → CANN `BlockLstm`；**V1/V2 的判别 = 源算子有没有 forget_bias 属性**（V2 无此属性），据此写 `gate_order=icfo/ifco`；AutoMappingByOpFn 按名映射其余属性；`ForceNdDescs` 把 TF 解析器留下的非 ND 存储格式描述强推回 ND（tiling 的稠密格式校验才放行）。

---

## 10. 工程经验摘录（对本仓其它 regbase 算子可复用的判断）

1. **布局真值单源**：host 拒绝一个 shape 所用的容量公式必须读 kernel 将构建的**同一个对象**（`RecurrenceFits 读 fwd::Layout`），任何"重新推导"都会漂移成静默片上溢出——那是最没有报错的一类失败。
2. **bump 分配器**：运行时 shape 下，让"两个 buffer 静默别名"在类型上不可表示；高水位即容量检查。
3. **单位写进名字**：`C0_BYTES`(字节) vs `C0<T>`(元素) vs `CUBE_BLOCK`(16 元素)；LocalTensor 的 offset 是字节、size 是元素——历史上的多处静默 bug 都是单位混淆，且往往不是处处失败。
4. **实测钉死的不许"顺手统一"**：SplitA 直拷/SplitB 转置的不对称；SplitB 的 fp32/fp16 两条指令；quant 与 dualDst 互斥；MmadM 的 m=1 抬 2；DrainStripe 的 CeilDiv 分半。每条都有"看起来更干净的重构正好翻车"的实测记录。
5. **探针方法论**：L0 跨 launch 存活 → 共享操作数的探针臂会互相"证明"正确，操作数必须每臂独立再生；pad 实验必须**双侧同时投毒**（单侧投毒的结论是空洞的）；tail 探针必须跑产品 shape（m=1 在 K=16/N=32 下测不出，在 K=96/N=256 下才现形）。
6. **持久化的收益边界**：去掉 launch 数不等于省时间，如果方案同时丢掉了机器（blockDim=1 的反向 666µs vs 268µs——1/36 的 cluster）；反之每步一 launch 的正向 64 次 248µs，单 launch 持久化后与其算量更大的反向同级。
7. **分区轴的选择由 barrier 经济学决定**：递推按行独立 ⇒ 批量行是唯一不需要跨 block 栅栏的轴；`SyncAll` 是真栅栏（~0.3µs），任何按时间的分区都要每步付一次。
8. **v1.0 → v1.1/v1.2 的解墙次序**：先找到真正的墙（L1 全 K 驻留 A tile、4·H² 的 B tile 驻留、15 个全宽 UB 平面、u32 偏移包络），再逐个改成流式/分块/u64，且**每改一处都用实测边界（H=5456 通过 / H=5504 陷阱这类）收口**，而不是"应该没事"。
9. **向后移植警告**：无 `PIPE_V` barrier 的向量链、`CopyUbufToCbuf` 直达路径、`CrossCoreSetFlag<0x2>` 形态都是 950PR/dav_3510 实测事实；A2/A3 或丢宏环境下同样源码会变成数据竞争、GM 往返 RPC 或不编译。

---

## 附录 A：一次 fp32 常驻路径 launch 的数据流总览

```
AIV×2 (每 cluster):  Phase0 x→padX (w/b 仅 cluster0)
        │  SyncAll + V2C/C2V 握手
AIC:     PhaseA  A[(r,t),I]×B[I,H]→L0C --BT(b)--> igates[t,r,g*H] (fp32 WS)
AIV×2:   scatter drain→igates; CacheClean; Boundary
─── 递推 t = 0 .. T-1 ───────────────────────────────────────────
AIV×2:   feedback h_{t-1}→L1 A-tile(fp32 一次/fp16 hi+lo 两次) → V2C
AIC:     SplitA ×1; per gate g: SplitB(W_hh 列块g)→MmadPlain→L0C[g]
         WaitMToFix; DrainToF32 ×4 (M 拆双 AIV) → C2V
AIV×2:   读 cub[0..3] + igates 4 平面 (gateOrder 映射)
         Add ×4 → LstmGatesFull (σ/tanh/clamp/peep) → hAll/cAll slot t+1,
         store 4 gate, coAll slot t+1 → feedback h_t → 下一轮
─── 全部步完成 ──────────────────────────────────────────────────
AIC+AIV: SyncAll<true>
AIV×2:   PhaseC scatter: WS 平面 → 7 个 GM 输出 [T,B,H], t≥slm 置零
```

## 附录 B：workspace 区域与消费者

| 区域 | 生产者 | 消费者 |
|---|---|---|
| padX / padW / padB | Phase 0 AIV（direct 标志置位时跳过/条件分配） | Phase A cube（A tile / B tile / BT 源） |
| igates（fp32） | Phase A AIV scatter | Phase B AIV（x 侧 gate 列片） |
| hAll [T+1] | Phase B AIV（slot 0 种子 + slot t+1） | Phase B cube（slab 模式的 A 源）、Phase C |
| cAll [T+1] | 同上 | Phase B AIV（slab 模式 c 携带）、Phase C |
| store [T,B,4·padH] | Phase B AIV（激活后 i,f,ci,o） | Phase C（4 个 gate 输出） |
| coAll [T+1] | Phase B AIV（wantCo） | Phase C（co 输出） |
