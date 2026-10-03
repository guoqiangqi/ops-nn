# 03 段2 Situ 激活 + 逐行动态量化实现过程（K3 移植）

源：`vllm-ascend/csrc/moe/dequant_situ_quant/op_kernel/dequant_situ_quant.h`
（`DequantSituQuantK3Kernel<bfloat16_t>`，tiling key `DSQ_BF16_DYNAMIC=40000`，1060 行文件中的
:721-1057 段）。
产出：`op_kernel/arch35/gmsq_dsq_kernel.h`（`GMSQ::GmsqSituQuantKernel`，BF16 单态）。

## 1. 激活公式（K3 BF16 场景的精确数学形式）

```
xf   = fp32(x)                                   # 整行 2H，CAST_NONE
# activate_left = true（业务契约）: gate = xf[:, :H], up = xf[:, H:2H]；false 时互换
t    = β · tanh(gate / β)                        # Muls(1/β) → Tanh → Muls(β)
s    = 1 / (1 + exp(-gate))                      # Muls(-1) → Exp → Adds(1) → Div(ones, ·)
situ = t · s
u'   = βl · tanh(up / βl)                        # linear_beta > 0 才启用
y    = situ · u'                                  # 写于原 gate 缓冲偏移
# 逐行量化：
absmax = max|y|；ys = absmax/127（≤0 时取 1.0）
y_int8 = RINT→ROUND→TRUNC 三跳 cast(y/ys)；ys 随行写出
```

即 `y = β·tanh(g/β)·σ(g) · βl·tanh(u/βl)`，β=4.0、βl=25.0、activate_left=true（Kimi K3 固定参数，
proto 注释 "Must be"）。**这就是用户要求的"swiglu → dequant_situ_quant BF16 场景"的激活替换本体**：
swiglu_v2 段1 的 `swish(first)·second`（cgmct `VFDoSwiglu`）不移植，本公式整体进段2。

## 2. 移植修改清单（逐项）

| # | 修改 | 原因 / 原行号 |
| --- | --- | --- |
| 1 | **Tanh 两处 out-of-place**：`Tanh(t1, t0, H)`（t0=先 `Muls(1/β)` 的源，t1=独立目的） | dav_3510 `tanh.h` 禁止 src/dst 重叠；原 :909（gate）、:930（up）均 `Tanh(x,x)`。`Muls/Exp/Adds/Div/Mul` 的 in-place 保留——cgmct 3510 专用代码 `VFDoSwiglu`（`#if __NPU_ARCH__==3510`）就是 `Muls(-1)→Exp→Adds(1)→Div` 全 in-place 链，有生产先例 |
| 2 | **tmpBuf 2H→4H float**，四段布局 t0[0:H] / t1[H:2H] / s2[2H:3H] / s3[3H:4H] | out-of-place Tanh 需要独立 dst；sigmoid 的原始 gate 备份（`Adds(s2, gate, 0)`）也要独立缓冲。业务 H=3072：4H=48KB，总 UB 占用 ~87KB << 256KB |
| 3 | **删 DynamicQuant 内冗余归约**：`:948` 的第二次 `WholeReduceMax(..., 64, ...)` 删除 | `ComputeReduceMax` 内部 `:994` 已做过同参数归约；且固定 mask=64 在 H<64 时会读脏数据（业务 H=3072 不触发，但删掉更干净） |
| 4 | **BF16 单态**：删除 `XType=int32_t` 分支（weightScale/activationScale/bias/groupIndex/`ProcessGroup` 专家路由） | 段2 输入是段1 的 gmmOut（已反量化 BF16），无专家路由（行号连续，`ProcessGroup(0, rowLen_)` 单组） |
| 5 | **Init 签名裁剪**：8 参 → 4 参 `(x=gmmOut, y, yScale, tilingData)` | 同上；tiling 指针类型换成本算子 `GroupedMatmulSituQuantTilingData*`（取 `.dsq` 子结构） |
| 6 | **AIC 防护上移**：类内不做 `ASCEND_IS_AIC` 判断，由调用方 `if ASCEND_IS_AIV` 包裹 | 原 K3 是独立 AIV kernel；现在是混合核函数体的一段，AIC 必须跳过（含 `InitBuffer`） |
| 7 | TPipe 复用 | 原版自建 pipe；本版接收入口栈上 `TPipe`（预处理用过并 `Reset()`），段2 `Init` 内重新 `InitBuffer`。模式参考 swiglu_v2（一个 pPipe_ 贯穿，段2 才 Init） |

保留不动（保真点）：三跳 cast 链及 `SetDeqScale((half)1.0f)` 时序（I32→F16 cast 前必须置 1）、
树形 absmax 归约（`Max` 的 `dstRepStride=0` 收拢 + 尾段 6 参 Max + `WholeReduceMax(ORDER_ONLY_VALUE)`）、
`V_S` 事件（`GetValue(0)` 前唯一同步点）、全零行 `scale=1.0` 保护、`scaleIdx=(H+3)/4` float 边界打包、
outQueue `H+32` 字节兜底、行级 `CopyIn→Compute→CopyOut` 串行与 `rowsPerCore` 均分。

## 3. UB 布局（业务 H=3072）

| 缓冲 | 大小 | 内容 |
| --- | --- | --- |
| xQueue_（VECIN, 深1） | 6144×2B = 12KB | 一行 BF16 gmmOut |
| dequantBuf_（VECCALC） | 6144×4B = 24KB | cast 后 fp32；[0:H]=gate 支路、[H:2H]=up 支路（最终 y 落在 up 区） |
| tmpBuf_（VECCALC） | 4×3072×4B = 48KB | t0/t1/s2/s3 四段（见上） |
| outQueue_（VECOUT, 深1） | 3072+32 B ≈ 3KB | [0:H] int8 y；[scaleIdx] float yScale |

合计 ~87KB；tiling 侧校验式 `2H·2 + 2H·4 + 4H·4 + H + 32 + 1024 ≤ UB`（04 号文档），950 256KB 下
N 上限 ~34000。

## 4. ComputeRow 移植后完整序列（与原 K3 逐算子对照）

```
Cast(xF32, xBf16, CAST_NONE, 2H)  PipeBarrier          ← 原 :882-883
Adds(s2, gate, 0.0f, H)           PipeBarrier          ← 原 :905（sigmoid 先备份原始 gate）
Muls(t0, gate, 1/β, H)            PipeBarrier          ← 原 :907
Tanh(t1, t0, H)                   PipeBarrier          ← 原 :909（改 out-of-place）
Muls(gate, t1, β, H)              PipeBarrier          ← 原 :911
Muls(s2, s2, -1.0f, H) / Exp(s2,s2) / Adds(s2,s2,1.0f) ← 原 :914-918（in-place，3510 有先例）
Duplicate(s3, 1.0f, H) / Div(t1, s3, s2, H)            ← 原 :920-922
Mul(gate, gate, t1, H)            PipeBarrier          ← 原 :924（situ_a）
Muls(t0, up, 1/βl) / Tanh(t1,t0) / Muls(up, t1, βl)    ← 原 :927-933（Tanh 改 out-of-place）
Mul(up, gate, up, H)              PipeBarrier          ← 原 :935（y 落 up 区）
DynamicQuant(up, tmpBuf)
  Abs → ComputeReduceMax(树形Max+尾段+WholeReduceMax)   ← 原 :944-946/:973-996
  V_S 事件 → scaleValue = temp[0]/127（≤0→1.0）         ← 原 :952-958
  Muls(up, up, 1/scale)                                ← 原 :959
  Duplicate(scaleLocal) → CastFloatToInt8(up, tmp, y)   ← 原 :962-970（三跳链 :998-1011 原样）
```

## 5. 与段1 的衔接（入口编排，`grouped_matmul_situ_quant.cpp`）

```cpp
KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
REGISTER_TILING_DEFAULT(GroupedMatmulSituQuantTilingData);
GET_TILING_DATA_WITH_STRUCT(GroupedMatmulSituQuantTilingData, tilingData, tiling);
GM_ADDR userWorkspace = GetUserWorkspace(workspace);      // 跳过 16MB 系统区
AscendC::TPipe pipe;
InvokeGmmSituQuantStage1<bfloat16_t>(..., userWorkspace, &tilingData, &pipe);  // 内含 SyncAll<false>+Reset
AscendC::SyncAll();                                        // 段1→段2 全核栅栏（swiglu_v2 :353 同款）
if ASCEND_IS_AIV {
    GMSQ::GmsqSituQuantKernel op(&pipe);
    op.Init(userWorkspace + tilingData.pre.gmmOutOffsetBytes, y, yScale, &tilingData);
    op.Process();
}
```

要点：
- **两次 SyncAll 语义不同**：第一次（段1 内）保证 AIV 预处理的 GM 写对 AIC Blaze kernel 可见；
  第二次保证全部 AIV epilogue 的 gmmOut 写对段2 整行归约可见。两次都是 AIC+AIV 全体到达。
- **AIC 在第二次 SyncAll 后自然退出**（函数体结束），不会进入段2。
- **usedCoreNum = min(totalM, aivNum)**：段2 行均分按 AIV 域 `GetBlockIdx()`；21504 行 / 64 AIV = 336 行/核。

## 6. 验证要点

1. 单测级：examples golden 中 Situ 部分用 `std::tanh/std::exp` float 模拟，y 容差 ±1（覆盖
   half/bf16 双重舍入 + rint 边界）；yScale 相对 1e-2。
2. 若 y 全 0 / yScale 全 1：查 gmmOut 是否全零（段1 问题）或 absmax 归约 mask（H%64 尾段路径）。
3. 若 AIC 上报非法指令：查段2 的 `if ASCEND_IS_AIV` 防护是否被误删（AIC 跑向量指令会 fault）。
4. Tanh 精度：tanh 换 out-of-place 不改数值（同一条向量指令，只是 dst 不同）；
   若 bit 级对 golden 有疑虑，对照 `swi_glu_quant_base.h:159-178` 的 arch35 三跳/tanh 基准。
