# dst_type_max=4 per-block 4/6 自适应量化 — 修改方案

> 算子：`quant/dynamic_mx_quant`（Ascend 950 / arch35）
> 日期：2026-06-18
> 状态：**代码已实现，待编译环境验证 5 个 MicroAPI 点**

---

## 1. 概述

为 `dynamic_mx_quant` 增加 **per-block 4/6 自适应量化**：当 `dst_type_max=4` 时，对每个 block 同时计算 `D=4` 与 `D=6` 两种量化，按量化误差方差 `var(x−dequant)` 选小者输出。

- **触发方式**：复用现有 `dst_type_max=4` 值（非新增 `scale_alg`），语义从"固定 D=4 量化"**重载**为"4/6 自适应触发器"
- **适用范围**：`scale_alg=2` + `FP4_E2M1` + `blocksize=32` 的**尾轴路径**（`tail_axis.h`）
- **非尾轴路径**：host 校验拦截 —— `dst_type_max=4` 仅允许**尾轴 + blocksize=32**，非尾轴输入直接报错（自适应 kernel 仅尾轴实现）

## 2. 算法

对每个 32 元素 block（`D6=6`, `D4=4`, `n=32`）：

```
1) M = max|x|                              （复用 ComputeMaxExpcuBLAS）
2) scale_6 = 2^floor(log2(M/6))
   scale_4 = 2^floor(log2(M/4))            （scale_4 ∈ {scale_6, 2·scale_6}）
3) 对 s ∈ {scale_6, scale_4}：
     q       = cast_fp4(x / s)
     dequant = q · s
     e       = x − dequant
     var_s   = (Σe²)/n − ((Σe)/n)²
4) s* = argmin(var_s)；输出 mxscale=s*(E8M0)、recipScale=1/s*
   最终 y 由 ComputeDataOptimize<roundMode> 用选定 recipScale 写出
```

**非退化证明**（纠正早期错误判断）：`D=4` 与 `D=6` 各有优势 ——
- `max|x|=5` 时：`scale_6=0.5`→M 饱和误差 **2.0**；`scale_4=1`→M 量化误差 **1.0**（D=4 更优，避免大值饱和）
- D=6 scale 小→小值精度高；D=4 scale 大→避免大值饱和
- per-block var 自适应捕捉此权衡，**非退化**

**输出自洽**：s_lo/s_hi 都是 2 的幂，存入 E8M0；反量化 `y·mxscale` 与所选 scale 一致，**无需额外标志位**，兼容标准 MX 格式。

## 3. 代码改动清单

| 文件 | 位置 | 改动 | 状态 |
|:---|:---|:---|:---|
| `op_host/arch35/dynamic_mx_quant_tiling_arch35.cpp` | L242,244 | dst_type_max 仅单独放行 4（合法集 `{0,4}∪[6,12]`，其余 (0,6) 仍拒） | ✅ |
| 同上 | BaseCalc 后新增 | `dst_type_max=4` 必须尾轴 + blocksize=32（否则报错，确保"输入4才走自适应"） | ✅ |
| `op_kernel/arch35/dynamic_mx_quant_common.h` | L46 | 新增 `DIGIT_FOUR_FLOAT = 4.0` | ✅ |
| `op_kernel/arch35/dynamic_mx_quant_tail_axis.h` | Compute (L896 区) | `SCALE_ALG==2` 分支加 `dstTypeMax_==4` 路由到 `ComputeAdaptive46` | ✅ |
| 同上 | 类内声明区 | 新增 `ComputeAdaptive46` + 3 helper 声明 | ✅ |
| 同上 | 类内成员区 | 新增 5 个 buffer：`scale6/recip6/scale4/recip4/varBuffer` | ✅ |
| 同上 | Init | 5 个 `InitBuffer` | ✅ |
| 同上 | 类外定义区 | `ComputeScaleDdr46`(位运算) / `ComputeVarForCand46` / `CompareSelect46` / `ComputeAdaptive46` 完整定义 | ⚠️ 待编译验证 |
| `op_graph/dynamic_mx_quant_proto.h` | L43,61 | 注释 `6.0-12.0 → 4.0-12.0`，加"4 触发 4/6 自适应"说明 | ✅ |
| `docs/aclnnDynamicMxQuantV2.md` | L208 | dst_type_max 取值说明加 4 自适应 | ✅ |

## 4. host 改动

**`tiling_arch35.cpp:241-245`**（唯一校验点，三路模板共享）：

```cpp
// 改前：dstTypeMax < 6 被拒
OP_CHECK_IF(
    tilingParam.dstTypeMax < 0 || (tilingParam.dstTypeMax > 0 && tilingParam.dstTypeMax < 6) ||
        tilingParam.dstTypeMax > 12,
    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(..., "[6, 12] or equal to 0"), return ge::GRAPH_FAILED);
// 改后：仅单独放行 4（合法集 {0,4}∪[6,12]，其余 (0,6) 仍拒）
OP_CHECK_IF(
    tilingParam.dstTypeMax < 0 ||
        (tilingParam.dstTypeMax > 0 && tilingParam.dstTypeMax < 6 &&
         !Ops::Base::IsFloatEqual(tilingParam.dstTypeMax, NUM_FOUR_FLOAT)) ||
        tilingParam.dstTypeMax > 12,
    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(..., "0, 4, or [6, 12]"), return ge::GRAPH_FAILED);
```

**`tiling_arch35.cpp` BaseCalc 后**（新增校验，确保 dst_type_max=4 仅尾轴 + blocksize=32）：

```cpp
// dst_type_max=4 触发 4/6 自适应，仅尾轴 + blocksize=32 支持（自适应 kernel 仅尾轴实现）
OP_CHECK_IF(
    Ops::Base::IsFloatEqual(tilingParam.dstTypeMax, NUM_FOUR_FLOAT) &&
        (!tilingParam.isTailAxis || tilingParam.blockSize != ATTR_BLOCK_SIZE),
    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(..., "dst_type_max",
        ..., "dst_type_max=4 (4/6 adaptive) is only supported on the tail axis with blocksize=32"),
    return ge::GRAPH_FAILED);
```

> 这条校验是"输入 4 才走自适应"的关键：把 `dst_type_max=4` 锁定到尾轴路径，非尾轴/非 bs32 一律报错，杜绝 `dst_type_max=4` 误入非尾轴的固定 D=4 浮点路径。

- **无需改 SetCalcMode**：kernel 直接判 `dstTypeMax_==4`，不依赖 calcMode 路由
- **无需改 tilingData 结构**：scale_4/scale_6 在 kernel 内由 M 现场派生
- dst_type_max=4 自动合法（校验放宽后），走尾轴 tilingKey=12（scaleAlg=2），kernel 内 `Compute` 的 `SCALE_ALG==2` 分支按 `dstTypeMax_` 分流

## 5. kernel 改动（核心）

### 5.1 数据流

```
ComputeAdaptive46(x, maxExp, mxScaleLocal, recipScaleLocal, ...):
   │
   ├─ ComputeMaxExpDynamicDtypeRange(x → maxExp)                # 1) M=|x|max(含尾数,供位运算)
   │
   ├─ ComputeScaleDdr46(maxExp, 0x3f, scale6, recip6)           # 2a) D=6 scale(位运算 addValueBit)
   ├─ ComputeScaleDdr46(maxExp, 0x7f, scale4, recip4)           # 2b) D=4 scale(位运算 addValueBit)
   │
   ├─ ComputeVarForCand46(x, recip6, scale6 → Σe6, Σe²6)        # 3a) var_6
   ├─ ComputeVarForCand46(x, recip4, scale4 → Σe4, Σe²4)        # 3b) var_4
   │
   └─ CompareSelect46(Σe6,Σe²6,Σe4,Σe²4 → mxScaleLocal, recipScaleLocal)  # 4) 选优

   # 调用方 Compute() 末尾用 ComputeDataOptimize<roundMode>(x, recipScaleLocal) 写最终 y
```

### 5.2 三个 helper

| helper | 职责 | 复用 |
|:---|:---|:---|
| `ComputeScaleDdr46(maxExp, addValue, scaleOut, recipOut)` | **位运算** addValueBit 尾数进位实现 ceil(log2(max/D)) → E8M0 scale + recipScale；D=6 用 `0x3f`、D=4 用 `0x7f` | `ComputeScaleDynamicDtypeRange` 位运算(优化自 cuBLAS 浮点,更快) |
| `ComputeVarForCand46(x, recip, scale, ΣeOut, Σe²Out)` | y=x·recip → cast_fp4 → 反量化 qf → dequant=qf·scale → e=x−dequant → e² → `ReduceSumWithDataBlock`（双搬 e0/e1 分别归约+Add） | `ComputeDataOptimize` 的 cast 模式 |
| `CompareSelect46(Σe6,Σe²6,Σe4,Σe²4, scale6/4, recip6/4 → out)` | var=Σe²/n−(Σe/n)² 比较，`Select` 写最终 mxScale(E8M0)/recipScale | 新 |

### 5.3 新增 buffer

```cpp
TBuf<VECCALC> scale6Buffer_;    // D=6 E8M0 scale (uint16, per block)
TBuf<VECCALC> recip6Buffer_;    // D=6 recipScale (BF16)
TBuf<VECCALC> scale4Buffer_;    // D=4 E8M0 scale
TBuf<VECCALC> recip4Buffer_;    // D=4 recipScale
TBuf<VECCALC> varBuffer_;       // Σe6/Σe²6/Σe4/Σe²4 (per block, FP32)
```

UB 增量：`2×maxUbBlockNum_×2B(scale) + 2×maxUbBlockNum_×2B(recip) + 4×maxUbBlockNum_×4B(var)` ≈ 每 block +24B，通过缩 `maxUbBlockNum_` ~10% 吸收，不触 UB 上限。

### 5.4 Compute 路由

```cpp
} else if constexpr (IsSame<U, fp4x2_e2m1_t>::value && SCALE_ALG == DIGIT_TWO) {
    if (dstTypeMax_ == DIGIT_FOUR_FLOAT) {
        ComputeAdaptive46(xLocalAddr, maxExpLocalAddr, scaleLocalAddr, recipScaleLocalAddr,
                          yLocalAddr, LoopNum2VF, LoopNum1VF, LoopNumHalfVF, totalBlockNum);
        // 刷新指针 ...
    } else if (dstTypeMax_ == 0 || 6 || 7) { /* 原 DynamicDtypeRange */ }
    else { /* 原 cuBLAS 浮点 */ }
}
```

## 6. 接口文档改动

- `proto.h:43` — `valid range of 4.0 to 12.0`，注明 `dst_type_max=4 is overloaded as a per-block 4/6 adaptive trigger`
- `proto.h:61` — `0.0 or 4.0-12.0`，注明 4 触发自适应
- `aclnnDynamicMxQuantV2.md:208` — 取值说明加"4.0 触发 per-block 4/6 自适应"

## 7. ⚠️ 需编译环境验证的 MicroAPI 点

代码内已 `⚠` 标注，按风险排序：

1. **`Cast<float, U>`（FP4→fp32 反量化）** —— dequant 回算的核心，假设双向 cast 存在。**最大不确定性**
2. **per-block recipScale/scale 广播** —— per-block 标量需广播到块内 32 元素；`LoadAlign`+`Cast` 的广播语义需确认。**最大不确定性**
3. **`Reg::ReduceSumWithDataBlock` 签名/粒度** —— 假设与已用的 `ReduceMaxWithDataBlock` 同构（8 段/256B，产物 elementAfterReduce_=8）
4. **`scaleFp32 = E8M0<<23`** 位构造,然后**位 reinterpret**(`(RegTensor<float>&)scaleBits`)读成 float —— ⚠ 不能用 `Cast<float,uint32_t>`(那是**数值转换**,会把 `0x3F800000` 读成 1.065e9 而非 1.0)。同理 `recipF` 用 `Cast<float, bfloat16_t>`(先 reinterpret BF16),非 `Cast<float, uint16_t>`
5. **DC/均匀块 var 平局** —— 首版按严格小于判，mse 决断从略（var 都=0 时两候选等价，选 D=6）

**建议**：编译环境优先做 1、2 的小 PoC，确认后再整体联调。

## 8. 开销分析

| 维度 | 估算 |
|:---|:---|
| 计算 | scale 派生已**优化为位运算**(Add+And 代替 cuBLAS 的 Mul+Cast)；瓶颈是双 cast + 双 dequant + 4 ReduceSum。整体 ~3.0× 指令，wall-clock 预计 1.6–2.2× |
| UB | +24B/block（<2%），缩 maxUbBlockNum_ ~10% 吸收，不触上限 |
| 寄存器 | 双候选时分复用（先 6 后 4），峰值 +4–6 个，不 spill |
| GM 带宽 | 不变（仅计算增多） |

## 9. 风险与 UT

| # | 风险 | UT |
|:---|:---|:---|
| a | dequant 自洽：var 用的 dequant 须与最终 y 同 q 同 roundMode | dequant 复用同一 cast 路径；UT 断言 `y·mxscale ≈ dequant` |
| b | var reduce 精度 / API 粒度 | 必须 FP32 reduce；PoC 验证 `ReduceSumWithDataBlock` 粒度=32 |
| c | 全零块 M=0 | 特判 y=0、mxscale=E8M0 最小值 |
| d | var 平局（DC 块） | 首版选 D=6；如需精确可加 mse 决断 |
| e | 与 scale_alg=2 一致性 | D=6 更优的 block，alg=3(=4 触发) 与 alg=2 输出 bit-exact |
| f | host 校验 | `dst_type_max=4` 通过；`=3` 仍拒；仅 FP4_E2M1 |

**golden**（`tests/assets/golden.py`）：M=5（D=4 更优）、M=10 大值聚集（D=6 更优）、全零块、M/D 幂边界、M=6.01 窄窗口。

## 10. 实施状态与下一步

**已完成**：
- ✅ host 校验放宽（`dst_type_max ∈ {0, 4} ∪ [6,12]`，仅单独放行 4）
- ✅ host 尾轴限制校验（`dst_type_max=4` 仅尾轴 + blocksize=32，非尾轴直接报错）
- ✅ kernel 完整实现（`ComputeAdaptive46` + 3 helper + buffer/Init）
- ✅ Compute 路由 + common.h 常量
- ✅ proto.h / aclnnV2.md / 架构文档同步

**待办（需编译环境）**：
1. PoC 验证 `Cast<float,U>` + per-block 广播（§7 点 1、2）
2. 按编译错误调整 5 个 ⚠ 点
3. 按 §9 UT 对 golden
4. （可选）非尾轴路径也支持自适应（首版仅尾轴）
5. （可选）补 DC 盲点的 mse 决断

## 附：关键文件

- `/home/hyc/ops-nn/quant/dynamic_mx_quant/op_host/arch35/dynamic_mx_quant_tiling_arch35.cpp` — host 校验
- `/home/hyc/ops-nn/quant/dynamic_mx_quant/op_kernel/arch35/dynamic_mx_quant_common.h` — DIGIT_FOUR_FLOAT
- `/home/hyc/ops-nn/quant/dynamic_mx_quant/op_kernel/arch35/dynamic_mx_quant_tail_axis.h` — kernel 主体（ComputeAdaptive46 + 3 helper）
- `/home/hyc/ops-nn/quant/dynamic_mx_quant/op_graph/dynamic_mx_quant_proto.h` — 算子规格注释
- `/home/hyc/ops-nn/quant/dynamic_mx_quant/docs/aclnnDynamicMxQuantV2.md` — 接口文档
- `/home/hyc/ops-nn/quant/dynamic_mx_quant/docs/dynamic_mx_quant_arch_analysis.md` — 算子架构分析（第 13、14 章）
