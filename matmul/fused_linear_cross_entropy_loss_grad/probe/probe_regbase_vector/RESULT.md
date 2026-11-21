# probe_regbase_vector 穿刺验证结果（RESULT.md）

> 算子：fused_linear_cross_entropy_loss_grad（ops-nn-a5，分支 flceg-a5-redev）
> 穿刺任务：PLAN.md 迭代二 穿刺2 —— 性能路径：Vector 段 RegBase（`__VEC_SCOPE__` 标量寻址行散射）vs MemBase 兼容基线对比；tile 扩满（UB 248KB 预算）与双缓冲流水收益；两 GEMM 任务形状不同的多核负载均衡
> 运行环境：远程容器 w30038782（**Ascend950PR_958b，DAV_3510，CANN 9.0.1 x86_64，AIC=32 / AIV=64 实测**）——**全部实验 NPU 实际运行**
> 输入规格：典型负载 BT=8192、V=16384（128K 词表/8 卡分片）、H=4096（REQUIREMENTS §10.1 画像）；dtype=fp16（maskedTarget=int64）
> 验证日期：2026-11-21
> 工程位置：`probe/probe_regbase_vector/`（Kernel 直调独立工程，容器内 `/home/w30038782/probe_regbase/`，不进入 ops-nn 构建体系）

---

## 状态：✅ 成功

**A/B 对比、tile 扫描、双缓冲、GEMM 负载均衡四个实验目标全部闭合：RegBase 同构路径与 MemBase 基线全 case（含 1.34 亿元素大 shape）bitwise 一致、性能持平（B2 融合形态 +2.0%）；tile 扩满最优 16×1024 单缓冲（-13.8%）；TQue 双缓冲实测为负收益（-2.1×，主线双缓冲假设需修订）；GEMM 统一任务池连续分块劣化 +55.2%，轮转映射为定稿硬结论。**

---

## 1. 验证摘要

| 验证项 | 结果 | 详情 |
|-------|------|------|
| 编译（容器 bisheng 直调 + dav-3510） | ✅ 通过 | 0 error；`probe_regbase` 可执行文件生成（6 个 Vector kernel 入口 + GEMM kernel） |
| NPU 运行（Ascend950PR_958b） | ✅ 通过 | 4 正确性 case × 3 路径 + 15 性能配置 × 3 轮 + 9 GEMM 配置 × 3 轮，无 fault/无 hang |
| 正确性 A/B1/B2 vs golden（4 case，spec fp16 混合容差） | ✅ 通过 | 全部 matched_ratio=1.000000；case 覆盖正常 shape / V=128 下界 / BT=13 位图尾块 / BT=8192 多核大 BT |
| **A vs B1 bitwise 一致**（RegBase 数值等价性，硬性约束） | ✅ 通过 | 4 case + 大 shape（BT=8192,V=16384，1.34 亿元素）**全部 bitwise identical**（diff_elems=0） |
| A vs B2（融合形态）容差等价 | ✅ 通过 | 大 shape diff=0；case4 diff 0.0038%（one-hot 位置 rint(P·g)−1 vs rint(P·g−1) 至多 1 ULP），容差内 |
| Vector 段性能 A/B 对比（3 轮均值） | ✅ 完成 | 15 配置落盘 `output/perf_vec.csv`，轮间抖动 <1% |
| GEMM 负载均衡（3 任务池 × 3 映射 × 3 轮） | ✅ 完成 | 9 配置落盘 `output/perf_gemm.csv` |
| GEMM 确定性双跑 | ✅ 通过 | dgrad-only 轮转映射双跑输出 md5 一致（0964fa31…） |
| Design Contract 符合性 | ✅ 通过（含环境差异声明） | 见 §6 |

**失败用例：无。**

---

## 2. A/B 路径定义与正确性结论

| 路径 | 实现形态 | one-hot 定位写 | 数值链 |
|------|---------|---------------|--------|
| **A（MemBase 基线）** | 迭代一主线 Vector 段形态：TQue 搬入 → 逐行 `Muls` 标量变体行广播乘 → `GetValue/SetValue` 行散射减（FP32 mid）→ 整块 `Cast(RINT)` → TQue 写出 | V 写后无显式事件直接标量写（迭代一实测通路） | FP32 Muls → FP32 标量减 → RINT 单次舍入 |
| **B1（RegBase 同构）** | `__VEC_SCOPE__` VF 行链（`MicroAPI::DataCopy` 载入 → `MicroAPI::Muls` → DataCopy 写 mid）→ **`PipeV2S` → SetValue 定位减 → `PipeS2V`** → VF 行链（Load → `MicroAPI::Cast<half,float,RINT>` → `Pack`/`MaskPack` → Store） | V→S→V 事件对（仓内 RegBase 真实参考 `loss/cross_entropy_loss_grad` arch35 base.h ComputeLogPre 同款形态） | 与 A 严格同构 |
| **B2（RegBase 融合）** | 单 VF 行链融合 `Muls + Cast + Pack`（零 mid 物化，UB 省 4S=64KB）→ `PipeV2S` → SetValue（fp16 out 槽）→ `PipeS2MTE3` | S 写 out 槽后显式 S→MTE3 事件（EnQue 读序保证） | rint(P·g)−1（one-hot 位置至多 1 ULP fp16 差） |

**正确性数据**（4 case + 大 shape，全部 PASS）：

| Case | Shape（BT/V/H） | 覆盖点 | A/B1/B2 vs golden ratio | A vs B1 bitwise | A vs B2 diff |
|------|----------------|--------|------------------------|-----------------|--------------|
| case1 | 64/256/128 | 正常 shape | 1.000000 × 3 | True（0） | 0 |
| case2 | 16/128/64 | V=128 下界（spec `V ≥ 128`） | 1.000000 × 3 | True（0） | 0 |
| case3 | 13/128/64 | BT 非 8 倍数：位图 2B、padding bit 置 1、仅读前 13 bit | 1.000000 × 3 | True（0） | 0 |
| case4 | 8192/128/4 | 大 BT 主 case（512 行 tile 轮转、launch=64 AIV） | 1.000000 × 3 | True（0） | 40/1048576 = 0.0038%（1 ULP） |
| 大 shape | 8192/16384/4096 | 性能 case 代表 tile + B2 扩满 tile | 1.000000 × 4 | **True（0 / 1.34 亿元素）** | 0 |

**结论 1（数值等价，硬性约束闭合）**：RegBase `__VEC_SCOPE__` 路径可无损承载本算子 Vector 段数学——B1 与 A 在**全部 5 组输入（含 1.34 亿元素）bitwise 一致**，证明 MemBase 兼容层与 MicroAPI VF 链的 FP32 乘法/减法/CAST_RINT 逐位同语义；B2 融合形态仅 one-hot 位置至多 1 ULP fp16 差异（spec fp16 容差 2^-9 接得住，matched_ratio=1.0）。

---

## 3. Vector 段性能：A/B 对比 + tile 扫描 + 双缓冲（核心交付）

**测量口径**：BT=8192、V=16384（softmax FP32 512MB 读 + U FP16 256MB 写 ≈ 768MB/launch）；launch=64 AIV 满核行 tile 轮转；每配置 warmup 1 次 + 3 轮 × 连续 5 次发射取均值（轮间抖动 <1%，数据高度稳定）。**注**：连续多次发射下 softmax 复读含 L2 命中成分，绝对值仅供 A/B 与 tile 间**相对比较**，不代表单次冷启动 HBM 带宽。

### 3.1 A/B 同 tile 对比（15 配置 3 轮均值，ms）

| 配置（rb×cb×buf） | UB | A（MemBase） | B1（RegBase 同构） | B2（RegBase 融合） | B1 vs A | B2 vs A |
|---|---|---|---|---|---|---|
| 16×512 SB | 80/80/48 KB | 0.3190 | 0.4169 | 0.3258 | +30.7% | +2.1% |
| 16×512 DB | 128/128/96 KB | 0.6787 | 0.6950 | 0.6824 | +2.4% | +0.5% |
| 16×1024 SB | 160/160/96 KB | **0.2749** | 0.3126 | **0.2804** | +13.7% | +2.0% |
| 8×2048 SB | 160/160/96 KB | 0.3221 | 0.3229 | 0.3123 | +0.2% | −3.0% |

（B2 独有扩满档：16×1024 DB=0.6606、8×2048 DB=0.6571、16×2048 SB=0.3089，均受 DB 劣化/扩列无收益约束，见 3.3）

**结论 2（A/B 性能）**：
- **B1（RegBase 同构形态）无性能优势**：同 tile 最差 +30.7%（16×512）、最优 +0.2%（8×2048），整体劣于 A。归因：每行 2 次 `__VEC_SCOPE__` 进出 + 每 tile 2 对 V→S/S→V 显式事件 + VF Load/Store 显式 DataCopy 指令开销；tile 越小、行链越短，固定开销占比越高。
- **B2（RegBase 融合形态）与 MemBase 基线持平**（最优 tile +2.0%，8×2048 时反超 −3.0%）：Muls+Cast+Pack 融合单链 + 省 mid 往返（UB 省 4S）追平了显式 VF 的指令开销。**RegBase 路线的真实价值 = 融合链形态（B2）+ UB 节省**，而非同构重写（B1）。
- 3510 的 MemBase 兼容层（`Muls/Cast` LocalTensor API）已被编译器充分 VF 化，**显式 MicroAPI 重写在纯更新链负载上无红利**。

### 3.2 tile 扩满扫描（UB 248KB 预算内）

| tile | UB（A） | A 耗时 | vs 最优 |
|---|---|---|---|
| 16×512（DESIGN §3.10 基线 97KB 档的 80KB 实测） | 80 KB | 0.3190 ms | +16.0% |
| **16×1024（最优）** | **160 KB** | **0.2749 ms** | 1.00× |
| 8×2048（同 160KB） | 160 KB | 0.3221 ms | +17.2% |
| 16×2048（B2 SB） | 192 KB | 0.3089 ms | +12.4% |
| 16×1024 DB（A 侧） | 256 KB | **超 248KB 预算，不可用**（InitBuffer 失败风险，host 侧校验拦截） | — |

**结论 3（tile 扩满）**：**最优 tile = rb16 × cb1024 单缓冲（160KB）**，较基线 16×512 提速 13.8%。扩满方向上"列宽 1024"优于"列宽 2048"（同 UB 下 8×2048 与 16×2048 均劣于 16×1024：2D 搬运 blockCount=8 的 MTE2 效率低于 16，且 2048 宽 VF 长链 32 拍的循环开销上升）；**248KB 无法"用满"**——A 侧 16×1024 双缓冲（256KB）超预算，且双缓冲本身负收益（3.3），扩列（2048）无收益。迭代三主线 Vector 段建议：**rb=16、cb=1024、单缓冲**（host 侧 tiling 钳制，小 V 自适应 cb=min(V,1024) 且 64 倍数对齐）。

### 3.3 双缓冲流水（BT-tile 间列块预取 ping-pong）

| 配置 | SB | DB | DB/SB |
|---|---|---|---|
| A 16×512 | 0.3190 | 0.6787 | **2.13×劣化** |
| B1 16×512 | 0.4169 | 0.6950 | 1.67× |
| B2 16×512 | 0.3258 | 0.6824 | 2.09× |
| B2 16×1024 | 0.2804 | 0.6606 | 2.36× |
| B2 8×2048 | 0.3123 | 0.6571 | 2.10× |

**结论 4（双缓冲，反直觉发现）**：TQue 双槽（bufferNum=2）列块预取流水在本负载形态下**稳定劣化 ~2.1×**（全路径全 tile 一致；B2 192KB 与 A 128KB 的 DB 同慢 → 与 UB 容量无关，排除 bank/容量假设）。定性归因（两假设，需迭代三 profiling 复核）：① TQue 双槽 EnQue/DeQue 高频交替（32 列块/行 tile × 64 核）的事件/队列序列开销；② MTE2 在飞 copy 深度 ×2（64 核 × 2 槽）触发 MTE2 队列反压，DeQue 等待拉长而 V 计算本已接近带宽饱和、重叠无收益空间。**主线 DESIGN §3.9/§4.2"in/out 双缓冲流水收益"假设在 64 核带宽饱和形态下被实测推翻**——迭代三不采纳 TQue 双缓冲；如需流水收益需换机制重验（手动 TBuf + MTE2_V 事件对照实验，或 msprof 看 MTE2/V timeline 确认归因）。

---

## 4. GEMM 负载均衡：两 GEMM 形状差异的多核映射（3 轮均值，ms）

**任务形状**（sM=128/sN=256，K 维不跨核、FP32 L0C 固定序累加，AIC=32 实测）：
- dgrad：M=BT=8192, N=H=4096, K=V=16384 → **1024 块**（64×16），单块 K 全量 16384
- wgrad：M=V=16384, N=H=4096, K=BT=8192 → **2048 块**（128×16），单块 K 全量 8192（单块耗时 ≈ dgrad 的 1/2）

| 任务池 | 连续分块 | 轮转分块 | 硬件调度（launch=任务数） |
|---|---|---|---|
| dgrad-only（1024 块） | **7.167** | 7.602 | 7.859 |
| wgrad-only（2048 块） | 7.141 | **6.948** | 7.291 |
| **both 统一任务池（3072 块）** | 22.589（**+55.2%**） | **14.536** | 19.161（+31.7%） |

**结论 5（负载均衡，定量）**：
- **单 GEMM 均匀块下映射策略不敏感**（±6%）：dgrad 下连续分块略优（连续任务的 B 列片 L2 局部性），wgrad 下轮转略优。
- **统一任务池（主线 DESIGN §3.5 段3 形态）下连续分块严重劣化 +55.2%**：contig 把 dgrad 块（单块耗时 2×）集中到前 ~10.7 核、wgrad 块摊给其余 ~21.3 核，核间负载严重失衡；**轮转映射把异构任务均匀撒到 32 核，14.54ms ≈ dgrad-only(7.60) + wgrad-only(6.95) 理论串行和，零失衡零气泡**。主线段3"统一任务映射"必须配轮转（P1-12 定稿获硬数据支撑，本穿刺给出定量证据）。
- 硬件调度形态（launch=任务总数）额外 +31.7%：每 block REGIST_MATMUL_OBJ/TPipe Init 开销显性化（3072 次 Init ≈ +4.6ms），**禁止在块数≫核数时使用**。
- 确定性：dgrad-only 轮转映射双跑输出 md5 一致（enAtomic=0 + K 不跨核结构成立）。

---

## 5. 迭代三性能优化路线结论（穿刺目标交付）

| # | 路线建议 | 状态 | 依据 |
|---|---------|------|------|
| 1 | **Vector 段维持 MemBase 基线（A 形态）**，RegBase 不做同构替换 | 定稿 | B1 同构重写无红利（+14~31%）；3510 MemBase 兼容层已充分 VF 化（§3.1） |
| 2 | **RegBase 融合形态（B2）列为备选**：省 mid（UB -4S）、与基线持平；启用条件 = 需要 UB 空间换 tile 扩档（如 cb=2048 SB 192KB 档）、或后续把 exp/div 重建链做多算子 VF 融合（省显存模式 memSave 链 Exp+Div 入单 VF 链是明确的融合候选） | 备选 | B2 与 A 持平（+2.0%）且 one-hot 1 ULP 差异容差内（§2/§3.1） |
| 3 | **tile 参数定稿：rb=16、cb=1024、单缓冲**（大 V 主路径；host 钳制 cb=min(V,1024)、64 倍数、A/B1 侧 UB=160KB ≤ 248KB） | 定稿 | 16×1024 最优 -13.8%；扩列无收益；§3.2 |
| 4 | **双缓冲（TQue bufferNum=2）不采纳**；DESIGN §3.9/§4.2 双缓冲流水假设需修订（带宽饱和 + 64 核形态下实测负收益 2.1×） | 需修订 | §3.3，两归因假设待 msprof 复核后回填 |
| 5 | **GEMM 段3 统一任务池必须轮转映射**（连续分块 +55.2% 禁用；launch=块数的硬件调度形态禁用）；如拆两段串行需段间同步且每段可 contig | 定稿 | §4 定量 |
| 6 | one-hot 定位写通路（B1/B2 实测）：RegBase 下为 `PipeV2S → SetValue → PipeS2V`（+B2 的 `PipeS2MTE3`），MemBase 下维持迭代一形态 | 可复用 | 全 case bitwise/容差通过（§2） |
| 7 | 定性目标对齐：以上 1/3/5 采纳后，Vector 段 0.275ms（大 shape）+ 双 GEMM 14.54ms，相对 A2/3 形态无回退点（映射策略与 tile 均取实测最优） | 达成 | 整体效率与 A2/3 相当或更优的定性目标成立；绝对带宽口径见 §3 测量说明 |

---

## 6. Design Contract 对照（DESIGN.md §8）

| 约束 | 符合性 |
|------|--------|
| Programming Model ①③：物理隔离、不读 A2/3 实现 | ✅ 工程独立 `probe/` 下，零主线文件改动；未读取本算子 A2/3 任何实现代码（RegBase 参考为仓内**另一算子** loss/cross_entropy_loss_grad 的公开 arch35 实现，仅作 API 形态参照） |
| 数值语义与 spec 一致（RegBase 输出与 MemBase 容差内等价） | ✅ B1 **bitwise 一致**（超口径达成）；B2 容差内（max diff 1 ULP fp16，0.0038% 元素） |
| Compute Chain ②：P 直通、one-hot LSB-first、padding bit 不读 | ✅ case3（BT=13 位图尾块）专项 PASS |
| API Constraints ②：enAtomic 禁用 | ✅ GEMM enAtomic=0；确定性双跑 md5 一致 |
| Precision Strategy ①④：FP32 链 + CAST_RINT 单次舍入；fp16 容差 2^-9 | ✅ 全 case matched_ratio=1.000000 |
| Memory Strategy：UB 预算 248KB、tile host 钳制 | ✅ host 侧 UB 公式校验（超限配置拦截）；实测最大 192KB |
| 性能测量纪律：同环境 A/B 对比、多轮取均值 | ✅ 3 轮 × 5 次发射均值，轮间抖动 <1% |

---

## 7. 环境实测发现（bisheng 直调，对主线 arch35 开发有参考价值）

> ⚠️ 边界声明：以下为 **bisheng 直调（tikcpp/tikcfw 头树 + find_package(ASC)）** 实测；主线 asc_opc/ccec 构建体系无 host pass，部分约束不存在。不改变主线技术路线结论。

1. **`namespace MicroAPI = Reg;` 位于 `AscendC` 内且被 `#if __NPU_ARCH__==3510 …` 条件包裹**（`asc/impl/basic_api/kernel_macros.h` L136-142）：bisheng 直调 host+kernel 一体编译时，host pass 无 `__NPU_ARCH__` → namespace/class 级任何裸 `MicroAPI` 声明（含类模板非依赖成员）在 host pass 直接报 undeclared。**host pass 不解析 `__aicore__` 函数体**（函数体内 MicroAPI 使用安全）。本穿刺解法：CastTrait holder 用 `#if __NPU_ARCH__==3510` 包裹（`PrvCastTraitHolder`）。
2. **kernel 内普通 lambda 被划为 host 侧函数**，aicore kernel 体内不可调用（"call to [host] function from [aicore] function"）；反向在 lambda 内用 GM tensor 报 "call to [aicore] function from [host]"。解法：文件级 `__aicore__ inline` 函数 + ctx 结构体（`PrvRunGemmTask/PrvGemmCtx`）。
3. **类模板内 TQue 成员调用需 `.template AllocTensor<T>()`** 语法（依赖名模板成员）。
4. **MTE3 方向（UB→GM）`DataCopyPad` 只有 3 参形态**（dst, src, DataCopyExtParams，无 padParams）；MTE2 方向（GM→UB）为 4 参（+ `DataCopyPadExtParams<T>`）。
5. **`__VEC_SCOPE__` 内 VF 循环归纳变量必须 uint16_t**（"Induction variable must have a type uint16_t"，与仓内 RegBase 参考实现 `for (uint16_t loop…)` 一致）。
6. `MicroAPI::Cast` 的 CastTrait 模板引用实参需静态存储期（函数内局部 constexpr 不可作 `const CastTrait&` 模板实参；仓内参考实现用类内 constexpr static 承载）。
7. `UpdateMask<T>(totalLen)` post-update 推进语义实测成立（每行重置 totalLen 行内循环消耗至 0）。

---

## 8. 复现步骤（容器内）

```bash
# 远程工作目录：/home/w30038782/probe_regbase/（本工程同步副本）
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd /home/w30038782/probe_regbase
mkdir -p build && cd build && cmake .. && make -j8 && cd ..   # 编译
python3 scripts/gen_data.py correct ./data                    # 4 case + golden
for case in case1_normal case2_v128 case3_bt13 case4_bigbt; do
  cb=$([ $case = case1_normal ] && echo 256 || echo 128)
  ./build/probe_regbase correct ./data/$case ./output/$case 16 $cb
  python3 scripts/verify_result.py correct ./data/$case ./output/$case
done
python3 scripts/gen_data.py perf ./data                       # BT=8192 V=16384 H=4096
./build/probe_regbase perfvec ./data/perf_shape ./output/perf ./output/perf_vec.csv
python3 scripts/verify_result.py perf ./data/perf_shape ./output/perf
./build/probe_regbase perfgemm ./data/perf_shape ./output/perf ./output/perf_gemm.csv
python3 scripts/verify_result.py gemmdet ./output/perf
# 一键：bash run.sh
```

## 9. 工程文件清单

```
probe/probe_regbase_vector/
├── CMakeLists.txt                     # bisheng 直调 + dav-3510
├── run.sh                             # 一键：编译→正确性→Vector 性能→GEMM 负载均衡
├── RESULT.md                          # 本文件
├── runlog_npu.log                     # NPU 实测全量日志（correct/verify/perf CSV/determinism）
├── output/
│   ├── perf_vec.csv                   # Vector 段 15 配置 × 3 轮计时
│   └── perf_gemm.csv                  # GEMM 9 配置 × 3 轮计时
├── op_kernel/
│   ├── prv_tiling.h                   # plain struct tiling（Vector + GEMM；禁 TILING_KEY_IS）
│   ├── prv_vec_kernel.asc             # A/B1/B2 × SB/DB 6 入口（模板 MODE×BUFN；__VEC_SCOPE__ VF 行链）
│   └── prv_gemm_kernel.asc           # __cube__ GEMM（fp16；3 任务池 × 3 映射运行期参数化）
├── op_host/
│   ├── probe_regbase_host.asc         # host main：correct / perfvec / perfgemm 子命令 + 计时
│   └── data_utils.h
└── scripts/
    ├── gen_data.py                    # 4 正确性 case + 性能 case（512MB softmax 分块生成）+ golden
    └── verify_result.py               # spec fp16 混合容差 + A/B1 bitwise + A/B2 diff + GEMM md5
```

容器内产物（未回传本地，路径留档）：`output/case*/u_{a,b1,b2}_f16.bin`（正确性 U 输出）、`output/perf/u_*_def_f16.bin` + `u_b2_best_f16.bin`（性能 case U 留存）、`output/perf/ig_run{1,2}_f16.bin`（GEMM 确定性双跑）。

---

## 10. 迭代三复核更正（2026-11-21，数据有效性重划界——原文保留不删改）

> 迭代三性能落地复核（issue_20261121_probe_sb_missing_copy_1）发现本文件 §3 的 **SB（BUFN=1）侧计时数据无效**：
> 穿刺 kernel 的 SB 分支列块循环仅拷入列块 0（`CopyInPTile` 只在循环前调用一次），列块 c≥1 在陈旧槽位数据上
> 计算——SB 各配置实际只完成 1/colCnt 的 P tile GM→UB 拷贝工作量（16×512 只拷 1/32、16×1024 只拷 1/16、
> 8×2048 只拷 1/8）。NPU 复现（correct 模式 bt=64/V=256/cb=128，colCnt=2）：三路径全部
> matched_ratio=0.7075 FAIL（A/B1/B2 结构性同样错误，A vs B1 仍 bitwise 一致）。性能 def dump 的
> verify PASS 为假阴性：大 V 下 softmax 幅值 ≈1/V ≪ fp16 atol 2^-9，错数据也落在容差内。

**采信口径重划界**（迭代三据此执行，详见 issue 文件）：

| 本文件结论 | 修订后状态 |
|---|---|
| §2 数值等价（A/B1 bitwise、B2 容差、one-hot 通路） | ✅ 维持有效（correctness 用例 colCnt=1 全 PASS） |
| §3.1 A/B1/B2 同配置相对对比（B1 +14~31%、B2 持平） | ✅ 维持有效 → **Vector 路线定稿 MemBase、B2 备选（不变）** |
| §3.2 「16×1024 最优、较 16×512 提速 13.8%」 | ⚠️ 13.8% 无效（SB 工作量不对等）；有效口径 = **DB 全工作量数据：16×512 0.6824 → 16×1024 0.6606ms（−3.2%），扩列 2048 无收益**——cb=1024 定稿依据改按此口径（方向不变、幅度修正） |
| §3.3 「双缓冲 2.1× 稳定劣化 / 迭代三不采纳 TQue 双缓冲」 | ❌ **2.1× 结论无效**（DB 全工作量 vs SB 缺拷贝的假对比）；迭代三处置：主线维持迭代二串行消费 + TQue 双槽已验证形态（本就未实现预取流水），预取流水机制因无正向实证收益不采纳——处置结论碰巧一致，依据修正 |
| §4 GEMM 负载均衡（轮转定稿、连续 +55.2%） | ✅ 维持有效（独立 kernel，与 SB 缺陷无关） |
| §5 路线表 #3（tile 定稿）/#4（双缓冲不采纳） | #4 依据修正为"无正向实证收益"（原"实测负收益 2.1×"撤回）；#3 定稿值不变、依据改为 DB 全工作量口径 |

主线实测对比（cb 256→1024，aclnn 端到端）见 `tests/reports/iter3-perf-compare.md`。
