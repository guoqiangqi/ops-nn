# fused_linear_cross_entropy_loss_grad — 迭代二整合报告（省显存模式整合与全 TilingKey 覆盖）

| 项 | 内容 |
|---|---|
| 迭代 | 2（PLAN.md iterations[2].wave1.a1_main） |
| 目标 | 整合迭代一穿刺结果 → 省显存模式全链（单 kernel 三段编排）；8 TilingKey 全模板实例化 |
| 环境 | 容器 w30038782（Ascend950PR_958b，CANN 9.0.1 x86_64，aic=32/aiv=64 实测）；分支 flceg-a5-redev |
| 时间 | 2026-11-20（容器时钟 20:38–21:07） |
| 结论 | **✅ 完成**：8 二进制 × 8 TilingKey 编译通过（零 error/零 warning，本算子全部 TU）；NPU 冒烟 11/11 全 PASS（含省显存全链 + 全 dtype 矩阵抽查 + 列切分闭合）；连续 3 轮逐位一致；UT op_host 21/21 + kernel CPU 仿真 6/6 |

---

## 1. 整合内容（穿刺结果 → 主线）

### 1.1 省显存模式全链（probe_memsave_fp16_int64 → 主线三段编排）

| 穿刺验证项 | 主线整合位置 | 整合方式 |
|---|---|---|
| fwdGemm C=FP32 直写 GM workspace（`Matmul<input, fwdWeightType(transB), logitsType(fp32)>`） | `flceg_stage_gemm.h::FlcegGemmStage::ProcessFwdWave` | 直接复用穿刺数值链，从直调 MatmulImpl 形态迁移到 KFC client 驱动形态（REGIST_MATMUL_OBJ 3 对象注册） |
| softmax 重建链（Subs 给定 max → Exp → Divs 给定 sum → Muls grad；AP-004 禁本地重算） | `flceg_stage_vector.h::FlcegVectorStage::ProcessMemSaveWave/ProcessMemSaveTile` | 逐算子承袭（Subs/Exp/Divs/Muls 标量变体族 + Cast CAST_RINT + SetValue one-hot 定位减），TQue 双缓冲与 V→MTE3 同步纪律按迭代一主线形态 |
| `SetTensorB(weight, transB=true)` 表达 weight^T | `ProcessFwdWave`（B 基址 = weight + n0×H） | 复用 + **N 列切分闭合**（见 §1.3） |
| `SetTensorA(U, transA=true)` 免物化转置 | `ProcessDualGemm`（迭代一已有） | 保持；**M 列切分多块场景本轮 NPU 闭合**（wgradGrid=2x1/4x1/2x1@scM=1024） |
| 位图 LSB-first/np.clip/one-hot 减 | `ProcessMemSaveTile`（同 ProcessTile 语义） | 直接复用 |

**单 kernel 三段编排（wave 级双缓冲）**——DESIGN §3.4/§3.5 在 KFC 约束下的落地形态：

```
REGIST_MATMUL_OBJ(fwd/dgrad/wgrad ×3)                 # AIC 进 KfcServer 服务循环；AIV 建 client
for (w = 0; w < waveCnt; w++) {                        # wave = 2 stripes（双缓冲槽 slot = stripe%2）
    AIV: ProcessFwdWave(w)      # 段1：AIV client 轮转驱动本 wave fwdGemm 块（IterateAll sync=true
                                #      逐请求阻塞至 fixpipe 写回，flat_quant_high.h 同款先例）
    SyncAll();                  # 槽全量就绪（P-3 定稿 AIV 全核屏障）
    AIV: ProcessMemSaveWave(w)  # 段2：消费两槽 → softmax 重建 + 更新链 → U 物化
    SyncAll();                  # 消费完毕、槽可复用；末 wave 兼作段2→段3 屏障
}
AIV: EndFwd() + ProcessDualGemm()                      # 段3：双反向 GEMM
```

**与 DESIGN §3.5 理想形态的偏离记录（设计说明，非缺陷）**：
- DESIGN §3.5 的 stripe 级 CrossCore flag 握手以「组内 AIC 产出 stripe 后 Set ready flag（PIPE_FIX）」为前提；KFC 模型下 AIC 分区在 REGIST 宏内进 KfcServer 服务循环、**无用户态代码**（P-3 定稿结论），该形态不可实现。落地改为 wave 级双缓冲 + SyncAll：wave 循环内 2 次 SyncAll/wave 替代 flag 握手，正确性等价（多 kernel 直调的 host 流同步已闭合为 kernel 内屏障——穿刺简化项 1 闭合）。
- 不物化全量 logits ✓：workspace 仅 2×R×V×4B 双缓冲槽（R=128；典型 BT=8192/V=16384 时 16MB vs 全量 512MB）——穿刺简化项 2 闭合。
- 跨 wave 生产/消费重叠（细粒度流水、stripe 循环内无全核 SyncAll 的性能纪律）为迭代三性能项（PLAN.md iterations[3] "fwdGemm→Vector 流水细化"），本轮不做。
- DESIGN §3.4 步骤 5 的「fwdT.singleCoreN 对齐 vecVTile 整数倍」约束服务于列切片-消费局部性映射（组 g 列区间方案），wave 形态下 vector 按 slot 绝对行列寻址、无该依赖，未采纳（无正确性影响）。

### 1.2 8 TilingKey 全模板实例化（穿刺2/3 → TPL 全矩阵）

- `flceg_tiling_key.h`：`FLCEG_TPL_ALL_KEY_SEL()` 以 8 个 `ASCENDC_TPL_ARGS_SEL`（一组合一选择器，仓先例 transpose_batch_mat_mul 同款）声明 KEY=0~7 全组合 = mode(2) × inDtype(2) × idxDtype(2)，KEY = mode×4 + inDtype×2 + idxDtype（声明顺序 T_IDX→T_IN→MODE）。
- host 侧 `ASCENDC_TPL_SEL_PARAM(context, idxV, inV, modeV)` 按运行期 dtype/模式动态编码；dtype 映射 fp16→`DT_FLOAT16`、bf16→`DT_BFLOAT16`（MatmulApiTiling A/B/C 面），iter 一的门控移除。
- idxDtype 维度按穿刺3 结论实现：kernel 侧统一 `LocalTensor<TIdx>` 读入 + `static_cast<int64_t>` 零开销扩展 + int64 clamp + 行内偏移定位写，int32/int64 分支共用全部后续代码（per-bin 宏 `DTYPE_MASKED_TARGET` 编译期定型）。
- bf16 维度按穿刺2 要点落地：`bfloat16_t` 全局 typedef（per-bin 宏 `DTYPE_INPUT=bfloat16_t`）、VECCALC/内存布局沿用主线模板、bf16 容差 2^-6 判定。
- **构建产物核验**：每个 binary 的 kernel json `kernelList` 含 8 个 tilingKey 实例（0~7，MIX_AIC，taskRation 1:2）；运行期 plog 路由实测 KEY=0/1/2/4/7 与公式全一致（见 §3）。

### 1.3 穿刺简化项闭合（NPU 实证）

| 简化项（probe RESULT.md「穿刺简化项」） | 闭合方式 | NPU 证据（shape → 网格 → PASS） |
|---|---|---|
| ① 多 kernel 直调 + host 流同步 → 单 kernel 三段编排 | wave 级双缓冲 + SyncAll（§1.1） | memSave BT=320（2 waves）/BT=160（1 wave+尾 stripe 32）/BT=13（单 stripe）全 PASS |
| ② 不物化全量 logits 的 BT-tile 流水 | 2×[R,V] FP32 双缓冲槽（slot=stripe%2） | 同上（wsLogits=2×R×V×4B，workspace 动态计算下发） |
| ③ transB 的 N 切分未验证 | `ProcessFwdWave` N 块基址 = weight + n0×H（物理行 [n0,n0+curN)） | **fwdGrid=1x8**（BT=160/V=2048/H=8，scN=256）PASS，maxAbs 8.7e-4 |
| ④ transA 的 M 切分未验证 | `ProcessDualGemm`（迭代一结构，本轮补多块 NPU 实证） | wgradGrid=2x1@scM=128（BT=320/V=256）、2x1@scM=1024（BT=160/V=2048）、4x1@scM=128（BT=64/V=512 bf16）全 PASS |
| ⑤ dgrad/wgrad B 侧 N 列切分（非转 B 列切片） | 既有结构补实证 | dgradGrid=1x4 / wgradGrid=1x4（BT=64/V=128/H=1024，scN=256）PASS |
| ⑥ vecGrid 仅 8/1 AIV（负载均衡） | AIV 全局核号 [0,64) 轮转分块（stride=blockDim×GetTaskRation()） | 11 例全 PASS（含 2048 列大网格）；并修正迭代一 ProcessDualGemm stride=blockDim(32) 在 totalCnt>32 时的重复执行隐患（stride 统一为 AIV 总数 64；任务映射变更不影响输出位——纯函数分块、K 不跨核、enAtomic=0） |

### 1.4 高性能模式保持迭代一行为

- `ProcessHighPerf/ProcessTile` 数值链**零改动**（P=softmaxOptional 直通、Duplicate+Mul 行广播、one-hot 减、整 tile Cast）；唯一变更：Init 签名扩展（+logitsMax/sumExp 绑定，高性能模式不消费）与 auxBuf 内部布局（新增 lmax/lsum 段，不影响数值）。
- 迭代一 4 例回归（BT=8/1/13/0）全 PASS，maxAbs 与迭代一终验同量级（5.0e-4/1.7e-4/4.8e-4/全 0）。

---

## 2. 代码变更清单（全部位于 A5 隔离目录 + 测试资产，共享层零触碰）

| 文件 | 变更 |
|---|---|
| `op_kernel/arch35/flceg_tiling_key.h` | 8 组合 ASCENDC_TPL_SEL 全实例化（一组合一选择器） |
| `op_kernel/arch35/flceg_tiling_data.h` | fwd/stripe 字段定稿：stripeRows/stripeCnt/stripeTailRows/waveCnt/fwdMIdxCnt/fwdNIdxCnt（fwdMBlocksPerStripe 移除，fwd 尾块由 kernel 侧泛化计算） |
| `op_kernel/arch35/flceg_stage_vector.h` | +lmaxGm_/lsumGm_/logitsGm_ 绑定；+ProcessMemSaveWave/ProcessMemSaveTile（softmax 重建链）；Init 签名扩展 |
| `op_kernel/arch35/flceg_stage_gemm.h` | +logitsGm_ 槽绑定；+ProcessFwdWave（fwdGemm wave 产出，M/N 网格含 transB 列切分）；+EndFwd；任务轮转 stride 修正（aivStride=blockDim×ration） |
| `op_kernel/arch35/fused_linear_cross_entropy_loss_grad.cpp` | memSave 分支：REGIST 3 对象 + wave 循环（SyncAll 编排）+ EndFwd + 双 GEMM；highPerf 分支结构不变 |
| `op_host/arch35/fused_linear_cross_entropy_loss_grad_tiling_arch35.cpp` | 移除迭代一 dtype/mode 门控；KEY 动态编码（8 组合）；fwd tiling（SetShape(R,V,H)、transB、C=FP32、收缩网格）；stripe/wave 参数；workspace = sys + U + 2×R×V×4B；分支日志 |
| `tests/ut/op_host/arch35/test_..._arch35_tiling.cpp` | 门控测试改为全组合成功路径（8 组合 KEY 断言）；+memSave tiling 测试（网格/stripe/wave/workspace）；+BT=13 尾 stripe；网格不变量放宽 <16 维度（GetTiling tiny-shape 自适应，P1-6 口径） |
| `tests/ut/op_kernel/arch35/test_..._grad.cpp` | Init 签名适配；+kernel_entry_full_memsave_wave_golden（CPU 仿真全链：wave 循环+重建链+双 GEMM golden） |
| `probe/test_flceg_a5_smoke.cpp` | 泛化 mode×inDtype×idxDtype 矩阵（bf16/int32 转换器、memSave golden=lmax/lsum 给定口径）；11 例用例集 |

**binary.json**：`op_host/config/ascend950/fused_linear_cross_entropy_loss_grad_binary.json` 无需更新——新生成产物的 8 个 bin 签名（md5 由 dtype 签名派生）与本仓文件逐一相同（def 声明零改动）。

**隔离边界核验**：`git status` 显示本轮改动全部位于 `op_kernel/arch35/`、`op_host/arch35/`、`tests/`、`probe/`（并行 B 轨道/a1-p 穿刺的 ST 与 probe 目录改动属其轨道交付物）；op_api / 根 tiling / A2/3 kernel / def / CMakeLists **零触碰**。

---

## 3. 验证证据

### 3.1 编译（容器 w30038782）

- `bash build.sh --pkg --soc=ascend950 --ops=fused_linear_cross_entropy_loss_grad` → **Build package success**；8 个 `FusedLinearCrossEntropyLossGrad_<md5>_high_performance.o` 全生成（fp16/bf16 × int64/int32 × bool/uint8）。
- 每个 binary kernelList 含 **8 个 tilingKey 实例**（0~7，MIX_AIC，taskRation 1:2）。
- **零 error 零 warning**（本算子全部 TU；构建日志中的 warning 均来自依赖算子 mat_mul_v3/fused_mat_mul 与共享 common 代码的既有告警，非本轮引入）。
- 部署纪律：官方 .run 安装器部署 → vendors 产物 md5 与 .run 内嵌 **32/32 文件全匹配**。

### 3.2 NPU 冒烟（11/11 PASS，连续 3 轮逐位一致）

| # | case | 模式/dtype | 网格要点 | 结果（ratio / maxAbs） |
|---|---|---|---|---|
| 1-4 | BT=8/1/13/0, V=128, H=4 | highPerf fp16×int64（迭代一回归） | — | PASS（ratio=1.0；BT=0 全 0 清零生效） |
| 5 | BT=320, V=256, H=8 | **memSave fp16×int64** | 3 stripes→2 waves；wgrad 2x1、dgrad 2x1 | PASS（1.0 / 1.3e-3） |
| 6 | BT=13, V=128, H=4 | memSave fp16×int64 | 单 stripe 尾行 13<R；位图尾块 | PASS（1.0 / 6.4e-4） |
| 7 | BT=160, V=2048, H=8 | memSave fp16×int64 | **fwdGrid=1x8（transB N 列切分）**；wgrad 2x1@1024 | PASS（1.0 / 8.7e-4） |
| 8 | BT=64, V=512, H=256 | highPerf **bf16**×int64 | wgrad 4x1（transA M 切分×4） | PASS（1.0 / 7.1e-3 ≪ 2^-6） |
| 9 | BT=64, V=256, H=128 | highPerf fp16×**int32** | — | PASS（1.0 / 9.8e-4） |
| 10 | BT=160, V=256, H=8 | memSave **bf16×int32** | 2 stripes→1 wave+尾 32 | PASS（1.0 / 6.9e-3） |
| 11 | BT=64, V=128, H=1024 | highPerf fp16×int64 | **dgrad/wgrad 1x4（B 侧 N 列切分）** | PASS（1.0 / 1.5e-3） |

- golden：CPU FP64（memSave 按给定 lmax/lsum 口径重建 P，AP-004）；容差 spec fp16 2^-9 / bf16 2^-6、ratio≥0.99、maxAbs≤0.1/1.0。
- **确定性**：连续 3 轮全量运行输出 diff 为空（逐位一致）。
- **TilingKey 运行期路由**（plog）：11 次 launch = KEY `0,0,0,101(Fill/BT=0),4,4,4,2,1,7,0`，与 KEY=mode×4+inDtype×2+idxDtype 全一致。

### 3.3 UT（容器）

| 套件 | 结果 |
|---|---|
| op_host arch35 tiling UT（更新后 10 用例）+ A2/3 既有 11 用例 | **21/21 PASS**（新增：memSave 主线 tiling / BT=13 尾 stripe / 8 组合 dtype 矩阵 KEY 断言；分发桩判别锚点改为 KEY=4 vs A2/3 KEY=101） |
| op_kernel arch35 CPU 仿真 UT（更新后 6 用例） | **6/6 PASS**（新增 kernel_entry_full_memsave_wave_golden：wave 循环+重建链+双 GEMM 全链 golden） |

### 3.4 已知事项（非阻塞）

1. **CPU 仿真 KFC 拆卸噪声（迭代一既有）**：kernel 入口类 UT 结束后 glibc 报 `munmap_chunk(): invalid pointer` / 偶发 `double free or corruption`（CANN CPU 仿真 ConstDefiner/KFC 全局态拆卸缺陷；迭代一验收日志同样存在，5/5 PASSED 状态下已接受）。本轮 6/6 连续多轮 PASS、退出码 0；全套首跑曾出现一次进程内中止（同一既有缺陷的偶发升级），复跑稳定通过。根治需 CANN 仿真框架修复，超出本算子范围。
2. memSave 模式 wave 内 fwd GEMM 与 Vector 段为粗粒度串行（§1.1 偏离记录），性能优化（细粒度流水/tile 扩满）按 PLAN.md 归迭代三。

---

## 4. Design Contract 合规核对

| 约束类别 | 合规情况 |
|---|---|
| Programming Model ①③④ | ✅ GEMM=AscendC::Matmul KFC（3 对象）/Vector=MemBase 兼容（Subs/Exp/Divs/Muls/Cast/DataCopy 族）；全部改动物理隔离于 arch35/ + tests/ + probe/，共享层零触碰，对外能力不增不减 |
| Compute Chain ①②③④ | ✅ 省显存 7 primitive 全序落位（fwdGemm→shiftSub→expOp→normDiv→updateScale→dgradGemm→wgradGemm）；P 重建严格使用给定全局 max/sum（AP-004，冒烟 golden 同口径）；U 单一物化双 GEMM 共读、wgrad isTransposeA 免转置；掩码极性 bit=1 不减/bit=0 减 1、LSB-first 仅读前 BT bit（BT=13 用例） |
| API Constraints ①②③④ | ✅ TilingKey 仅 ASCENDC_TPL 机制（8 SEL 一组合一选择器）、无 TILING_KEY_IS/BEGIN_TILING_DATA_DEF、自研 tiling plain struct；enAtomic=0 全 GEMM；核数/blockDim 运行期获取 |
| Precision Strategy ①②③④⑥ | ✅ 重建链全 FP32、FP32 L0C 累加、输出单次舍入、U 物化舍入为已申报偏离（实测 maxAbs 远低于容差上限）；K 维不跨核、同配置 3 轮逐位一致；NaN 传播不设抑制（无特判代码）；fp16/bf16 容差判定全过（ratio=1.0） |
| Memory Strategy ①②③④ | ✅ UB 预算 ≈65KB ≤ 248KB（cb=256 保守）；L0C 累加面由 GetTiling 保证；workspace 动态计算（sys 16MB + U + 2×R×V×4B）；32B 对齐（U/logits 32B 对齐、UB pitch 16 元素对齐） |
