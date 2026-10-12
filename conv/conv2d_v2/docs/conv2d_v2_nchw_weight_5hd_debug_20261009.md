# conv2d_v2 NCHW Weight 5HD 通路调试记录（2026-10-09）

- 关联设计：`conv2d_v2_nchw_weight_5hd_design.md`
- 改动主题：AIV 主循环合并（fullload 特判并入骨架）+ AIC 回执精确配对门控
- 设备：Ascend950DT_9582（共享），代码仓 `/home/z00620166/zll/ops-nn`，TTK `/home/z00620166/ops-test-kit`

---

## 1. 代码改动内容（已完成并通过 test_09_22 验收）

| 文件 | 改动 |
| ---- | ---- |
| `op_kernel/arch35/conv2d_v2_weight_5hd_impl.h` | ① 删除 `Weight5HDVecImpl` 的 fullload 特判分支（原 110-116 行），统一骨架循环；② `Weight5HDIterUpdate` 在 fullload（`kBL1 >= singleCoreCi*khkw`）时跳过 `innerIter` 层，使 AIV 循环次数 = cube 每 nBL1 pass 单装载次数；③ `BL1ReadDone` 回执门控从 `kBL1 < totalK` 改为装载计数 `s + 2 < S`（S = 主循环总轮数）：**最后两次装载不发回执，S < 2 时全程不发**，Set/Wait 严格 1:1 配对、零残留 pending；④ 新增 `Weight5HDCalcLoopTimes`（AIC 侧逐轮镜像骨架数出 S，含 IterInit 初值 / 尾块收敛 / fullload 跳层）；⑤ 新增 `Weight5HDFullLoad` 判定（读 tiling，AIV/AIC 两侧共用） |
| `op_kernel/arch35/conv2d_v2_api_impl.h` | ctx 新增 `weight5hdLoopTimes`（AIC 回执门控用） |
| `op_kernel/arch35/conv2d_v2_common_func.h` | Init 与 SetSingleOutputShape（M 模式 AIC 分支）两处在 `WeightUbTransCalcBL1LoadTimes` 之后调用 `Weight5HDCalcLoopTimes` |
| `op_host/op_tiling/arch35/conv2d_v2_api_tiling.cpp` | 5hd mode check 日志后追加 `5hd tiling detail`（kAL1/kL0/nBL1/nL0/hoL1/hoL0/multiNBL1/singleCore*/Dim/iterateMNOrder 等完整 tiling，INFO 级，调试期保留） |

**fullload 多 nBL1 修复说明**：原 fullload 特判只发一次 READY，仅 N=M=batch=1 时正确；AIC fullload 实际装载次数 = 每 nBL1 pass 一次（NFirst: `ddr2l1LoopN × ddr2l1LoopM × batch`，与 `OptGroupCalcBL1LoadTimesMMode` 公式一致），N>1 时原代码必挂死，合并后统一循环天然 1:1。

## 2. 验证结果矩阵

| 用例 | 形态 | 结果 | 备注 |
| ---- | ---- | ---- | ---- |
| Conv2dV2_test_09_22 | x=(1,256,80,80) f=(256,256,3,3)，**K 方向单次载入（fullload，kBL1==weightKSize=2304）** | **PASS ×3**（精度 100%，CST_PERF 44.2~44.6） | fullload 全程仅 1 次装载（loadBL1Flag 守卫），天然不触发 §7 泄漏 |
| Conv2dV2_test_10_09 | x=(1,2048,80,80) f=(256,2048,3,3)，**K 方向多次载入（kBL1=576，KB=32）** | 修复前：干净设备稳定挂死（§7.1）；**修复后 PASS ×3（精度 100%，CST_PERF 347.3/347.8/347.3）** | 根因与修复见 §7 |
| SDXL_conv2d_1 | x=(1,256,513,513) f=(256,256,3,3) | 挂死（05:14 首轮回归） | 非 fullload 多轮形态，疑同根因，待修复版复测 |
| DeepSeek-OCR bf16 | x=(1,256,64,64) f=(256,256,3,3) | 挂死（05:14） | 同上 |

## 3. test_10_09 完整 tiling（plog 实测，08:56）

```
kBL1=576, weightKSize=18432, pbBL1=2, khkw=9, orgCi=2048   → KB=CeilDiv(18432,576)=32，非 fullload
kAL1=576, kL0=16          → multiKBL1=CeilDiv(576,16)=36，q=CeilDiv(18432,16)=1152，q/m=32=KB ✓ 整除
nBL1=32, nL0=32           → N=CeilDiv(singleCoreCo=32,32)=1，multiNBL1=1，nBL1Tail=32
hoL1=1024, hoL0=1024      → l12l0LoopM=1；singleCoreHo=1600 → ddr2l1LoopM=CeilDiv(1600,1024)=2，mAL1Tail=576
batchDim=1, nDim=8, hoDim=4, pBufferFlag=31, iterateMNOrder=0（MFirst）, blockDim=32 MIX 1:2
```

**MFirst 装载配对推演（全部通过）**：
- AIC k-sweep 数 = l12l0LoopM×l12l0LoopN×ddr2l1LoopM×batch×N = 1×1×2×1×1 = 2；每 sweep 装载 = 1（开头 chunk0）+ 31（预装 chunk1..31，`kIter%36==0 && kIter<1116`）= 32 = KB → **总装载 64**
- AIV 骨架轮数 = KB × Inner × N = 32 × (ddr2l0LoopM×batch×l12l0LoopN=2) × 1 = **64** ✓
- AIC 镜像 S = 64 ✓；回执门控 s+2<64 → 发 62 次 = AIV Wait（seq=2..63）62 次 ✓

## 4. test_10_09 挂死调查时间线与实验记录

### 4.1 关键观察

| 时间 | 版本/条件 | 结果 |
| ---- | ---- | ---- |
| 05:15 | 改动版（04:59 安装），3 用例并行首跑 | test_10_09 **30.24s PASS 精度 100%**（唯一一次成功，疑当时 tiling 缓存不同，不可复现） |
| 06:58 / 07:38 | 改动版单独跑 | 稳定挂死 ×2（JIT 重编译确认新代码，vendors 与源码 diff 一致） |
| 07:48 | 探针 test_09_22 | PASS（设备非全劣化，但 SDXL/DeepSeek 挂死后同步 fabric 疑有污染，§13.1） |
| 09:16 | +printf 计数版（block0 里程碑） | 挂死，**无 printf 输出**（挂死核不打印，用户确认） |
| 09:24 | EXP-A：回执门控改恒发（等价原代码） | 挂死 → **门控/镜像 S 不是根因** |
| 09:27 | EXP-B：去掉全部跨核同步（READY/RECEIPT/barrier 全删）+ printf | **仍挂死** → **挂死与 5HD 跨核 flag 协议无关**；printf 疑引入额外干扰 |
| 09:44 | EXP-C：去全部同步 + 去 printf | **仍挂死**（RUNNING 245s+ 超时杀） → **与 printf 无关，AIC/AIV 各自内部挂死** |

热改方法：JIT 模式下直接改 `~/cann-9.1.0/opp/vendors/custom_nn/.../conv2d_v2/arch35/conv2d_v2_weight_5hd_impl.h` + 清 `ops-test-kit/kernel_meta/cst_op_Conv2dV2_test_10_09*`，生效性经 `_cube.i/_vec.i` 预处理产物 grep 确认（EXP-A 的 `sendReceipt=true`、printf 字符串均在）。

### 4.2 已排除假设

1. 安装不一致 / JIT 缓存混淆（vendors 三文件 diff 一致、重编译确认）
2. 代码结构性 flag 不配对（§3 纸面推演：装载次数/chunk 序列/回执门控全部 1:1；且 EXP-B 删光同步仍挂）
3. 回执门控 / 镜像 S 计数错误（EXP-A 恒发仍挂）
4. printf 干扰（EXP-C 无 printf 仍挂）
5. kBL1 与 kL0 不整除导致 chunk 推进错位（实测 kL0=16，576%16==0，multiKBL1=36 整除）

### 4.3 当前最强假设（待验证）

**AIC 侧 `queueBL1` TQue slot 泄漏 → AllocTensor 死等**：
- 非 fullload 每 sweep 32 次 `AllocTensor`（开头 1 + 预装 31），`FreeTensor` 仅发生在预装点（`kIter != 0` 分支）；每 sweep 结束残留的已 DeQue 未 Free tensor 是否被正确释放待核对
- 旧 vgather 路径在 `ReduceKCloseL0PingPong` 等 4 处有释放逻辑，5HD 分支注释"回执由 BL1ReadDone 负责，无需旧 vgather 释放逻辑"——**FreeTensor 是否被一并去掉待确认**（`conv_iterate_base_impl.h` 332/386/425/481 行附近）
- 与 test_09_22（fullload，每 nBL1 pass 仅 1 次装载，slot 消耗慢/不泄漏）PASS 不矛盾；与 EXP-B/C（同步全删仍挂，TQue 语义仍在）吻合

次要候选：`LoadBL1From5HD` 的 Nd2Nz 参数在多轮 chunk 序列下越界触发硬件挂起；AIV 多轮转换流水的本地 HardEvent 死锁（与 fullload 场景共代码，可能性低）。

## 5. 环境与纪律事项

- **设备已多轮挂死污染（05:14 起至少 6 次），最终验证前必须重启设备**（§13.1：仅重启可清；期间 test_09_22 探针 PASS 仅代表小规模 barrier 幸存）
- 05:15 的 PASS 无法复现，归因存疑（疑 tiling 运行时缓存差异），不作为代码正确性证据
- ~~当前 vendors 目录为 EXP-C 实验版~~ → 10-09 10:20 起 vendors = 源码仓正式版 + §7 修复（`conv_iterate_base_impl.h`）+ 无 printf 版 `conv2d_v2_weight_5hd_impl.h`（10-10 06:42），源码与 vendors 全部同步

## 6. 下一步

1. ~~纸面核对 AIC BL1 TQue 平衡~~ → 已完成，根因定位与修复见 §7（2026-10-09 10:20，test_10_09 3/3 PASS）
2. ~~EXP-D：AIC 装载去 TQue 二分~~ → 不再需要（根因已闭环）
3. SDXL/DeepSeek（非 fullload 多轮）疑同根因，用修复版复测
4. ~~printf 调试代码清理~~ → 已完成（10-10 06:42，复跑 PASS 100%）；`build.sh --jit --pkg` 正式出包回归仍待做（当前为源码+vendors 热改验证状态）

## 7. 根因定位与修复（10-09 设备重启后续查，09:56–10:20）

### 7.1 干净设备复现（排除污染假设）

09:56 恢复 vendors 为源码仓正式版（cp 3 文件 + 清 kernel_meta），复跑 test_10_09：JIT 编译正常（.i 确认同步代码在位：cube.i/vec.i 各 1 处 `CrossCoreWaitFlag<WEIGHT_5HD_SYNC_MODE>`、0 处 EXP-B 残留），运行 **RUNNING 495s、AIC 0%、VEC 0%，10:05:33 超时杀** → 设备污染假设排除，真实代码缺陷。

### 7.2 根因（§4.3 假设精确化，机制全链路闭环）

**AIC `queueBL1` TQue slot 泄漏 → `AllocTensor` 死自旋**，泄漏点为 `FreeL1Tensor` 的编译期屏蔽：

| 环节 | 位置 | 说明 |
| ---- | ---- | ---- |
| 5HD 装载 | `conv2d_v2_weight_5hd_impl.h:184` `BL1SyncLoadQueued`；`conv_iterate_base_impl.h:246/269`（tempIters 重载） | 每次装载 Alloc → Wait(READY) → Nd2Nz → EnQue → ReadDone；queueBL1 深度 = 2（`conv_common_func_arch35.h:459` DOUBLE_BUF） |
| sweep 内释放/消费 | `conv_iterate_impl.h:332/343/347`（ReduceKPreloadWeightIter 6 参重载，ReduceKPreload 主循环调用） | 31 次 Free + 32 次 DeQue，**无 constexpr 屏蔽，配对平衡** |
| **sweep 末尾释放（泄漏点）** | `conv_iterate_base_impl.h:586` `FreeL1Tensor`（`conv_iterate_impl.h:936` IterateK 末尾调用） | **BL1 Free 被 `if constexpr (!Intf::weightUbTrans)` 编译掉**——该屏蔽为旧 vgather 裸 `bL1Tensor` 乒乓设计（无 TQue 无需 Free），5HD 复用 weightUbTrans SEL 却改用了 TQue |
| 挂死机制 | CANN 9.1.0 `kernel_tquebind_impl.h:552` `AllocBuffer` | 2 slot round-robin，`state != FREE` 即 `do{}while(true)` 自旋；无 FreeTensor 则永久占用 |

**逐步推演（test_10_09，MFirst，2 sweep × 32 装载 = 64）**：sweep1 末尾最后 1 个 in-use bl1（第 32 号）未释放，泄漏 1 个 OCCUPIED slot 被 depth=2 吸收；sweep2 init 装载（第 33 次）占掉最后一个 FREE slot；sweep2 第 2 次装载（**第 34 次 Alloc**）双 slot 均 OCCUPIED → AIC 死自旋（发生在 `BL1WaitReady` 之前）；AIV 主循环 seq=36 等第 34 次装载回执 → 双侧挂死，AIC/VEC 0% 吻合。

**解释力核对（全部现象覆盖）**：
- test_09_22（fullload）PASS：`loadBL1Flag` 在 LoadBL1BaseModule 末尾置 false + `kBL1fullload=true` 使 sweep2 init 守卫（`conv_iterate_impl.h:397`）跳过 → 全程仅 1 次装载，不触发泄漏 ✓
- EXP-A（回执恒发）/EXP-B/C（删全部同步）仍挂：TQue 泄漏与跨核 flag 协议正交 ✓
- 05:15 唯一一次 PASS：疑 tiling 缓存差异致装载次数 ≤ 2（不触发泄漏），与"不可复现"吻合 ✓
- fullload 多 nBL1（N≥3）为潜在同类隐患：依赖 `conv_iterate_m_mode_impl.h:236` / `:367` 的 nBL1 边界释放（无 weightUbTrans 屏蔽，可覆盖），暂无复现用例

### 7.3 修复（单变量 1 行）

`conv_iterate_base_impl.h` `FreeL1Tensor`：

```cpp
- if constexpr (!Intf::weightUbTrans) {
+ if constexpr (!Intf::weightUbTrans || Intf::weight5HDFlag) {
      if (!self->ctx.kBL1fullload) {
          self->ctx.queueBL1.FreeTensor(self->ctx.bl1);
      }
  }
```

仅 5HD 子模式放开 sweep 末 BL1 释放；旧 vgather（`weightUbTrans && !weight5HDFlag`）与非 weightUbTrans 路径 constexpr 结果不变、代码生成零差异；fullload 走既有 nBL1 边界释放点不变。修复后每 sweep 计数：Alloc 32 = Free 31（in-loop）+ 1（FreeL1Tensor），DeQue 32，平衡。

### 7.4 验证

| 时间 | 结果 |
| ---- | ---- |
| 10:15:55（修复版首跑，JIT 重编译） | **PASS，精度 100%**（CST_GOLD 100.0%，CST_MEM OK），CST_PERF 347.314 |
| 10:17:50 复跑 2 | **PASS，精度 100%**，CST_PERF 347.83 |
| 10:19:00 复跑 3 | **PASS，精度 100%**，CST_PERF 347.294 |
| 10-10 06:42（去 printf 版，JIT 重编译） | **PASS，精度 100%**，CST_PERF 282.475（较带 printf 版快 ~19%，printf 开销实存；日志确认零 5HD 打印） |

- **3/3 PASS**（对齐挂死复现次数的稳定性要求）；性能与计算量成比例（test_09_22 的 44ms × 8 倍 K 计算量 ≈ 347ms），无异常
- AIV 侧 printf 里程碑确认 64 轮全走完（seq 0..63、chunk 0..31、两 sweep 结构与 §3 推演一致）
- 产物身份：源码仓 `conv_iterate_base_impl.h` 与 vendors 同步（diff 一致），kernel_meta 为修复版 JIT 产物

### 7.5 备查风险

- 5HD 若路由到 `ReduceK`（kPreLoadFlag=false，`conv_iterate_impl.h:660-672/706-720/757-770`）其 weightUbTrans 分支同样无 DeQue/Free——当前 5HD 强制 ReduceKPreload（§13.3）不触发，记录备查
- ~~源码仓 `conv2d_v2_weight_5hd_impl.h` 仍含 5 处 printf 调试代码~~ → **已清理**（10-10 06:42，5 处 printf 块全删、vendors 同步、kernel_meta 清缓存后复跑 PASS 100%，见 §7.4 末行）
