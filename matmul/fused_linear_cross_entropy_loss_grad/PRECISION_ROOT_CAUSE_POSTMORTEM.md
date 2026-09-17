# fused_linear_cross_entropy_loss_grad 精度问题复盘报告

> 日期: 2026-08-31 | 平台: A5 (Ascend950DT_9582) | 分支: high-perf | 状态: **已解决 ✅**

## 一、结论

全部交付形状通过混合容差（ratio=1.000000），多轮随机种子复跑稳定，性能与修复前持平：

| BT | 结果 | 备注 |
|----|------|------|
| 64 / 8192(×5) / 16384 / 23296(×3) / 57600(×4) | 双输出全 PASS | 23296=分支边界，57600=交付上限 |

## 二、根因详细分析（四层，全部有实证）

### 根因 1（主因）：in-place 别名 + 读后写丢写

```
f32 softmax 输入 [BT,V]（GM）
        │ MTE2 读（CopyInVecFull，f32→UB）
        ▼
UB 内 update/mul/cast → bf16
        │ MTE3 写（CopyOutVecFull）
        ▼
softmaxHalfGM = (HalfType*)softmax   ← 同一地址原地覆盖！
```

问题机制：某 64B cache line 上，**先有核的 MTE2 读（触发 L2 异步 fill），后有（另一些核的）MTE3 写**。异步 fill 在写之后才落地，把新写覆盖掉 → 该 line 残留**原始 f32 字节**。

实证证据链：
- 垃圾元素 100% 重组为原始 f32 位模式；f32 小端**低 16 位字节恰好落在偶数 bf16 槽位** → 与观测到的"坏行 100% 集中在偶数 V 列"精确吻合
- 残留粒度 = 256B 块首 64B line（fill 粒度）
- **为什么 input_grad 一直全对**：mm1 读的 A 矩阵来自 `A1NZGMs`（从 UB 直接写的 NZ 副本，数据正确）；只有 mm2 的 Nd2Nz 读的是 GM 上这份被污染的 `softmaxHalfGM` → 损坏只进 weight_grad
- **为什么 BT=64 通过**：单 block，各核同拍完成，读→写窗口不被拉开；BT=8192 有 64 个 block 轮转，核间 skew 累积，race 必现

### 根因 2：ProcessUpdate 丢 update（~43%）

原实现对 GM 做标量读改写（S-pipe 的 `GetValue/SetValue` 减 1.0），与其他核的 MTE2 CopyIn 在同 line 上**同款竞争** → update 被填充覆盖丢失。实证：3865 个残留错误中 99% 位于 target 列，值与"无 update 期望"98.76% 一致；且同核相邻两行一行生效一行丢失（按 line 竞争，非按行）。

### 根因 3（修复过程中引入）：回拷复用业务队列

第一版修复的回拷复用了 `queBindSoftmax`（TQueBind）。mm1 主循环每迭代变成**两轮队列周期**（回拷 GM→UB→GM + 搬入 GM→UB），两轮共享同一组事件 ID，跨 MTE2/MTE3/S 三条独立 pipe 的 Set/Wait 令牌交叉污染 → 回拷 UB 被下一轮 CopyIn 的 **f32 数据覆盖**（f32 字节当 bf16 = 每行 ~37 个 NaN，偶数 mm1-block × 行 ≡2,3 mod 4，跨运行数量恒定 39714816）。BT=8192（aivCnt=64 全核均衡）侥幸不触发，BT=57600（aivCnt=50≠64，核间周期数不等）确定性触发。

### 根因 4：回拷行越界（baseM=256 形状）

BT ≥ 23296 走 baseM/baseN 交换分支（baseM=256，aivCnt=50）。行均分公式对 blockIdx ≥ aivCnt 的核算出 rowEnd > realM，未钳位会写块外行、踩踏相邻 block 的回拷结果。被根因 3 掩盖（修了数量不变），属真实缺陷。

## 三、解决方案

| 修复 | 对抗的根因 | 做法 |
|------|-----------|------|
| 中转 scratch + 延迟回拷 | 1 | bf16 先写 **wsNum+1 个 scratch 槽位**；延迟 wsNum 个 block（借 `TogetherWaitingNzGM` 的 AIC 门控 = 全体核已完成该 block 的确证）再回拷终位。读写在时间/空间上彻底分离，**这是主修复** |
| 双写 | 1 的残余 | 同目的地连续两次 DataCopyPad：第一次若被在途 fill 覆盖，第二次在 fill 完成后必落地（实测 3840 残留→0） |
| update 移入 UB | 2 | `UpdateVecFull` 在 UB 内做 target 减 1（参照 mem_friendly 分支成熟模式），`PipeBarrier<PIPE_ALL>` + S_V 保证标量写对后续向量计算有序；删除 GM 上的 ProcessUpdate |
| 专用 TBuf + 官方事件链 | 3 | `copyBackBuf`（单行）+ `MTE2_S → S_MTE3 → MTE3_MTE2` 事件链（SoftSyncAll 同款 GM→UB→GM 模式），不再共享业务队列 |
| 行钳位 | 4 | `rowStart ≥ realM` 跳过、`rowEnd` 钳到 realM |
| drain 迭代 | 尾块 | mm1 循环扩展 wsNum 个只做门控+回拷的迭代，保证 CrossCore flag 令牌会计平衡 |

Workspace 增量：`(wsNum+1) × baseM × VOut512BAlignedSize × 2B` ≈ 25MB（BT=57600 时），远小于全量 scratch 的 2.2GB。

## 四、复盘：为什么前期一直没定位到

1. **方向性误判是最大弯路**。"垃圾=原始 f32 字节"最初被解读为"**读早了**（读到未更新的旧数据）"→ 自然导向补同步：L2 hint、dcci、PipeBarrier、SyncAll、event、workspace 扩容……全部无效。因为真实机制是"**写丢了**（读触发的异步 fill 覆盖写）"——两者症状相同、修复方向相反。barrier 只能保证已有操作的顺序，无法修复"读后写同 line"这个操作本身的不安全性。
2. **转折点是两个实验**：① 300ms 忙等实验证伪了"mm2 读早了"（垃圾依旧 → 竞争在 mm1 内部）；② 去别名实验（写独立 scratch）一次确证根因。**假设驱动迭代太慢，观测驱动一击致命**。
3. **缺中间观测点**：前期只比对最终输出 vs 金标，把污染归咎于最后一级（mm2/matmul）。dump 执行后的 softmax buffer 发现垃圾**已经存在**（132416 元素）、与 weight_grad 坏行 99.2% 相关——上游定位才完成闭环。教训：多级流水的问题必须逐级 dump 中间数据。
4. **BT=64 通过造成假象**：以为是多 block 轮转的布局数学错误（nzOffset/wsOutOffset 反复验算）。实际 BT=64 过是因为单 block 无核间 skew，布局数学本来就是对的。
5. **SyncAll 曾挂死**导致不信任硬件 barrier；实际是位置问题，放对位置后正常（虽不治病但排除了一个假设）。
6. in-place 别名**从一开始就知道**（记录在案"这是垃圾数据来源"），但没有推演到"读后写同 line = 丢写且 barrier 不可修"这层含义——直到排除法收窄才做去别名实验。**已知事实 ≠ 已知含义**。

## 五、遗留事项

- [ ] H=5102 形状 + int64 masked_target 变体验证（st_dump 需扩展参数）
- [ ] 官方 tests/st 全量 10 case 交付验收（mixed_tolerance_check.py）
- [ ] A2/A3 回归（注意：in-place 设计在其他 SoC 的 L2 fill 策略下可能一直潜伏，需重点回归；update-in-UB 改动影响所有 SoC 的 high-perf 分支）
- [ ] 上库前 code review：临时诊断代码已清理，st_dump 工具（/home/m00813309/st_dump，源 /tmp/st_dump.cpp）不入库，保留原始 ST 路径
- [ ] 性能回归确认（当前执行时间与修复前持平）

## 附：关键经验

- MTE2 读后 MTE3 写同 line = 丢写，barrier 不可修，必须时空分离
- GM→UB→GM 中转必须用 TBuf + 事件链，勿复用业务队列
- TQueBind 每迭代只能一轮完整生命周期
- DataCopyExtParams：GM 侧 stride 单位=字节，UB 侧=32B 块（权威先例：block_epilogue_streamk_fusion.h:150-160）
- LocalTensor::SetValue 需 PipeBarrier<PIPE_ALL> 才对后续 V 操作有序（S_V 事件不够，先例：determine_compute_sync_impl.h:42-43）
- BT_BOUNDARY=23296 → baseM/baseN 交换（128/128 ↔ 256/128）
