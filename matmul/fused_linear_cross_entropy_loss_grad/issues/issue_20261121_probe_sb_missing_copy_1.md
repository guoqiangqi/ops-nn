# Issue: probe_regbase_vector SB（单缓冲）对照组列块拷贝缺失——"双缓冲劣化 2.1×"结论无效

- **编号**: issue_20261121_probe_sb_missing_copy_1
- **类型**: 穿刺工程实现缺陷（probe 独立工程，非主线代码缺陷；影响穿刺性能结论的可比性）
- **创建**: 2026-11-21（迭代三性能落地复核时发现并实证）
- **状态**: ✅ 已定位、已实证、已规避（迭代三按全工作量口径重新采信穿刺数据；主线无此缺陷）
- **算子**: fused_linear_cross_entropy_loss_grad（A5 / DAV_3510 / arch35）
- **环境**: 容器 w30038782（Ascend950PR_958b，CANN 9.0.1）；probe_regbase_vector（bisheng 直调工程）

## 现象与影响

probe_regbase_vector/RESULT.md §3 的两组核心结论中，**SB（BUFN=1）侧计时全部无效**：

1. RESULT.md 结论 3 的「tile 扫描：16×1024 较 16×512 提速 13.8%」——SB 各配置实际只完成了
   1/colCnt 的 P tile GM→UB 拷贝工作量（16×512 只拷 1/32、16×1024 只拷 1/16、8×2048 只拷 1/8），
   跨 tile 对比口径不一致，13.8% 数字无效；
2. RESULT.md 结论 4 的「TQue 双槽预取流水（DB）稳定劣化 2.1×」——DB 侧为全工作量（预取链每
   列块都有 Alloc+CopyIn+EnQue），SB 侧缺拷贝少做了 (colCnt−1)/colCnt 的 MTE2 读带宽（大 shape
   512MB softmax 读，SB 只读 16~64MB），"2.1× 劣化"实为 SB 少干活造成的假象，DB 负收益结论无效。

## 根因（代码级定位）

`probe_regbase_vector/op_kernel/prv_vec_kernel.asc` ProcessRowTile（本地/容器 md5 一致
c2525063a9122e11d70bbdcb0fc8e2d0）：

```cpp
LocalTensor<float> pPrefetch = inQueP_.template AllocTensor<float>();
CopyInPTile(pPrefetch, r0, rbe, 0);          // 仅拷入列块 0
inQueP_.EnQue(pPrefetch);

for (int32_t c = 0; c < colCnt; c++) {
    if constexpr (BUFN == 2) {
        if (c + 1 < colCnt) {                 // DB：每轮预取下一列块（全工作量 ✓）
            LocalTensor<float> pNext = inQueP_.template AllocTensor<float>();
            CopyInPTile(pNext, r0, rbe, c + 1);
            inQueP_.EnQue(pNext);
        }
        pTile = inQueP_.template DeQue<float>();
    } else {
        pTile = inQueP_.template DeQue<float>();  // SB：无 Alloc/CopyIn——c≥1 消费陈旧槽位数据 ✗
    }
    ...
}
```

SB 分支列块 c≥1 没有 `AllocTensor + CopyInPTile(c)`，`DeQue` 在 3510 TQue（非 global-manage
路径，mask=0）语义下对空队列返回同一槽位（不挂起），列块 1+ 在**上一个列块 0 的陈旧数据**上
计算并写出。正确性用例（4 case）均为 colCnt=1（V=256/cb=256、V=128/cb=128）未触发；性能
def dump（cb=512, V=16384, colCnt=32）虽经 verify_perf 校验 "PASS"，但属**假阴性**：大 V 下
softmax 幅值 ≈1/V ≈ 6.1e-5，远小于 fp16 容差下限 atol=1.95e-3，错数据也落在容差内。

## 复现证据（迭代三实测，2026-11-21 容器 NPU）

同一二进制 `build/probe_regbase`、correct 模式、colCnt=2（bt=64, V=256, cb=128）：

```
[verify][correct] bt=64 v=256 h=128
  [A(MemBase)]      matched_ratio=0.707520 max_abs=5.278158e-02 -> FAIL
  [B1(RegBase-same)] matched_ratio=0.707520 max_abs=5.278158e-02 -> FAIL
  [B2(RegBase-fused)] matched_ratio=0.707520 max_abs=5.278158e-02 -> FAIL
  [A vs B1] bitwise_identical=True diff_elems=0   # 三路径结构性同样错误 → 缺陷在公共 SB 列块循环
```

- 复现命令：`mkdir -p output_sb_cb128 && ./build/probe_regbase correct ./data/case1_normal
  ./output_sb_cb128 16 128 && python3 scripts/verify_result.py correct ./data/case1_normal
  ./output_sb_cb128`（run.sh 原 CB_MAP 全部 colCnt=1，需手动 cb=128 触发）。
- 反向佐证（容差假阴性机理）：对既有 perf def dump（SB、colCnt=32）重跑 verify_perf 为
  PASS（matched_ratio=1.000000、max_abs=9.77e-4 < atol）——数据幅值 ≪ 容差下限，校验无鉴别力。

## 有效性重划界（迭代三采信口径）

| 穿刺数据 | 有效性 | 说明 |
|---|---|---|
| A/B1/B2 同配置相对对比（SB 或 DB） | ✅ 有效 | 三路径同缺拷贝/同全工作量，VF 链开销差结论成立：B1 同构 +14~31%、B2 持平 → **Vector 路线定稿 MemBase、B2 备选（维持）** |
| **DB 组绝对耗时（全工作量）** | ✅ 有效 | 16×512=0.6824 / 16×1024=0.6606（−3.2%）/ 8×2048=0.6571ms → **cb 512→1024 提速 ~3%、扩列无收益（采信，迭代三落地 cb=1024）** |
| SB 组绝对耗时（colCnt>1） | ❌ 无效 | 只完成 1/colCnt 拷贝工作量 |
| "SB 较 DB 提速/DB 劣化 2.1×" | ❌ 无效 | 工作量不对等的假对比 |
| GEMM 负载均衡（perfgemm） | ✅ 有效 | 独立 kernel（prv_gemm_kernel），确定性双跑 md5 一致；轮转 +0% vs 连续 +55.2% 结论成立 |
| 大 shape A/B1 bitwise / B2 容差等价（correctness 4 case + 数值链） | ✅ 有效 | colCnt=1 正确性全 PASS，数值链结论不受影响 |

## 处置与规避

1. **主线无此缺陷**：主线 Vector 段（op_kernel/arch35/flceg_stage_vector.h）每 tile 均有
   `AllocTensor→DataCopyPad→EnQue→DeQue` 完整链路（对账 21/21 ST），本 issue 不影响主线交付。
2. 迭代三性能落地按上表重划界口径执行：cb=1024 落地依据改为 **DB 全工作量数据（~3%）**，
   不采信 "13.8%"；**双缓冲预取流水不采纳**（无正向实证收益——主线本就未实现流水，
   "负收益 2.1×" 数据无效后维持迭代二串行消费 + TQue 双槽已验证形态，见 DESIGN §3.9/§4.2 修订）。
3. probe RESULT.md 已追加「迭代三复核更正」章节声明数据有效性重划界（原文保留不删改）。

## 经验教训

- 穿刺工程也需覆盖 **colCnt>1 的正确性用例**（本工程 correct 用例全为 colCnt=1，恰好绕过缺陷路径）；
- **容差校验对"数据幅值 ≪ atol"的 shape 无鉴别力**（大 V softmax ~1e-4 vs atol ~2e-3）——性能
  case 的正确性抽查应选用幅值可鉴别的数据（或叠加 bitwise 对比 / 结构断言）；
- 计时 A/B 对比必须核对**两侧实际完成的搬运工作量**（数据量级与带宽反推是有效的健全性检查）。
