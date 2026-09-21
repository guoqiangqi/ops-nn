# scaleAB scale-NZ 双 bit 混合布局 — 评审（Reviewer）验收报告

- 评审日期：2026-09-17
- 评审者：Lead（评审 + 验收，多 agent 分工：Agent A 实现 / Agent B 构建部署回归 / Agent C 测速与受控重放）
- 被审对象：分支 `feat/qbmm_v4_scaleab_scale_nz`，commit `55512ac809`（基线 6c71160517）
- 判定：**PASS**

## 0. 验收评测要求（任务原文，逐条核对）

| # | 验收项 | 结果 |
|---|---|---|
| 1 | 双 bit 独立控制（IS_SCALEA_NZ/IS_SCALEB_NZ），4 种组合全支持 | ✅ 代码 + kernelList 证据 |
| 2 | 混合布局合法化：移除 CheckScaleAbParams 一致性拒绝，保留 per-format canonical 4D 校验 | ✅ tiling + aclnn v5 双端 |
| 3 | 回归 3 case 全 PASS（重编重部署 host so + OPP 两处源同步，先备份） | ✅ 全 PASS |
| 4 | 混合布局测速 m=512 n=4096 k=36864，--seed 20260917 跑 5 次，记录原始 DYN_PERF + 时间戳 | ✅ 5 发齐全 |
| 5 | 与双 ND（253.1us 中位）/ 双 NZ（215.7us 中位）三方对照 | ✅ |
| 6 | 受控重放逐位一致硬证据（md5 相同） | ✅ 三布局 md5 一致 + np.array_equal |
| 7 | 精度说明：bf16+0.001 门限 FAIL 属大 K 固有，如实记录 | ✅ 未掩盖 |
| 8 | 一个 commit（中文 message），不 push，不改 CMakeLists，OPP 覆盖先备份（.bak_scale_nz2） | ✅ |
| 9 | 仓库既有 case 不动；临时 CSV 放 /tmp | ✅ |

## 1. 双 bit 编码位置/值

tiling key 位布局（CANN 9.1.0 FastEncodeTilingKeyDirect，DECL 顺序 LSB 起）：
`TRANS(bit0-1) + QUANT_TYPE(bit2-5) + OPTION_ATTRS(bit6-7) + WEIGHTNZ(bit8) + KERNEL_TEMPLATE_TYPE(bit9-12) + SCALEA_NZ(bit13) + SCALEB_NZ(bit14)`

| 布局 | 宏值 | key |
|---|---|---|
| 双 ND（weight NZ 基准） | SA=0,SB=0 | 273 |
| scaleA ND + scaleB NZ（混合） | SA=0,SB=1 | 16657 (0x4111) |
| scaleA NZ + scaleB ND | SA=1,SB=0 | 8465 |
| 双 NZ | SA=1,SB=1 | 24849 (0x6111) |

（weight ND 时基值 17；全 ND 回归 case 实测 key=17，与改动前一致。）

## 2. 回归三 case（独立复核）

| case | 结果 | key | block | DYN_PERF(us) | mere/mare |
|---|---|---|---|---|---|
| scaleAB_e4m3_e4m3_quant_nd_400_448_448 | PASS | 17 | 28 | 4.644 | 3.33e-07 / 0.0345 |
| scaleAB_e4m3_e4m3_quant_nz_20250416 | PASS | 273 | 28 | 4.804 | 3.67e-08 / 0.0118 |
| scaleAB_e4m3_e4m3_scalenz_quant_nz | PASS | 24849 | 28 | 4.912 | 1.27e-07 / 0.0119 |

部署证据：3 个改动 kernel 文件 repo/built-in/vendors 三处 md5 一致；host so 部署后 == build/libophost_nn.so（a713b443…），旧 so/源均备份 .bak_scale_nz2。

## 3. 混合布局测速（K=36864，--seed 20260917，5 发原始值）

231.135 / 232.962 / 231.462 / 232.983 / 231.714 us（时间戳 03:59:53~04:06:24，key 恒 16657，block 32）

| 布局 | 中位数(us) | vs 混合 |
|---|---|---|
| 双 ND | 253.148 | 混合 **-8.47%** |
| 双 NZ | 215.690 | 混合 **+7.43%** |
| **混合（SA=ND+SB=NZ）** | **231.714** | — |

混合落于两基线之间（scaleA 保留 ND 重排开销、scaleB 享受 NZ 直传），符合预期。精度 5/5 仅精度 FAIL（mere 2.28e-6, mare 0.270），属大 K 累加对消 + bf16 门限固有现象（既有结论），未掩盖。

## 4. 受控重放逐位一致证据

同逻辑输入（x1/x2/scaleA 字节相同，scaleB 仅 ND→NZ 纯重排）下三布局 replay：

| 布局 | key | 输出 md5 |
|---|---|---|
| nd | 273 | 86e01126a060debb4231ba5a37a5e299 |
| nz | 24849 | 86e01126a060debb4231ba5a37a5e299 |
| mixed | 16657 | 86e01126a060debb4231ba5a37a5e299 |

md5 三者一致且与历史受控基线（evidence/*.npy）一致；np.array_equal（2097152 BF16 元素）全 True。结论：混合路径数值正确、与布局无关。

## 5. 过程备注

- case1（全 ND）key=17 而非任务描述的 273：273 是 weight-NZ 基准值，全 ND 无 bit8；17 与改动前一致（编码未变），任务描述性误差，非回归。
- 混合 case 输入生成需 --plugin qbmmv4_kernel_golden.py（ttk 内建 NZ 变换不认识 scale-NZ 排布，仓库 REVIEW.md 已记录此预期）；5 发计时均带 plugin，仅影响数据生成不影响 DYN_PERF。
- nz replay 首跑因 kernel_meta 遗留旧 key 产物 RTS_BINARY_FAILURE，已整体备份（未删除）后重编译恢复。
- opapi so（aclnn v5 端校验所在 lib）未重编部署：ttk kernel 模式不使用；aclnn_quant_matmul_v5.cpp 源码已改（本次提交内），如需 aclnn 模式验证需另行重编 libcust_opapi.so。

## 6. 判定

**PASS**。所有验收项达成，commit `55512ac809`（未 push）。
