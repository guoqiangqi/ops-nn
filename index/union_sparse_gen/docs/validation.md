# UnionSparseGen 验证记录

2026-11-09，正式目录独立构建，源码基于 ops-nn master
`d9d6daa3128b1e1b45828c98aa15f1742a6fd707`。A2 使用 Ascend910B/CANN 9.2.0，
A5 使用 Ascend950PR/CANN 9.2.0-beta.2。以下均为本版本实测；不代表所有 shape 的保证。

## 正确性

| 检查 | A2 | A5 |
|---|---|---|
| 完整 CPU/Meta/NPU pytest 集合 | 484 通过，0 失败/跳过 | 484 通过，0 失败/跳过 |
| ATK 26.9.8 精度，三个 int32 输出二进制一致 | 22 通过 | 22 通过 |
| ACLNN 示例，Y4/8/16/128 | 通过 | 通过 |
| 定向 memcheck / synccheck，分别 14 次调用 | 通过 | 通过 |
| 定向 initcheck，14 次调用 | 通过 | 受支持地址空间无错误；UB 不支持 |
| 定向 racecheck，14 次调用 | 未执行 | 通过 |

CPU 标杆独立计算集合与 membership；旧 mode 0 与冻结 c41 标杆一致。
覆盖无序/有序、两种尾部模式、W8/16/32、bit31、padding、有效长度、可选 KV 前缀和、
count 边界、分片及大 K。C++ host 契约单测实际执行 3 项并通过。
CSV 的 140 个 Qwen 规格只做 Meta shape/容量检查，最大输出 10,758,914,048 字节，未分配。
A3 `ascend910_93` 编译通过，没有 A3 实机结果。TorchAir 图模式未验收。

Ascend950PR/DT 的 UB 地址空间不支持 initcheck，参见
[官方工具说明](https://github.com/Ascend/mssanitizer/blob/master/docs/en/user_guide/mssanitizer_user_guide.md#632-enabling-uninitialization-check)。
工具仍输出的 12 条 UB 报告限定在经审查的共享状态标量读取位置；不视为 UB initcheck 通过。
没有屏蔽其他地址空间错误，也未为不支持的检查增加无效清零。

## 性能

固定 seed 20261109，Y4/W8/K512，random 和组内 overlap 两类合成输入。
外部流水线包含过滤、补尾部、排序和有序 Union；A2 使用精确 FP32 sort，A5 使用 int32 sort。
独立安装、固定输入 SHA、三个完整输出比较，warmup5/repeat50/每窗3组，完整正反窗口。
下表为正式调用每窗三组中位数的范围，单位 µs。

| Q / KV | 输入 | A2 外部流水线 → 融合 | A5 外部流水线 → 融合 |
|---|---|---|---|
| 16384 / 16384 | random | 3131–3189 → 1927–1938 | 3129–3188 → 2511–2519 |
| 16384 / 16384 | overlap | 2990–3000 → 1791–1799 | 2775–2807 → 2359–2365 |
| 2048 / 262144 | random | 758–797 → 321–323 | 2704–2709 → 394–395 |
| 2048 / 262144 | overlap | 788–814 → 289 | 751–756 → 333–334 |

相对清理前融合实现，主用例最大耗时增加为 A2 4.45%、A5 1.64%（含公共入口）；
相对 c41，真实 Y8 K512/513、small table、overlap 和 count129 五项旧路径守护的最大增加
为 A2 4.78%、A5 3.21%。均未在正反窗口确认超过 5% 的新增回退。
这些是有限规格的门槛结论，不表示每个 shape 都加速。

额外 Q2048/KV4194304 的清理前后性能窗口及唯一确认窗均受其他作业干扰，未计入结果。
该长域路径的正确性及定向安全检查通过；这里不发布其本轮性能结论。
Qwen 同规模合成数据不能代替真实模型 ID/count dump，真实 Y8 dump 也没有被改造成 Y128。
复测命令见[构建与调用](build_install_and_call.md)。

## A5 下游联调

GBSA 固定 PR15473 commit `2b5294c774d2f5ec8754229405c005e54da53efa`。
Q33/KV130/Y4/W8/K5、BF16、Q heads4/D128、PA128 非恒等页表：三个 Union 输出、
Metadata 与独立 CPU 标杆一致；attention 输出最大误差 0.0078148842，LSE 最大误差
4.7683716e-7，满足该下游既有 BF16 标准。参数为 mask_mode3/residual0、
is_consistent_topk=false、softmax_precision0。该结果不作为 A2 端到端验收。
