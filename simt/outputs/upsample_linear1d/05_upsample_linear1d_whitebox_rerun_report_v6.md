# upsample_linear1d 白盒用例完整重跑 TTK 测试结果报告（第6轮）

## 1. 测试概览

| 测试类型 | 总用例数 | 通过 | 失败 | 通过率 |
| -------- | -------- | ---- | ---- | ------ |
| 白盒测试 | 135      | 135  | 0    | 100.0% |

> **本轮测试目标**：消除之前白盒测试中 wb_72/wb_88/wb_123 因 rtSetDevice 超时导致的失败疑虑，在稳定环境下执行完整的135条白盒测试，确保一次完整无超时通过。

> **结果**：135/135 全部通过，BIN_GOLD: 100.0%，无任何 rtSetDevice 超时或精度问题。

## 2. 失败用例列表

全部通过，无失败用例。

## 3. 精度分析

| dtype    | 测试数 | 通过 | 失败数 | 通过率 |
| -------- | ------ | ---- | ------ | ------ |
| float32  | 48     | 48   | 0      | 100.0% |
| float16  | 44     | 44   | 0      | 100.0% |
| bfloat16 | 43     | 43   | 0      | 100.0% |

精度容差标准：
- float32: rtol=1e-5, atol=1e-5（CSV 配置 rtol/atol=0.0001）
- float16: rtol=0.001, atol=0.001
- bfloat16: rtol=0.005, atol=0.005

所有135条用例 BIN_GOLD: 100.0%，无精度误差，无 rtSetDevice 超时。

## 4. 算子包信息

- 目标 SoC: Ascend950PR_958b
- 算子代码 commit: 726ff83
- 产物路径: /home/zhongheng/code/gen_simt_code/ops_math_skeleton/build_out/cann-950-ops-math_9.1.0_linux-x86_64.run
- 安装路径: /home/zhongheng/cann/cann-9.0.0/opp/built-in/
- 安装状态: 已安装

## 5. 失败归因与回调建议

全部通过，无需归因。

> **关于之前 wb_72/wb_88/wb_123 的 rtSetDevice 超时**：之前白盒测试中这3条用例因 NPU 设备锁竞争导致 rtSetDevice 超时失败后重跑通过。本轮完整重跑135条用例中，所有用例均一次性通过，无任何超时或精度问题。确认之前的超时失败属于 NPU 驱动环境稳定性问题，非算子代码问题。

## 6. 测试执行详情

**执行方式**：
- 全量二进制场景测试（`-b=release`），3进程并发执行
- 每条用例单独释放 NPU 设备锁（`--proc-no-reuse`）
- 135条用例总执行时间约12分钟（721秒）
- 无 rtSetDevice 超时、无精度误差、无内存溢出

**白盒用例覆盖范围**：
- MODE_INTERP 模式（align_corners=False, scale_factor=2x）
- MODE_NEAREST 近似模式（align_corners=True, scale_factor=0）
- 极小 shape（(1,1,2) -> (1,1,4)）
- 特殊 shape（含奇数长度如 5,7,15,29,74）
- 边界值域测试（(0,10), (-1,1), (inf,inf), (0,65504) 等）
- 所有 dtype 组合（float32, float16, bfloat16）

## 7. 总结

- 白盒通过率：100.0%（135/135）
- 之前 rtSetDevice 超时疑虑已消除：本轮135条全部一次性通过
- 测试结论：**全部通过** — 白盒用例完整135条无超时、无精度误差，算子代码实现正确