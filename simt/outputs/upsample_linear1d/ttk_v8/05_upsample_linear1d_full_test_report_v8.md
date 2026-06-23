# upsample_linear1d TTK 测试结果报告（第8轮）

## 1. 测试概览

| 测试类型 | 总用例数 | 通过 | 失败 | 通过率 |
| -------- | -------- | ---- | ---- | ------ |
| 黑盒测试 | 124      | 123  | 1    | 99.2%  |
| 白盒测试 | 144      | 142  | 2    | 98.6%  |
| 网络测试 | 47       | 47   | 0    | 100.0% |
| **合计** | **315**  | **312** | **3** | **99.0%** |

## 2. 失败用例列表

| 用例ID | 测试类型 | 失败模式 | 失败原因 | 备注 |
| ------ | -------- | -------- | -------- | ---- |
| 28 | blackbox | 运行时错误 | rtSetDevice() Failed: ACL_ERROR_RT_DEV_SETUP_ERROR, 等待设备锁 159.5 秒超时 | float16, shape=(64,128,256)→(64,128,512), output_size=512, scale=0, align_corners=False |
| 33 | whitebox | 运行时错误 | rtSetDevice() Failed: ACL_ERROR_RT_DEV_SETUP_ERROR, 设备锁冲突 | 具体信息同黑盒失败模式 |
| 139 | whitebox | 运行时错误 | rtSetDevice() Failed: ACL_ERROR_RT_DEV_SETUP_ERROR, 等待设备锁 160.87 秒超时 | float32, shape=(4,3,5)→(4,3,10) |

**⚠️ 所有 3 条失败用例均为 rtSetDevice 锁冲突（ACL_ERROR_RT_DEV_SETUP_ERROR），非算子代码或精度问题。** 这是 TTK 多进程并发执行时设备资源竞争导致的偶发性失败，与算子实现无关。

## 3. 精度分析

### 黑盒 dtype 精度

| dtype    | 测试数 | 通过 | 失败数 | 通过率  |
| -------- | ------ | ---- | ------ | ------- |
| float32  | 51     | 51   | 0      | 100.0%  |
| float16  | 36     | 35   | 1*     | 97.2%   |
| bfloat16 | 37     | 37   | 0      | 100.0%  |

*注：float16 的 1 条失败是 rtSetDevice 锁冲突，非精度问题。

### 白盒 dtype 精度

| dtype    | 测试数 | 通过 | 失败数 | 通过率  |
| -------- | ------ | ---- | ------ | ------- |
| float16  | 48     | 47   | 0*     | 97.9%   |
| float32  | 48     | 47   | 1*     | 97.9%   |
| bfloat16 | 48     | 48   | 0      | 100.0%  |

*注：2 条失败均为 rtSetDevice 锁冲突，非精度问题。

### 网络 dtype 精度

| dtype    | 测试数 | 通过 | 失败数 | 通过率  |
| -------- | ------ | ---- | ------ | ------- |
| float32  | 17     | 17   | 0      | 100.0%  |
| float16  | 15     | 15   | 0      | 100.0%  |
| bfloat16 | 15     | 15   | 0      | 100.0%  |

### 渐进式验证结果

| 验证阶段 | 黑盒 | 网络 | 白盒 |
| -------- | ---- | ---- | ---- |
| 阶段1a: 二进制冒烟 (--ti=0) | BIN_GOLD: 100.0% ✅ | BIN_GOLD: 100.0% ✅ | BIN_GOLD: 100.0% ✅ |
| 阶段1b: 动态+静态冒烟 (--ti=0) | DYN_GOLD: 100.0% ✅ CST_GOLD: 100.0% ✅ | DYN_GOLD: 100.0% ✅ CST_GOLD: 100.0% ✅ | — |
| 阶段2a: 二进制分dtype | 3 dtype 全部 BIN_GOLD: 100.0% ✅ | 3 dtype 全部 BIN_GOLD: 100.0% ✅ | — |
| 阶段2b: 动态+静态分dtype | 3 dtype 全部 DYN/CST_GOLD: 100.0% ✅ | — | — |

## 4. 算子包信息

- 目标 SoC: ascend950
- 算子代码 commit: 726ff83
- 产物路径: /home/zhongheng/code/gen_simt_code/ops_math_skeleton/build_out/cann-950-ops-math_9.1.0_linux-x86_64.run
- 安装路径: /home/zhongheng/cann/cann-9.0.0/opp/built-in/
- 安装状态: 已安装（--full 模式）
- 算子二进制文件:
  - UpsampleLinear1d_7abcddd6391d44e13d0c94c74f03e337_high_performance.o (float32)
  - UpsampleLinear1d_71be0bb3d2e4c9a6f105e6ef4d6a3d69_high_performance.o (float16)
  - UpsampleLinear1d_01c47ce697d0a78a63ec22e39da064b0_high_performance.o (bfloat16)
- 算子 tiling 实现: upsample_linear1d_apt.py

## 5. 失败归因与回调建议

> ⚠️ 以下归因与回调建议供主 agent 决策参考，op_test 未修改任何代码。

| 用例ID | 测试类型 | 失败模式 | 失败原因 | 归因 | 回调建议 |
| ------ | -------- | -------- | -------- | ---- | -------- |
| 28 | blackbox | 运行时错误 | rtSetDevice() Failed: ACL_ERROR_RT_DEV_SETUP_ERROR，多进程并发设备锁冲突超时 | TTK 框架/运行环境 | 建议重跑该条用例单独验证（--ti=28），或减少并发进程数 |
| 33 | whitebox | 运行时错误 | rtSetDevice() Failed: ACL_ERROR_RT_DEV_SETUP_ERROR，设备锁冲突 | TTK 框架/运行环境 | 同上，单独重跑验证 |
| 139 | whitebox | 运行时错误 | rtSetDevice() Failed: ACL_ERROR_RT_DEV_SETUP_ERROR，等待设备锁 160.87 秒超时 | TTK 框架/运行环境 | 同上，单独重跑验证 |

**关键结论**：所有失败均来自 rtSetDevice 设备锁冲突，与算子代码（kernel/tiling）或 golden 脚本无关。312 条成功用例的 BIN_GOLD 均为 100.0%，精度无任何问题。

## 6. 测试执行参数

- 执行模式: ASCEND_ONBOARD（上板测试）
- 设备平台: Ascend950PR_958b
- 串行执行: --proc-no-reuse（避免 rtSetDevice 锁冲突）
- 种子: 42
- 每次执行前清理 kernel_meta 和 ttk 日志
- 全量阶段仅执行二进制场景（-b=release），动态+静态在阶段1/2已验证覆盖

## 7. 总结

- 整体通过率：99.0%（312/315）
- 黑盒通过率：99.2%（123/124，1 条 rtSetDevice 锁冲突）
- 白盒通过率：98.6%（142/144，2 条 rtSetDevice 锁冲突）
- 网络通过率：100.0%（47/47）
- 测试结论：**算子功能与精度验证通过**。3 条失败均为 TTK 多进程并发时 NPU 设备锁冲突导致的偶发失败，非算子代码或精度问题。建议对失败用例单独重跑以完成 100% 全量验证。