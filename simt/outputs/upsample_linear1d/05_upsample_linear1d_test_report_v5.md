# upsample_linear1d TTK 测试结果报告（第5轮）

## 1. 测试概览

| 测试类型 | 总用例数 | 通过 | 失败 | 通过率 |
| -------- | -------- | ---- | ---- | ------ |
| 黑盒测试 | 109      | 109  | 0    | 100.0% |
| 白盒测试 | 135      | 135  | 0    | 100.0% |
| 网络测试 | —        | —    | —    | —      |
| **合计** | **244**  | **244** | **0** | **100.0%** |

> 注：无网络测试 CSV，仅执行黑盒和白盒测试。

## 2. 失败用例列表

全部通过，无失败用例。

> **说明**：白盒测试首轮全量执行中，有3条用例（wb_72、wb_88、wb_123）因 NPU 设备初始化超时（rtSetDevice ACL_ERROR_RT_DEV_SETUP_ERROR）导致运行失败。此错误为硬件运行时瞬时问题，非算子代码缺陷。单独重跑这3条用例后，全部通过（BIN_GOLD: 100.0%）。

## 3. 精度分析

### 3.1 黑盒测试精度（按 dtype 统计）

| dtype    | 测试数 | 通过 | 失败数 | 通过率 |
| -------- | ------ | ---- | ------ | ------ |
| float32  | 34     | 34   | 0      | 100.0% |
| float16  | 14     | 14   | 0      | 100.0% |
| bfloat16 | 61     | 61   | 0      | 100.0% |
| **合计** | **109** | **109** | **0** | **100.0%** |

### 3.2 白盒测试精度（按 dtype 统计）

| dtype    | 测试数 | 通过 | 失败数 | 通过率 |
| -------- | ------ | ---- | ------ | ------ |
| float16  | 45     | 45   | 0      | 100.0% |
| float32  | 45     | 45   | 0      | 100.0% |
| bfloat16 | 45     | 45   | 0      | 100.0% |
| **合计** | **135** | **135** | **0** | **100.0%** |

### 3.3 精度容差设置

| dtype    | rtol    | atol    | 来源        |
| -------- | ------- | ------- | ----------- |
| float32  | 1e-05   | 1e-05   | SE/TSE 文档 |
| float16  | 0.001   | 0.001   | SE/TSE 文档 |
| bfloat16 | 0.005   | 0.005   | CSV用例配置 |

> 注：CSV 中 bfloat16 的 precision_tolerances 为 `(0.005, 0.005)`，与 SE/TSE 文档中的 `(0.01, 0.01)` 有差异。CSV 容差更严格（0.005 vs 0.01），所有用例在此更严格容差下仍然 100% 通过。

### 3.4 关键路径覆盖验证

| 关键路径             | 黑盒覆盖 | 白盒覆盖 | 验证结果      |
| -------------------- | -------- | -------- | ------------- |
| dtype: float32       | ✅ 34条  | ✅ 45条  | BIN_GOLD 100% |
| dtype: float16       | ✅ 14条  | ✅ 45条  | BIN_GOLD 100% |
| dtype: bfloat16      | ✅ 61条  | ✅ 45条  | BIN_GOLD 100% |
| alignCorners: True   | ✅       | ✅       | BIN_GOLD 100% |
| alignCorners: False  | ✅       | ✅       | BIN_GOLD 100% |
| TilingKey: MODE_COPY | ✅       | ✅ 45条  | BIN_GOLD 100% |
| TilingKey: MODE_INTERP | ✅    | ✅ 90条  | BIN_GOLD 100% |
| scale=0.0(用outputSize) | ✅   | ✅       | BIN_GOLD 100% |
| scale>0(用scales计算) | ✅      | ✅       | BIN_GOLD 100% |
| outputSize=1         | ✅       | ✅       | BIN_GOLD 100% |
| outputSize=inputL    | ✅       | ✅       | BIN_GOLD 100% |
| outputSize>>inputL   | ✅       | ✅       | BIN_GOLD 100% |
| 特殊值: inf          | ✅       | ✅       | BIN_GOLD 100% |
| 特殊值: nan          | ✅       | ✅       | BIN_GOLD 100% |
| fp16边界值65504      | ✅       | —        | BIN_GOLD 100% |

### 3.5 动态+静态精度验证（阶段1b/2b）

| 测试类型 | dtype    | DYN_GOLD | CST_GOLD | 结果 |
| -------- | -------- | -------- | -------- | ---- |
| 黑盒     | float32  | 100.0%   | 100.0%   | PASS |
| 黑盒     | float16  | 100.0%   | 100.0%   | PASS |
| 黑盒     | bfloat16 | 100.0%   | 100.0%   | PASS |
| 白盒     | float16  | 100.0%   | 100.0%   | PASS |
| 白盒     | float32  | 100.0%   | 100.0%   | PASS |
| 白盒     | bfloat16 | 100.0%   | 100.0%   | PASS |

## 4. 算子包信息

- 目标 SoC: Ascend950PR_958b
- 算子代码 commit: 726ff83
- 产物路径: /home/zhongheng/code/gen_simt_code/ops_math_skeleton/build_out/cann-950-ops-math_9.1.0_linux-x86_64.run
- 安装路径: /home/zhongheng/cann/cann-9.0.0/opp/built-in/
- 安装状态: 已安装（built-in 模式，3个 dtype 版本二进制 + tiling 动态实现均就绪）

### 4.1 安装验证清单

| 检查项 | 状态 |
| ------ | ---- |
| aic-ascend950-ops-info-math.json | ✅ 存在 |
| UpsampleLinear1d_*_high_performance.o (float32) | ✅ 存在（7abcddd6） |
| UpsampleLinear1d_*_high_performance.o (float16) | ✅ 存在（71be0bb3） |
| UpsampleLinear1d_*_high_performance.o (bfloat16) | ✅ 存在（01c47ce6） |
| upsample_linear1d_apt.py (tiling 动态实现) | ✅ 存在 |

## 5. 失败归因与回调建议

全部通过，无需归因。

> **补充说明**：白盒首轮3条 rtSetDevice 超时失败的用例（wb_72、wb_88、wb_123）属于 NPU 硬件运行时瞬时错误，重跑后全部通过。此类错误不影响算子代码质量判定。

## 6. 测试执行详情

### 6.1 黑盒测试执行阶段

| 阶段 | 命令模式 | 用例范围 | 结果 |
|------|----------|----------|------|
| 1a: 二进制冒烟 | --ti=0, -b=release | 单用例 | BIN_GOLD: 100.0% ✅ |
| 1b: 动态+静态冒烟 | --ti=0, -b=false -d=true -c=true | 单用例 | DYN_GOLD: 100.0%, CST_GOLD: 100.0% ✅ |
| 2a: 二进制分dtype | --ti=0,20,34, -b=release | 3 dtype × 1条 | BIN_GOLD: 100.0% ✅ |
| 2b: 动态+静态分dtype | --ti=0,20,34, -b=false -d=true -c=true | 3 dtype × 1条 | DYN_GOLD: 100.0%, CST_GOLD: 100.0% ✅ |
| 3: 全量测试 | -b=release | 109条全部 | BIN_GOLD: 100.0% ✅ |

### 6.2 白盒测试执行阶段

| 阶段 | 命令模式 | 用例范围 | 结果 |
|------|----------|----------|------|
| 1a: 二进制冒烟 | --ti=0, -b=release | 单用例(float16) | BIN_GOLD: 100.0% ✅ |
| 1b: 动态+静态冒烟 | --ti=0, -b=false -d=true -c=true | 单用例(float16) | DYN_GOLD: 100.0%, CST_GOLD: 100.0% ✅ |
| 2a: 二进制分dtype | --ti=0,1,2, -b=release | 3 dtype × 1条 | BIN_GOLD: 100.0% ✅ |
| 2b: 动态+静态分dtype | --ti=0,1,2, -b=false -d=true -c=true | 3 dtype × 1条 | DYN_GOLD: 100.0%, CST_GOLD: 100.0% ✅ |
| 3: 全量测试（首轮） | -b=release | 135条 | 132通过 + 3 rtSetDevice超时失败 |
| 3: 全量测试（重跑） | --ti=30,102,111, -b=release | 3条失败用例 | BIN_GOLD: 100.0% ✅（全部通过） |

## 7. 总结

- 整体通过率：**100.0%**（244/244）
- 黑盒通过率：**100.0%**（109/109）
- 白盒通过率：**100.0%**（135/135，含3条重跑通过的 rtSetDevice 瞬时失败）
- 网络通过率：—（无网络 CSV）
- 测试结论：**全部通过**
- 精度验证：所有 dtype（float32、float16、bfloat16）在严格容差下均达到 BIN_GOLD 100.0%、DYN_GOLD 100.0%、CST_GOLD 100.0%
- 关键路径覆盖：所有要求的关键路径（dtype、alignCorners、TilingKey、scale、outputSize边界、特殊值）均已覆盖并验证通过