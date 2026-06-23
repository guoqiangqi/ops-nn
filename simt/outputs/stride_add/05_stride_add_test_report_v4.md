# stride_add 算子 TTK 上板测试报告 (v4)

## 1. 测试概述

| 项目 | 内容 |
|------|------|
| 算子名称 | stride_add |
| 测试版本 | v4（第4轮TTK测试） |
| 测试日期 | 2026-06-09 |
| 测试路径 | 上板测试（op_ttk_skill） |
| 硬件环境 | Ascend950PR（/dev/davinci0 存在） |
| CANN版本 | 9.0.0 |
| SOC版本 | ascend950 |
| 代码Commit | 6c8ac5e |
| 测试模式 | mode=all（黑盒+白盒+网络） |
| TTK版本 | 3.0.0 (Rev: 1771b48) |

## 2. 算子包信息

| 项目 | 内容 |
|------|------|
| 算子包路径 | /home/zhongheng/code/gen_simt_code/ops_math_skeleton/build_out/cann-950-ops-math_9.1.0_linux-x86_64.run |
| 安装路径 | /home/zhongheng/cann/cann-9.0.0/opp/built-in/ |
| 安装状态 | 已安装（跳过重复安装） |
| ASCEND_OPP_PATH | /home/zhongheng/cann/cann-9.0.0/opp |
| 验证产物 | stride_add_apt.py ✅ 存在 |

## 3. 环境配置

| 项目 | 内容 |
|------|------|
| 环境变量设置顺序 | source set_env.sh → export TORCH_DEVICE_BACKEND_AUTOLOAD=0 |
| TTK编译模式 | -b=false -d=true -c=true（SIMT算子不支持binary模式） |
| Random Seed | 42 |
| 进程模式 | proc-no-reuse |

## 4. 测试结果汇总

### 4.1 总体统计

| 测试类型 | 用例总数 | 通过数 | 失败数 | 通过率 |
|---------|---------|--------|--------|--------|
| 网络用例 | 13 | 13 | 0 | **100%** |
| 黑盒用例 | 128 | 128 | 0 | **100%** |
| 白盒用例 | 35 | 35 | 0 | **100%** |
| **合计** | **176** | **176** | **0** | **100%** |

### 4.2 精度验证详情

| 测试类型 | DYN_GOLD | CST_GOLD | BIN_GOLD | DYN_MEM | CST_MEM |
|---------|----------|----------|----------|---------|---------|
| 网络用例 | 100.0%（13/13） | 100.0%（13/13） | BIN_OFF | OK,OK（13/13） | OK,OK（13/13） |
| 黑盒用例 | 100.0%（128/128） | 100.0%（128/128） | BIN_OFF | OK,OK（128/128） | OK,OK（128/128） |
| 白盒用例 | 100.0%（35/35） | 100.0%（35/35） | BIN_OFF | OK,OK（35/35） | OK,OK（35/35） |

### 4.3 数据类型覆盖

| Dtype | 测试类型 | 用例数 | 通过率 |
|-------|---------|--------|--------|
| float32 | 黑盒+白盒+网络 | 多条 | 100% |
| float16 | 黑盒+白盒+网络 | 多条 | 100% |
| bfloat16 | 黑盒+白盒+网络 | 多条 | 100% |

## 5. 测试执行详情

### 5.1 网络用例（13条）

测试耗时约 250 秒。所有用例 DYN_GOLD 100%，CST_GOLD 100%，MEM 检查全部 OK。

| 用例名 | Dtype | Input Shape | Output Shape | DYN_GOLD | CST_GOLD | DYN_PERF(ms) | CST_PERF(ms) |
|--------|-------|-------------|--------------|----------|----------|--------------|--------------|
| net_test_001 | float16 | (1,4,7,7,16),(1,4,7,7,16) | (1,2,7,7,16) | 100% | 100% | 2.061 | 1.769 |
| net_test_002 | float32 | (8,8,1,1,16),(8,12,1,1,16) | (8,4,1,1,16) | 100% | 100% | 1.741 | 1.588 |
| net_test_003 | bfloat16 | (1,4,7,7,16),(1,4,7,7,16) | (1,2,7,7,16) | 100% | 100% | 1.916 | ~1.7 |
| net_test_004 | float16 | (1,4,56,56,16),(1,4,56,56,16) | (1,2,56,56,16) | 100% | 100% | 3.394 | 2.774 |
| net_test_005 | bfloat16 | (2,4,7,7,16),(2,4,7,7,16) | (2,2,7,7,16) | 100% | 100% | ~2.0 | ~1.7 |
| net_test_006 | float16 | (1,4,64,128,16),(1,4,64,128,16) | (1,2,64,128,16) | 100% | 100% | 4.45 | 3.902 |
| net_test_007 | float16 | (4,8,7,7,16),(4,8,7,7,16) | (4,4,7,7,16) | 100% | 100% | 2.325 | 2.102 |
| net_test_008 | bfloat16 | (4,4,7,7,16),(4,4,7,7,16) | (4,2,7,7,16) | 100% | 100% | ~2.0 | ~1.7 |
| net_test_009 | float32 | (2,8,14,14,16),(2,12,14,14,16) | (2,4,14,14,16) | 100% | 100% | 2.462 | 2.138 |
| net_test_010 | bfloat16 | (8,32,56,56,16),(8,32,56,56,16) | (8,16,56,56,16) | 100% | 100% | 56.066 | 54.868 |
| net_test_011 | float16 | (16,32,7,7,16),(16,32,7,7,16) | (16,16,7,7,16) | 100% | 100% | 5.718 | 5.198 |
| net_test_012 | float32 | (1,8,7,7,16),(1,8,7,7,16) | (1,2,7,7,16) | 100% | 100% | 2.086 | 1.816 |
| net_test_013 | float16 | (2,4,7,7,16),(2,4,7,7,16) | (2,1,7,7,16) | 100% | 100% | 2.022 | 1.826 |

### 5.2 黑盒用例（128条）

测试耗时约 27 分钟。所有 128 条用例 DYN_GOLD 100%，CST_GOLD 100%，MEM 检查全部 OK。

**覆盖维度**：
- **Dtype覆盖**：float32、float16、bfloat16
- **Shape覆盖**：从 (1,1,1,1,16) 到 (8,32,56,56,16)，涵盖 5D 张量各种尺寸
- **stride组合**：x1_stride=x2_stride（对齐stride）和 x1_stride≠x2_stride（非对齐stride）
- **数据域**：(-1,1) 标准范围、(-1.0,1.0) 浮点范围、(0,65504.0) fp16全值域、(0,3.4e+38) fp32全值域

### 5.3 白盒用例（35条）

测试耗时约 17 分钟。所有 35 条用例 DYN_GOLD 100%，CST_GOLD 100%，MEM 检查全部 OK。

**覆盖维度**：
- **单核/多核场景**：single_core_fp16/fp32、multi_core_fp32/bf16
- **tiling边界**：exact_threshold（恰好等于单核阈值）、above_threshold（超出阈值触发多核）
- **数据类型边界**：fp16_direct_add、fp32_direct_add（x1_stride=x2_stride 场景）
- **stride特殊值**：64bit_x1NStride（x1_stride 超大值）、offset_zero_full_stride
- **HW维度不规则**：irregular_HW_fp32（H*W*C0 非整除场景）
- **C0维度整除**：uintdiv_hwC0_784（HW*C0=784 整除）、uintdiv_c1Len_1（c1Len=1 整除）
- **prime整除场景**：uintdiv_prime_hwC0（HW*C0 为质数倍）

## 6. v3 → v4 关键改进

| 改进项 | v3状态 | v4状态 |
|--------|--------|--------|
| 算子包安装 | 需要安装 | 已安装，跳过重复安装 ✅ |
| 环境变量顺序 | set_env.sh 后手动覆盖ASCEND_OPP_PATH导致失败 | 严格按顺序设置，不再手动覆盖 ✅ |
| SIMT模式 | 未使用 -b=false | 始终使用 -b=false -d=true -c=true ✅ |
| 测试顺序 | 黑盒→白盒→网络 | 网络→黑盒→白盒（更高效） ✅ |
| 超时处理 | 无超时控制 | 添加 --proc-timeout=120 ✅ |

## 7. 测试结论

**stride_add 算子 v4 TTK 上板测试全部通过**：

- ✅ 网络用例：13/13 通过，精度 100%
- ✅ 黑盒用例：128/128 通过，精度 100%
- ✅ 白盒用例：35/35 通过，精度 100%
- ✅ 合计：176/176 通过，通过率 100%
- ✅ 内存检查：全部 OK
- ✅ 数据类型覆盖：float32、float16、bfloat16
- ✅ SIMT算子不支持binary模式，BIN_GOLD=BIN_OFF（预期行为）

**无失败用例，无超时用例，无精度异常。**

## 8. 附件信息

| 项目 | 路径 |
|------|------|
| 黑盒测试用例 | /home/zhongheng/code/gen_simt_code/outputs/stride_add/test_case/03_stride_add_blackbox_tse.csv |
| 白盒测试用例 | /home/zhongheng/code/gen_simt_code/outputs/stride_add/test_case/03_stride_add_whitebox_tse.csv |
| 网络测试用例 | /home/zhongheng/code/gen_simt_code/outputs/stride_add/test_case/03_stride_add_network_tse.csv |
| Golden脚本 | /home/zhongheng/code/gen_simt_code/outputs/stride_add/golden/golden.py |
| TTK日志目录 | /home/zhongheng/code/ops-test-kit/ttk-*.log |
| 测试报告 | /home/zhongheng/code/gen_simt_code/outputs/stride_add/05_stride_add_test_report_v4.md |