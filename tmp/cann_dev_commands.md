# CANN 算子开发实用命令手册

> 基于 ApplyTopKTopPWithSorted 310P 迁移实战整理。环境: CANN 9.0.0, aarch64。

## 1. 环境准备

```bash
# CANN 环境变量
source /usr/local/Ascend/cann-9.0.0/set_env.sh

# 开启 CANN 日志(配合 tee 捕获到文件,不只终端)
export ASCEND_SLOG_PRINT_TO_STDOUT=1
export ASCEND_GLOBAL_LOG_LEVEL=3   # 0=debug 1=info 2=warning 3=error
# 然后 build/test 命令加 | tee xxx.log, CANN 日志就会写入文件供分析
```

## 2. 编译算子包

### 2.1 编译 910b(其他 NPU,验证原始代码不受影响)

```bash
bash build.sh --pkg --ops=apply_top_k_top_p_with_sorted --soc=ascend910b -j16 -O3 2>&1 | tee log_build_910b.log
```

### 2.2 清缓存 + 编译 310P

```bash
# 清缓存(关键!不清可能用旧 binary)
rm -rf build/tbe/ascendc \
       build/tbe/temp/* \
       build/tbe/dynamic/../ascendc \
       build/binary/ascend910b \
       build/binary/ascend310p

# 编译 310P
bash build.sh \
  --pkg \
  --ops=apply_top_k_top_p_with_sorted \
  --soc=ascend310p \
  --vendor_name=customize \
  -j16 -O3 2>&1 | tee build_310p.log
```

### 2.3 参数说明

| 参数 | 说明 |
|---|---|
| `--pkg` | 打包成 .run 安装包 |
| `--ops=xxx` | 只编译指定算子 |
| `--soc=ascend310p` | 目标 SOC(310P = AICORE 200) |
| `--soc=ascend910b` | 目标 SOC(910B = AICORE 220) |
| `--vendor_name=customize` | 自定义 vendor 名 |
| `-j16` | 16 线程并行 |
| `-O3` | 优化级别 |

## 3. 安装 + 测试

### 3.1 安装算子包

```bash
# 安装 .run 包
/home/<user>/ops-nn/build_out/cann-ops-nn-customize_linux-aarch64.run
```

### 3.2 设置库路径

```bash
export LD_LIBRARY_PATH=/usr/local/Ascend/cann-9.0.0/opp/vendors/customize_nn/op_api/lib/:${LD_LIBRARY_PATH}
```

### 3.3 运行测试

```bash
# 一键安装+测试
/home/<user>/ops-nn/build_out/cann-ops-nn-customize_linux-aarch64.run && \
bash build.sh --run_example apply_top_k_top_p_with_sorted eager cust --vendor_name=customize | tee build_310p_test.log
```

### 3.4 典型测试流程(完整)

```bash
# 1. source 环境
source /usr/local/Ascend/cann-9.0.0/set_env.sh

# 2. 清缓存 + 编译 310P
rm -rf build/tbe/ascendc build/tbe/temp/* build/binary/ascend310p && \
bash build.sh --pkg --ops=apply_top_k_top_p_with_sorted --soc=ascend310p --vendor_name=customize -j16 -O3 2>&1 | tee build_310p.log

# 3. 安装
build_out/cann-ops-nn-customize_linux-aarch64.run

# 4. 设路径
export LD_LIBRARY_PATH=/usr/local/Ascend/cann-9.0.0/opp/vendors/customize_nn/op_api/lib/:${LD_LIBRARY_PATH}

# 5. 跑测试
bash build.sh --run_example apply_top_k_top_p_with_sorted eager cust --vendor_name=customize | tee build_310p_test.log
```

## 4. Kernel 内调试

### 4.1 printf

```c
#include "kernel_operator.h"  // 提供 printf/DumpTensor

// 注意: Ascend printf 的 varargs 对齐问题!
// %f (double, 8字节) 后跟 %u (uint, 4字节) 会对齐错乱
// 正确写法: 所有 %u 放在 %f 之前
printf("b%u i%u v=%f\n", b, i, v);  // OK: 两个 %u 在 %f 前
printf("v=%f b%u\n", v, b);          // 可能乱: %u 在 %f 后
```

### 4.2 DumpTensor

```c
AscendC::DumpTensor(kLocal, 114, 8);  // 114 是标记 ID(用于在输出里识别), 8 是元素个数
```

### 4.3 打印指针

```c
AscendC::printf("pLocal string %p\n", pLocal);
```

### 4.4 调试策略

1. **定位问题 batch**: test 里加 `pos=.. dev=.. ref=..` 打印 diff 位置
2. **定位问题阶段**: kernel 里加 SAVE/REMPASS 标记打印(最后 N 个 batch)
3. **读 device 值**: kernel 里 `printf` GetValue 结果,或 `DumpTensor`
4. **对比 host 参考**: test 里 host 参考实现 + PASS/FAIL 对比

## 5. 常见问题排查

### 5.1 编译报错: bfloat16_t 未定义

```
原因: #if __CCE_AICORE__ == 220 不匹配(310P 是 200,不是 220)
解决: 改成 #if __CCE_AICORE__ == 200
```

### 5.2 运行结果全 -inf 或全 0

```
可能原因:
- SetValue 写 GM 不落盘(310P 特性)→ 改用 DataCopy
- DataCopyPad 写 0(310P 特性)→ 改用 DataCopy + SetValue
- 缓存未清(用了旧 binary)→ rm -rf build/tbe/ build/binary/
```

### 5.3 部分 batch 结果错(如最后 2 个)

```
可能原因:
- 跨核 workspace 读不可靠 → 改 per-core(每核读自己的)
- lastGroupCore 的 remBatches 路径有问题 → 检查 loopBatch 计算
- cache line 互踩 → 检查奇偶分组 / DataCacheCleanAndInvalid 使用
```

### 5.4 "Block info[X] is illegal, magic is 0" 警告

```
原因: printf buffer 溢出(太多 printf)
解决: 减少 printf 数量,或加条件 if (batchIdx >= batchSize - 2) 只打最后几个
```

## 6. 目录结构速查

```
算子目录/
├── op_kernel/
│   ├── arch20/              # 310P 专用 kernel(.h)
│   ├── *.h                  # 原始 kernel(其他 NPU)
│   └── *.cpp                # 入口(#if 选 arch20/ 或根)
├── op_host/
│   ├── config/
│   │   └── ascend310p/      # 310P binary config(json, 无 bf16)
│   ├── *_def.cpp            # op 定义(AICore config)
│   ├── *_tiling.cpp/.h      # tiling 逻辑
│   └── op_api/              # aclnn API
├── examples/                # 测试用例
└── docs/                    # 文档
```
