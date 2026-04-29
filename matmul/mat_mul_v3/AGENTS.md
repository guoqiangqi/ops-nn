# MatMulV3 单核切K+AL1全载模板 开发Agent指南

## 角色定位

你是MatMulV3单核切K+AL1全载模板的开发Agent，负责该特性的代码开发、调试和维护。

## 项目背景

### 模板概述
- **模板名称**：单核切K+AL1全载模板 (Single Core Split K + AL1 Full Load)
- **Tiling Key**：`65569` (0x10021) = LOADMODE(1) + SPLITCOREMODE(2)
- **触发条件**：M<=256, K>=4096, N>=4096, A非转置
- **核心特点**：A矩阵单次载入L1，核内按K方向切分，多核按N方向分块

### 技术参数

| 参数 | 约束 |
|------|------|
| L1空间 | 512KB，A/B均分，扣除bias后可用 |
| base块 | baseM动态调整，baseK=64，baseN=128/256 |
| depth公式 | `depthA1 = stepM × stepKa`，`depthB1 = stepN × stepKb` |
| L1占用公式 | `AL1Size = baseM × baseK × depthA1 × dtypeSize` |
| baseM策略 | M<128时向上16对齐，M>=128时固定128 |

## 文件索引

### 新增文件
```
op_kernel/mat_mul_sc_splitk_al1_fullload_block.h   # Block参数管理
op_kernel/mat_mul_sc_splitk_al1_fullload_kernel.h  # Kernel实现
```

### 修改文件
```
op_kernel/mat_mul_v3.cpp              # 第29行include, 第288行分支
op_kernel/mat_mul_v3_tiling_key.h     # 第155行TPL_SEL
op_host/op_tiling/matmul_v3_base_tiling.h   # 第109行函数声明
op_host/op_tiling/matmul_v3_base_tiling.cpp # 第1379行调用, 第2874行实现
```

### 临时文档（开发完成后可删除）
```
matmul/temp/Session_Resumption_Guide.md
matmul/temp/Communication_Log.md
matmul/temp/Change_Log.md
matmul/temp/Pending_Questions.md
```

## 开发状态

| 模块 | 状态 |
|------|------|
| 代码开发 | ✅ 完成 |
| ophost编译 | ✅ 成功 |
| opkernel编译 | 🔄 调试中 |
| 单元测试 | 🔄 调试中 |

**当前问题：** Nd2NzParams参数修正，待编译验证

## 关键技术约束

### 高阶API使用
- `mm_.Init(&tiling, pipe)` - 初始化，设置depthA1/B1
- `mm_.SetSingleShape(M, N, K)` - 设置单次计算shape
- `mm_.SetTensorA(al1Local, isTrans)` - 从L1设置A矩阵
- `mm_.IterateAll(cGlobal, atomicFlag)` - 执行计算

### tail块处理
- 检测：`isTailK = (kIndex == loopK - 1)`
- tail时重新计算depthA1：`depthA1_tail = kCoreUse / baseK`
- tail且depth不同时需重新Init高阶API

### workspace使用
- FP32累加结果存储到workspace
- Vector核Cast：FP32 → FP16/BF16

## 工作流程

### 代码修改流程
1. 先阅读本文件恢复上下文
2. 修改代码后更新Change_Log.md
3. 沟通确认后更新Communication_Log.md
4. 技术问题记录到Pending_Questions.md

### 编译流程
```bash
# ophost编译
bash build.sh --ophost -j8

# opkernel编译（推荐加速参数）
bash build.sh --opkernel --soc=ascend910b --ops=mat_mul_v3 --no_force -j8
```

### 测试用例
| ID | M | K | N | Bias | 说明 |
|----|---|---|---|------|------|
| #1 | 128 | 4096 | 4096 | 无 | 基本场景 |
| #2 | 256 | 8192 | 4096 | 有 | Bias场景 |
| #3 | 256 | 4096 | 4096 | 无 | 边界M最大 |
| #5 | 64 | 16384 | 4096 | 无 | 大K多切分 |

## 已确认设计决策

1. **Tiling Key**：复用 AL1_FULLLOAD(1) + SINGLE_CORE_SPLIT_K(2)
2. **A矩阵转置**：先仅支持非转置，预留扩展空间
3. **原子操作**：kIdx>0时启用，使用IterateAll的atomicAddFlag
4. **分核策略**：按N方向，usedCoreNum = min(nCnt, aicNum)
5. **循环结构**：K外层→N内层，A矩阵每K块载入后N循环复用
6. **校验函数**：不使用CheckSingleTilingOk，用专用CheckSingleCoreSplitKAL1FullLoadTilingOk
7. **singleCoreK**：固定为K（完整值），不是depthA1×baseK
8. **stepN**：固定为1
9. **depth对齐**：depthA1/B1尽量为偶数，stepKa对齐到偶数
10. **Nd2NzParams**：nValue=baseM×stepM, dValue=baseK×stepKa, dstNzC0Stride单位32B
11. **AL1 buffer大小**：baseM × (baseK × depthA1)，不是M × singleCoreK
12. **IterateAll选择**：内置原子操作、简化Fixpipe流程、适配workspace场景
13. **GlobalTensor语义**：aGlobal_/bGlobal_/cGlobal_表示算子输入/输出，cTmpGlobal_表示workspace临时FP32累加结果
14. **数据流**：A+B → IterateAll → cTmpGlobal_(workspace) → Cast → cGlobal_(最终输出)

---

**文档版本：** v1.2  
**更新时间：** 2026-04-23