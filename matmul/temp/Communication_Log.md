# MatMulV3 单核切K+AL1全载模板 开发沟通记录

## 沟通记录格式说明
- 每次沟通按时间顺序记录
- 包含：时间、用户输入、Agent响应、关键决策、待办事项

---

## 沟通 #1 - 2026-04-22

### 用户输入
> 阅读这个文档，熟悉一下你的工作职责定位：昇腾算子开发Agent.md

### Agent响应
已阅读文档，确认角色定位为昇腾算子开发工程师Agent，核心职责包括：
1. 算子开发全流程（需求分析→算法设计→核函数实现→算子注册→框架集成→性能调优）
2. 硬件架构认知（达芬奇架构、多级存储、Ascend 310/910芯片特性）
3. 工具链掌握（CANN、Ascend C、ATC、AOE、HCCL等）
4. 性能优化（计算/内存/通信瓶颈分析优化）

### 关键决策
- 确认工作角色定位
- 准备开始算子开发工作

---

## 沟通 #2 - 2026-04-22

### 用户输入
> 阅读Matmulv3_singlecore_split_k_fullload.md，了解你接下来需要开发的任务，阅读文档后，请在matmul/temp目录下生成一个更加详细的算子模板设计文档，明确算子的交付范围和交付件（即要交付哪部分代码）。你可以尽可能使用clangd的索引来进行资料检索。如果有任何方案上不明确的地方可以将问题同样保留到本地临时文件然后咨询我

### Agent响应
1. 阅读任务需求文档
2. 搜索并阅读参考代码：
   - `mat_mul_sc_splitk_kernel.h` - 单核切K模板
   - `mat_mul_l1_full_load.h` - AL1全载模板
   - `matmul_v3_base_tiling.cpp` - Tiling实现
   - `mat_mul_sc_splitk_block.h` - Block参数管理
   - `mat_mul_v3.cpp` - Kernel入口
   - `mat_mul_v3_tiling_key.h` - Tiling Key定义
3. 生成两份文档：
   - `MatmulV3_SingleCore_SplitK_AL1FullLoad_Design.md` - 详细设计文档
   - `Pending_Questions.md` - 待确认问题列表

### 生成的交付件清单

**新增文件（待开发）：**
| 文件 | 说明 |
|------|------|
| `mat_mul_sc_splitk_al1_fullload_kernel.h` | Kernel实现 |
| `mat_mul_sc_splitk_al1_fullload_block.h` | Block实现 |

**需修改文件：**
| 文件 | 说明 |
|------|------|
| `mat_mul_v3.cpp` | 添加模板分支 |
| `mat_mul_v3_tiling_key.h` | 可能需新增Key |
| `matmul_v3_base_tiling.cpp` | Tiling策略 |

### 关键决策
- 算法方案：A矩阵全载入L1，仅搬运一次，核内按K方向切分
- 分核策略：按N方向分块，每核处理 ceil(N/(numCore×nTile)) 个基本块

### 待确认问题（见Pending_Questions.md）
- Q1: Tiling Key复用还是新增？
- Q2: A矩阵转置场景是否支持？
- Q3: L1容量是否足够（256×4096×2=2MB）？
- Q4-Q10: 其他技术细节

---

## 沟通 #3 - 2026-04-22

### 用户输入
> 我现在将查阅你的问题，稍等下会回复。你现在需要新增一个处理事项，记录我们之间的每一次沟通内容，并保留到temp文件夹下，后续的问题也要如此

### Agent响应
创建沟通记录文件 `Communication_Log.md`，记录所有沟通内容

### 关键决策
- 建立沟通记录机制，确保信息追溯

### 待办事项
- 用户正在查阅待确认问题，等待回复后继续开发

---

## 文件索引

| 文件 | 路径 | 说明 |
|------|------|------|
| 设计文档 | `matmul/temp/MatmulV3_SingleCore_SplitK_AL1FullLoad_Design.md` | 详细设计方案 |
| 待确认问题 | `matmul/temp/Pending_Questions.md` | Q1-Q10待确认 |
| 沟通记录 | `matmul/temp/Communication_Log.md` | 本文件 |

---

---

## 沟通 #4 - 2026-04-22

### 用户输入
> 回复以刷新到问题的文档中，看下还有什么其他问题或者不清楚的地方。后续开发过程中的任何问题都可以在这个文档后继续提问。

### Agent响应
1. 确认用户已在Pending_Questions.md中回复了Q1-Q10所有问题
2. 分析回复内容，提出进一步澄清问题Q13-Q17

### 关键决策（从用户回复中确认）

| 问题 | 决策 |
|------|------|
| Q1 | Tiling Key复用现有组合：`MAT_MUL_V3_AL1_FULLLOAD (1)` + `MAT_MUL_V3_SINGLE_CORE_SPLIT_K (2)` |
| Q2 | 先仅支持A矩阵非转置场景，预留扩展空间 |
| Q3 | L1容量512KB，需K方向分块载入A矩阵；A矩阵不重复搬运（每个K块载入一次） |
| Q4 | 支持Bias，在K首个切分块时设置 |
| Q5 | 高阶API: `IterateAll(cGlobal, atomicAddFlag)`；基础API: `SetAtomicAdd()/SetAtomicNone()` |
| Q6 | 参考DoSmallShapeTiling，可自己设计切分逻辑 |
| Q7 | singleCoreN = ceil(N/numCore)；nTile考虑256B/512B对齐；不需要错峰策略 |
| Q8 | Nd2Nz需转换；TQue深度1足够；B矩阵可考虑double buffer |
| Q9 | 当前仅支持FP16/BF16输入输出一致；需Vector核Cast（FP32→FP16/BF16）；预留FP32空间 |
| Q10 | 优先级在AL1全载后，单核切K前 |

### 新增待确认问题
- Q13: 核内循环结构确认（先K后N？）
- Q14: Vector核Cast流程确认
- Q15: nTile与innerLoopN关系确认
- Q16: B矩阵L1存储策略
- Q17: 模板命名确认

### 待办事项
- 等待用户回复Q13-Q17后开始编码实现

---

---

## 沟通 #5 - 2026-04-22

### 用户输入
> 回复已更新，看下是否还有其他问题

### Agent响应
确认Q13-Q17全部回复，所有关键问题已澄清，准备开始编码实现

### 最终确认总结

| 类别 | 决策 |
|------|------|
| **Tiling Key** | 复用 `AL1_FULLLOAD(1) + SINGLE_CORE_SPLIT_K(2)` |
| **转置支持** | 先仅支持A非转置，预留扩展空间 |
| **L1空间** | 512KB，AB均分，A不开double buffer，B可开double buffer |
| **循环结构** | K外层→N内层，A矩阵每个K块载入后在N循环中复用 |
| **原子操作** | kIdx>0时启用，workspace存FP32累加结果 |
| **Vector Cast** | FP32→FP16/BF16，流程与单核切K模板相同 |
| **nTile计算** | nTile = baseN × stepN，256B/512B对齐 |
| **数据类型** | FP16/BF16输入输出一致，预留FP32空间 |
| **Bias** | 支持，K首个切分块时设置 |
| **触发优先级** | AL1全载后，单核切K前 |
| **命名** | 符合规范，无需调整 |

### 待办事项
- 开始编码实现 Kernel 和 Block 类
- 参考 `DoSmallShapeTiling` 实现 Tiling 策略
- 参考 `mat_mul_sc_splitk_kernel.h` 的 workspace 和 Cast 实现

---

---

## 沟通 #6 - 2026-04-22

### 用户输入
> 开发时还需要考虑bias在L1上的占用，可以参考https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/900beta2/API/ascendcopapi/atlasascendc_api_07_0673.html，查看高阶API的tiling结构体的一些常见约束

### Agent响应
1. 访问官方文档获取TCubeTiling结构体约束
2. 提取关键约束公式和参数要求
3. 新增Q18-Q23问题待确认

### 关键约束信息（来自官方文档）

**L1空间约束：**
```
无bias: AL1Size + BL1Size <= L1_size
有bias: AL1Size + BL1Size + baseN * sizeof(Bias_type) <= L1_size
```

**非转置场景计算：**
```
AL1Size = baseM * baseK * depthA1 * sizeof(A_type)
BL1Size = CeilDiv(baseN, C0_size) * baseK * depthB1 * sizeof(B_type)
```

**depth约束：**
```
depthA1 = stepM * stepKa * db (db=1不开启double buffer)
depthB1 = stepN * stepKb * db (db=2开启double buffer)
```

**MDL补充约束：**
```
Ka不全载时，stepM = 1
Kb不全载时，stepN = 1
kaStepIter % kbStepIter = 0（需为倍数关系）
```

**性能推荐：**
```
base块: (128, 256, 64)
dbL0A/dbL0B = 2
depth/(stepM*stepKa) = 2
```

### 新增待确认问题
- Q18: L1空间分配约束确认（Bias占用）
- Q19: depthA1/depthB1参数设置
- Q20: MDL模板补充约束
- Q21: BiasTable buffer约束
- Q22: C0_size确认
- Q23: 性能调优推荐参数

### 待办事项
- 等待用户回复Q18-Q23
- 根据约束公式设计L1空间分配策略

---

---

## 沟通 #7 - 2026-04-22

### 用户输入
> 已经回复了，请确认

### Agent响应
确认Q18-Q23全部回复，所有技术约束已澄清完毕，准备开始编码实现

### 最终技术参数确认

| 参数类别 | 确认值/约束 |
|----------|-------------|
| **base块** | 参考`DoSmallShapeTiling`，默认(128, 256, 64)，有bias可用，无bias考虑128 |
| **L1空间公式** | `AL1Size + BL1Size + baseN*sizeof(Bias_type) <= L1_size(512KB)` |
| **AL1Size** | `baseM * baseK * depthA1 * sizeof(A_type)` |
| **BL1Size** | `CeilDiv(baseN, C0_size=16) * baseK * depthB1 * sizeof(B_type)` |
| **depth计算** | 先算最大depthA1/B1，再确认step* |
| **stepM** | 可=1或=2（M<=256，M轴核内不切分） |
| **biasT_size** | 1KB，有bias时需考虑 `baseN*sizeof(Bias_type) < 1KB` |
| **C0_size** | FP16下=16，需考虑对齐 |
| **模板性质** | 特化模板，不遵循官方通用推荐策略 |

### 编码实现计划

| 步骤 | 内容 |
|------|------|
| 1 | 阅读`DoSmallShapeTiling`理解tiling切分逻辑 |
| 2 | 实现`mat_mul_sc_splitk_al1_fullload_block.h` |
| 3 | 实现`mat_mul_sc_splitk_al1_fullload_kernel.h` |
| 4 | 修改`mat_mul_v3.cpp`添加模板入口 |
| 5 | 实现tiling策略（临时文件验证） |
| 6 | 单元测试验证 |

### 待办事项
- 开始编码实现，有问题继续在Pending_Questions.md追加

---

**文档版本：** v1.4  
**最后更新：** 2026-04-22

---

## 沟通 #8 - 2026-04-22

### 用户输入
> 请开始编码实现。

### Agent响应
开始编码实现，完成以下工作：

1. **阅读参考代码：**
   - `matmul_v3_base_tiling.cpp:1348-1547` - DoSmallShapeTiling 切分逻辑
   - `mat_mul_sc_splitk_kernel.h` - 单核切K模板（完整阅读）
   - `mat_mul_l1_full_load.h` - AL1全载模板（完整阅读）

2. **新增文件：**
   - `mat_mul_sc_splitk_al1_fullload_block.h` - Block参数管理类
   - `mat_mul_sc_splitk_al1_fullload_kernel.h` - Kernel实现类

3. **修复问题：**
   - 在Block文件中添加BlockOffset结构体定义

### 关键实现要点

**Block类 (MatmulSingleCoreSplitKAL1FullLoadBlock)：**
- 核间按N方向分块，`params_.coreIdx = GetCurrentBlockIdx()`
- 核内按K方向切分，`params_.loopK = kCnt`
- 提供 `CalcAL1Offset(kIndex)` 计算A矩阵L1载入偏移
- 提供 `CalcGMOffset(kIndex, innerNIndex)` 计算B/C/Bias GM偏移

**Kernel类 (MatMulSingleCoreSplitKAL1FullLoadKernel)：**
- 继承单核切K模板结构
- 使用 `TQue<QuePosition::A1, 1>` 管理A矩阵L1队列
- `CopyInAL1(kIndex)` - 每个K块载入A矩阵到L1
- `ProcessKBlock()` - 处理单个K块（A在L1复用，B从GM载入）
- 使用workspace存储FP32中间结果，Vector核Cast

**循环结构：**
```cpp
for (j = 0; j < realRound; ++j) {      // N方向分核轮次
    for (kIndex = 0; kIndex < loopK; ++kIndex) {  // K方向切分
        CopyInAL1(kIndex);              // A矩阵K块载入L1
        for (innerNIndex = 0; innerNIndex < innerLoopN; ++innerNIndex) {
            // B矩阵载入，mmad计算，CopyOut（原子操作）
        }
    }
    UpdateBlockIndex();                 // 下一N分块
}
```

### 待办事项
- 修改 `mat_mul_v3.cpp` 添加模板入口
- 修改 `mat_mul_v3_tiling_key.h` 确认Tiling Key
- 实现Tiling策略（临时文件验证）
- 编译验证

---

**文档版本：** v1.6  
**最后更新：** 2026-04-22

---

## 沟通 #9 - 2026-04-22

### 用户输入
> 继续完成，可以在临时文件夹下记录你每次的修改

### Agent响应
完成入口修改和记录：

**修改内容详见：** `matmul/temp/Change_Log.md`

1. **修改 `mat_mul_v3.cpp`** - 添加include + 模板分支入口
2. **修改 `mat_mul_v3_tiling_key.h`** - 添加TPL_SEL模板选择
3. **修复编译错误** - BlockOffset引用 + A_TYPE_NEW定义顺序

### Tiling Key计算结果
```
LOADMODE = 1 (AL1_FULLLOAD)
SPLITCOREMODE = 2 (SINGLE_CORE_SPLIT_K)
TilingKey = 0x10021 = 65569
```

---

## 沟通 #10 - 2026-04-22

### 用户输入
> 继续实现tiling策略，编译之前先告知我你要编译的命令

### Agent响应
完成Tiling策略实现：

**修改内容详见：** `matmul/temp/Change_Log.md`

1. **修改 `matmul_v3_base_tiling.h`** - 添加函数声明
2. **修改 `matmul_v3_base_tiling.cpp`** - 添加实现 + DoSelectTiling调用
3. **修复编译错误** - dbL0c成员名 + AL1_FULL_LOAD枚举名

### Tiling策略关键逻辑
- 判断条件：M<=256, K>=4096, N>=4096, A非转置
- L1空间：扣除bias后A/B均分512KB
- base块：(128, 256/128, 64)
- singleCoreK：根据L1容量计算，按C0_size对齐
- 分核：按N方向，usedCoreNum = min(nCnt, aicNum)
- L1溢出时自动调整singleCoreK

### 待办事项
- 编译验证（需用户确认编译命令）

---

**文档版本：** v1.7  
**最后更新：** 2026-04-22

---

## 沟通 #9 - 2026-04-22

### 用户输入
> 继续完成，可以在临时文件夹下记录你每次的修改

### Agent响应
完成入口修改和记录：

**修改内容详见：** `matmul/temp/Change_Log.md`

1. **修改 `mat_mul_v3.cpp`**
   - 第29行添加include
   - 第288行添加模板分支入口

2. **修改 `mat_mul_v3_tiling_key.h`**
   - 第155行添加TPL_SEL模板选择

3. **修复编译错误**
   - BlockOffset重复定义：引用 `mat_mul_base_block.h` 中的定义
   - A_TYPE_NEW定义顺序：将using声明移到MatmulImpl之前

### Tiling Key计算结果
```
LOADMODE = 1 (AL1_FULLLOAD, 4bit)
SPLITCOREMODE = 2 (SINGLE_CORE_SPLIT_K, 8bit)
FIXOPTI = 0 (4bit)
MIXND2NZ = 1 (FALSE, 4bit)
SPECIALOPT = 0 (4bit)
FP32ADDMM = 0 (4bit)

TilingKey = 0x10021 = 65569 (十进制)
```

### 待办事项
- 实现Tiling策略（需要判断触发条件和参数计算）
- 编译验证
- 单元测试

---

**文档版本：** v1.6  
**最后更新：** 2026-04-22