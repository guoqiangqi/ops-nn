# MatMulV3 单核切K+AL1全载模板 待确认问题列表

## 技术架构问题

### Q1: Tiling Key组合策略
**问题：** 是否需要新增独立的Tiling Key组合，还是复用现有组合？

**现有选项：**
- `MAT_MUL_V3_AL1_FULLLOAD (1)` + `MAT_MUL_V3_SINGLE_CORE_SPLIT_K (2)` - 已存在但未实现
- 新增 `MAT_MUL_V3_SINGLE_CORE_SPLIT_K_AL1_FULLLOAD (7)` - 独立标识

**建议方案：** 复用现有组合，减少Tiling Key复杂度，在Kernel内根据tiling参数判断是否启用AL1全载优化

**开发回复：** 复用现有组合，即用`MAT_MUL_V3_AL1_FULLLOAD (1)` + `MAT_MUL_V3_SINGLE_CORE_SPLIT_K (2)`。
以防你不了解tilingkey拼接细节，我可以告诉你tilingkey的生成规则为：根据 `ASCENDC_TPL_UINT_DECL` 声明顺序，第二个参数为位宽（单位为bit），按声明顺序从低到高拼接。

---

### Q2: A矩阵转置场景支持
**问题：** AL1全载是否仅适用于A矩阵非转置场景？转置场景是否需要特殊处理？

**背景：**
- A矩阵转置时，数据布局不同，Nd2Nz参数需调整
- 参考 `mat_mul_l1_full_load.h` 中 `CopyInA1` 的处理逻辑

**需确认：** 新模板是否先仅支持非转置场景，后续再扩展？

**开发回复：**
先仅支持非转置场景，后续再扩展。需要在开发方案中预留后续扩展的空间。

---

### Q3: L1容量约束验证
**问题：** L1容量是否足够承载最大M×K场景？

**计算：**
- 当 M=256, K=4096, dtypeSize=2 (FP16): `256 × 4096 × 2 = 2MB`
- 910B L1容量约为 1MB-2MB，需验证是否足够

**需确认：**
- 如果L1容量不足，是否需要K方向分块载入A矩阵？
- 分块载入时，A矩阵的重复搬运如何处理？

**开发回复：** 
- 910B L1容量为512KB。
- 需要K方向分开载入A矩阵，这也是模板部分名称的来源，即**单核切K**部分，就是单核按照K方向切分载入A\B矩阵
- A矩阵不涉及重复搬运，A矩阵只会完整的搬运一次，第一次搬运`A[:, kIdx\*kTile:(kIdx+1)\*kTile]`第二次搬运`A[:, (kIdx+1)\*kTile:(kIdx+2)\*kTile]`，以此类推。


---

### Q4: Bias支持
**问题：** 新模板是否需要支持Bias？

**参考：** 
- 单核切K模板支持Bias（见 `mat_mul_sc_splitk_kernel.h:355-357`）
- AL1全载模板支持Bias（见 `mat_mul_l1_full_load.h:213-214`）

**建议：** 应支持Bias，在K首个切分块时设置Bias

**开发回复：** 应支持Bias，在K首个切分块时设置Bias。

---

### Q5: 原子操作API确认
**问题：** 输出C矩阵的原子操作具体使用哪个API？

**现有API：**
- `mm_.IterateAll(cGlobal[offsetC], atomicAddFlag)` - atomicAddFlag=true启用原子操作
- 需确认是否还有其他原子操作方式

**开发回复：**

- `mm_.IterateAll(cGlobal[offsetC], atomicAddFlag)`是高阶API的原子操作实现开关。
- 基础API可以使用SetAtomicAdd()和SetAtomicNone()用于控制原子（累加）操作的开、关，二者必须结合使用即在开启后必须手动关闭。

---

## 实现细节问题

### Q6: K方向切分粒度确定
**问题：** singleCoreK的具体值如何确定？

**需确认：**
- 根据L0A/L0B容量计算？
- 根据L1剩余容量计算？
- 是否有推荐的切分粒度（如128/256/512）？

**开发回复：**
- 可以参考下tiling中的DoSmallShapeTiling部分代码，可以用类似或者相同的切分粒度。
- 另外也考虑下自己设计一个切分逻辑。

---

### Q7: N方向分核策略
**问题：** 每核处理的N方向大小（nTile）如何确定？

**需确认：**
- nTile = ceil(N / numCore) ?
- 是否需要考虑对齐约束？
- 是否采用错峰策略避免原子操作冲突？

**开发回复：**
- 每个核处理的N方向大小为singleCoreN，多核间不切分MK仅切分N，单核内切分KN。nTile为一次搬运（L1内可以和其他输入一起放下的）的n分块
- singleCoreN = ceil(N / numCore)
- nTile尽可能考虑对齐约束，尽可能做到256B/512B对齐
- 不需要考虑错峰策略，当前模板循环方向上的原子操作没有地址冲突问题，具体可以参考伪代码中的CopyOut部分。

---

### Q8: A矩阵全载入L1的具体方式
**问题：** A矩阵从GM到L1的具体搬运方式？

**选项：**
1. 直接 `DataCopy(al1Local, aGlobal, nd2nzParams)` 
2. 使用 `TQue<QuePosition::A1, 1>` 管理队列

**需确认：**
- A矩阵格式（ND/NZ）如何处理？
- 是否需要Nd2Nz转换？
- TQue队列深度是否为1足够？

**开发回复：**
- 两种方式都可以实现。
- 数据从GM搬入到L1时需要Nd2Nz转换。
- 足够，A矩阵在L1上不开double buffer，B矩阵可以考虑开启。

---

### Q9: 数据类型支持范围
**问题：** 新模板支持哪些数据类型组合？

**参考：**
- 单核切K支持：FP16, FP32, BF16
- AL1全载支持：FP16, BF16

**需确认：**
- 是否支持HF32模式？
- 输出FP32时是否需要Vector核做Cast？

**开发回复：**
- 当前仅需要支持 输入：FP16/BF16；输出：FP16/BF16；输入输出数据类型保存一致。
- 由于在GM上做原子累加的数据类型为FP32，我们当前模板还需要用Vector核做Cast，即做FP32->BF16/FP16的cast
- 需要预留FP32的实现空间。

---

### Q10: 模板触发条件优先级
**问题：** 当满足多模板触发条件时，如何选择？

**场景：**
- M<=256, K>=4096, N>=4096 同时满足单核切K和AL1全载条件
- 是否需要与其他模板（如BL1全载）做优先级判断？

**开发回复：**优先级可以放在AL1全载模板后面，单核切K模板之前。

---

## 开发约束确认

### Q11: arch35代码隔离
**确认：** 新模板仅支持910B/910_93，不需要考虑arch35部分的代码实现

---

### Q12: 临时验证方式
**确认：** Tiling修改可先新增临时文件验证，后续再合并到源文件

---

---

## 新增问题（基于回复进一步澄清）- 2026-04-22

### Q13: 核内循环结构确认
**问题：** 根据Q3和Q7的回复，核内循环结构是否如下？

```cpp
// 核内伪代码
for (kIdx = 0; kIdx < kCnt; ++kIdx) {
    // 外层K循环：载入当前K块的A矩阵到L1（每个K块仅载入一次）
    CopyInA_kBlock(kIdx);  // A[:, kIdx*kTile:(kIdx+1)*kTile]
    
    for (nIdx = coreIdx; nIdx < nTileDim; nIdx += numCore) {
        // 内层N循环：处理该核负责的N分块
        CopyInB(kIdx, nIdx);
        Mmad(C, A, B);
        CopyOutC(kIdx, nIdx, atomicFlag);  // kIdx>0时启用原子操作
    }
}
```

**需确认：**
- 循环顺序是否正确（先K后N）？
- A矩阵每个K块载入L1后，在该K块的所有N循环中复用？

**开发回复：**
- 循环顺序时正确的
- 对的，这部分计算的的理论基础是分组矩阵乘法的基本原理。

---

### Q14: Vector核Cast流程确认
**问题：** 根据Q9回复，FP32累加后需要Cast到FP16/BF16，具体流程是什么？

**参考现有代码：**
- `mat_mul_sc_splitk_kernel.h:183-225` 中有 Cast32to16V220 实现
- 使用 workspace 存储中间FP32结果

**需确认：**
- C矩阵的FP32累加结果存储位置：workspace还是直接在GM？
- Cast流程：是否与单核切K模板相同（AIC计算→workspace→Vector Cast→输出GM）？


**开发回复：**
- C矩阵的临时累加结果存储到workspace上，为此需要申请一块workspace上的临时空间。参考单核切K模板的tiling实现。
- Cast流程与单核切K模板相同。

---

### Q15: nTile与innerLoopN关系确认
**问题：** nTile与innerLoopN的关系？

**理解：**
- singleCoreN = ceil(N / numCore)：每核处理的N方向总大小
- nTile：一次搬运的N分块大小（受L1容量约束）
- innerLoopN = ceil(singleCoreN / nTile)：每核内N方向的循环次数

**需确认：**
- 以上理解是否正确？
- nTile的具体计算方式（需要考虑哪些约束）？

**开发回复：**
- 以上理解是正确的，如果觉得参数命名有问题，可以做修改。
- nTile的具体计算方式可以考虑从基本块角度出发
    - nTile = baseN * stepN
    - nTile最好能够满足256B/512B对齐
    - baseN为在L0上做矩阵运算的基本块大小。必须32B对齐

---

### Q16: B矩阵L1存储策略
**问题：** Q8回复提到B矩阵可以考虑开启double buffer，具体如何实现？

**需确认：**
- B矩阵是否需要存储在L1？
- 如果B矩阵也走L1，是否需要与A矩阵竞争L1空间？
- double buffer的具体配置？

**开发回复：**
- B矩阵必须要从GM搬运到L1
- 需要和A矩阵、bias（如果有输入）竞争L1空间。
- 建议AB均分L1的空间，按照一半的L1大小分配单次搬运的数据量。
- double buffer是可以用TQue<QuePosition::B1, 2>配置一个队列，控制B在L1上的空间分配。也可以参考库上其他pingpong buffer的设计思路。

---

### Q17: 模板命名确认
**问题：** 最终模板命名是否为：

| 类名 | 文件名 |
|------|--------|
| `MatMulSingleCoreSplitKAL1FullLoadKernel` | `mat_mul_sc_splitk_al1_fullload_kernel.h` |
| `MatmulSingleCoreSplitKAL1FullLoadBlock` | `mat_mul_sc_splitk_al1_fullload_block.h` |

**需确认：**
- 命名是否符合仓库规范？
- 是否需要调整？

**开发回复：**
- 符合规范，暂时不需要调整
---

## 后续问题追加说明

后续开发过程中的任何问题都将在此文档后继续追加提问。

---

## 新增问题（基于TCubeTiling结构体约束）- 2026-04-22

### Q18: L1空间分配约束确认（参考官方文档）
**来源：** https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/900beta2/API/ascendcopapi/atlasascendc_api_07_0673.html

**官方约束公式：**

```
无bias场景: AL1Size + BL1Size <= L1_size
有bias场景: AL1Size + BL1Size + baseN * sizeof(Bias_type) <= L1_size
```

**非转置场景的AL1Size、BL1Size计算：**
```
AL1Size = baseM * baseK * depthA1 * sizeof(A_type)
BL1Size = CeilDiv(baseN, C0_size) * baseK * depthB1 * sizeof(B_type)
```

**问题：**
- 当前模板是否需要严格遵循此约束公式？
- Bias占用空间 `baseN * sizeof(Bias_type)` 是否需要额外考虑？
- 官方推荐的base块 `(128, 256, 64)` 是否适用于当前场景？

**开发回复：**
- 需要严格遵守该公式
- 需要额外考虑
- 适用当前场景，但是可能N方向的基本块有点小，有bias场景下可以考虑使用这个，无bias场景下可以考虑128，但是还是建议先参考DoSmallShapeTiling的实现，这个可以作为一个默认配置。

---

### Q19: depthA1/depthB1参数设置
**官方约束：**
```
stepM * stepKa * db = depthA1
stepN * stepKb * db = depthB1
```

其中db为L1是否开启double buffer（1不开启，2开启）。

**问题：**
- 当前模板A矩阵不开double buffer（db=1），所以 `depthA1 = stepM * stepKa`
- B矩阵可开double buffer（db=2），则 `depthB1 = stepN * stepKb * 2`
- stepM/stepN/stepKa/stepKb的具体值如何确定？

**开发回复：**
depthA1/B1表示A/B矩阵的基本块在L1上一共有多少块，先根据基本块大小和A/B在L1上能分配多少空间，算出最大的depthA1/B1，再进一步根据对齐约束等确认step*

---

### Q20: MDL模板补充约束
**官方MDL约束：**
```
Ka不全载时（Ka / baseK > stepKa），stepM = 1
Kb不全载时（Kb / baseK > stepKb），stepN = 1
kaStepIter % kbStepIter = 0 或 kbStepIter % kaStepIter = 0
```

其中：
```
kaStepIter = CeilDiv(singleCoreK, baseK * stepKa)
kbStepIter = CeilDiv(singleCoreK, baseK * stepKb)
```

**问题：**
- 当前模板K方向是切分载入的（非全载），是否需要遵循 `stepM = 1` 约束？
- kaStepIter和kbStepIter的倍数关系约束如何满足？

**开发回复：**
- 当前模板和MDL模板没关系，stepM可以=1或者=2，因为M<=256，M轴在核内不做切分，单次搬运一整个M方向的数据。

---

### Q21: BiasTable buffer约束
**官方约束：**
```
baseN * sizeof(Bias_type) < biasT_size
```

**问题：**
- biasT_size的具体大小是多少？
- 当前模板的baseN是否需要考虑此约束？

**开发回复：**
- 910B的biasT_size 为1KB
- 在有bias的情况下需要考虑

---

### Q22: C0_size确认
**官方定义：**
```
float数据类型的C0_size为8
half/bfloat16_t数据类型的C0_size为16
int8_t/fp8_e4m3fn_t/fp8_e5m2_t/hifloat8_t数据类型的C0_size为32
```

**问题：**
- FP16场景下C0_size=16，计算BL1Size时需要用 `CeilDiv(baseN, 16)`
- 当前模板是否需要考虑此对齐约束？

**开发回复：**
需要考虑此对齐约束。

---

### Q23: 性能调优推荐参数
**官方推荐：**
```
base块推荐(baseM, baseN, baseK)：(128, 256, 64)
dbL0A / dbL0B = 2
depthA1 / (stepM * stepKa) = 2
depthB1 / (stepN * stepKb) = 2
优先设置stepKa/stepKb使得K方向全载，再考虑M方向或N方向全载
```

**问题：**
- 当前模板K方向是切分载入，与"优先K方向全载"的推荐矛盾
- 是否需要调整参数策略？

**开发回复：**
不需要调整，当前模板为特化模板，不需要考虑官方的推荐策略。
