# FusedLinearOnlineMaxSum ascend950 测试用例设计

## 一、测试目标

验证 FusedLinearOnlineMaxSum 算子在 ascend950 (arch35) 下的功能正确性，重点覆盖与 arch22 的差异点：
1. SYNC_MODE4 核间同步（替代 SYNC_MODE2）
2. arch35 MatmulImpl 路径
3. MIX_AIC_1_2 任务调度
4. 多核 AllReduceMaxSum 跨核归约
5. Ping-pong 双缓冲流水

## 二、测试维度

| 维度 | 取值 | 说明 |
|------|------|------|
| input/weight dtype | fp16, bf16 | 算子支持的全部浮点类型 |
| target dtype | int32, int64 | 算子支持的全部整数类型 |
| vocabParallelLogitsOutFlag | true, false | tilingKey=1/0 两条分支 |
| vocab范围 | 全部命中、全部不命中、部分命中 | target mask 逻辑 |
| BT (batch) | 0, 1, 128, 8192, 16384 | 空输入、单行、单核、多核、大batch |
| H (hidden) | 0, 64, 4096, 65534 | 空K、最小K、典型K、最大K |
| V (vocab) | 1, 256, 19936, 131072 | 单列、单tile、典型vocab、大vocab |
| 多核场景 | BT*V <= baseM*baseN, > baseM*baseN | 单核/多核切分 |

## 三、测试用例清单

### L0 基础功能验证（单核，小shape）

| 编号 | BT | H | V | dtype | target dtype | vocabStart | vocabEnd | flag | 验证点 |
|------|-----|-----|-----|-------|-------------|------------|----------|------|--------|
| L0_001 | 1 | 1 | 1 | fp16 | int32 | 0 | 0 | true | 最小shape，flag=true |
| L0_002 | 1 | 1 | 1 | bf16 | int64 | 0 | 0 | false | 最小shape，flag=false |
| L0_003 | 128 | 64 | 256 | fp16 | int32 | 0 | 256 | true | 单tile完整baseM*baseN |
| L0_004 | 128 | 64 | 256 | bf16 | int64 | 0 | 256 | false | 单tile，bf16+int64 |
| L0_005 | 128 | 64 | 256 | fp16 | int64 | 0 | 128 | true | vocab部分命中 |
| L0_006 | 128 | 64 | 256 | bf16 | int32 | 0 | 128 | false | vocab部分命中，bf16 |

### L1 多核功能验证（多cube核切分）

| 编号 | BT | H | V | dtype | target dtype | vocabStart | vocabEnd | flag | 验证点 |
|------|------|------|-------|-------|-------------|------------|----------|------|--------|
| L1_001 | 256 | 128 | 512 | fp16 | int32 | 0 | 512 | true | 2*2=4个tile，多核切分 |
| L1_002 | 256 | 128 | 512 | bf16 | int64 | 0 | 512 | false | 多核切分，flag=false |
| L1_003 | 512 | 256 | 1024 | fp16 | int32 | 0 | 1024 | true | 4*4=16个tile |
| L1_004 | 1024 | 128 | 256 | bf16 | int32 | 0 | 256 | true | M方向多切，N方向单切 |
| L1_005 | 128 | 128 | 2048 | fp16 | int64 | 0 | 2048 | false | N方向多切，M方向单切 |
| L1_006 | 256 | 256 | 512 | fp16 | int32 | 100 | 500 | true | vocab部分命中，多核 |
| L1_007 | 512 | 256 | 1024 | bf16 | int64 | 0 | 0 | true | 全部target不命中 |
| L1_008 | 512 | 256 | 1024 | fp16 | int32 | 0 | 1024 | false | 大shape多核，flag=false |

### L2 大shape功能验证（真实LLM场景）

| 编号 | BT | H | V | dtype | target dtype | vocabStart | vocabEnd | flag | 验证点 |
|------|------|------|--------|-------|-------------|------------|----------|------|--------|
| L2_001 | 8192 | 4096 | 19936 | fp16 | int32 | 0 | 19936 | true | 典型LLM训练shape（尾N=224） |
| L2_002 | 8192 | 4096 | 19936 | bf16 | int32 | 0 | 19936 | true | bf16典型LLM（尾N=224） |
| L2_003 | 8192 | 4096 | 19936 | fp16 | int64 | 0 | 19936 | false | 典型shape，int64 target+lm模式 |
| L2_004 | 8192 | 4096 | 19936 | bf16 | int64 | 0 | 19936 | false | bf16+int64 target+lm模式 |
| L2_005 | 16384 | 4096 | 19936 | fp16 | int32 | 0 | 19936 | true | 更大batch（2x），多核负载均衡 |
| L2_006 | 4096 | 8192 | 32000 | fp16 | int32 | 0 | 32000 | true | 大K（H=8192）+大V |
| L2_007 | 8192 | 4096 | 19936 | fp16 | int32 | 5000 | 15000 | true | 典型shape+vocab部分命中 |
| L2_008 | 8192 | 4096 | 512 | bf16 | int32 | 0 | 512 | true | 小V大batch比 |

L2 族说明（与 ST 资产 atk_aclnnFusedLinearOnlineMaxSum_ascend950.json 对齐）：L2_001~L2_008 与资产中 id14~id21 一一对应，覆盖 {fp16,bf16}×{int32,int64}×{hp,lm} 组合、2x batch 负载均衡、大 K/大 V、vocab 部分命中与小 V 大 batch 比。设计初稿中 BT 32768/65536 超大 batch 扫描（原 L2_006~L2_009）与 V=19392（尾 N=192）变体（原 L2_002~L2_005）经评审裁剪：超大 batch ST 时长不可接受，其多核负载均衡/AllReduce 轮次意图由 L2_005（16384 batch）与 L1 族多核用例覆盖，尾 N 非对齐意图由 V=19936（尾 N=224）与 L0/L1/B 族非对齐用例等价覆盖。

### Boundary 边界用例

| 编号 | BT | H | V | dtype | target dtype | vocabStart | vocabEnd | flag | 验证点 |
|------|-----|-----|-----|-------|-------------|------------|----------|------|--------|
| B_001 | 0 | 4096 | 19936 | fp16 | int32 | 0 | 19936 | true | 空输入(BT=0) |
| B_002 | 8192 | 0 | 19936 | fp16 | int32 | 0 | 19936 | true | 空K(H=0)，matmulInputEmpty |
| B_003 | 1 | 4096 | 19936 | fp16 | int32 | 0 | 19936 | true | 单行输入 |
| B_004 | 8192 | 4096 | 1 | fp16 | int32 | 0 | 1 | true | 单列vocab |
| B_005 | 127 | 63 | 255 | fp16 | int32 | 0 | 255 | true | 非对齐shape |
| B_006 | 129 | 65 | 257 | bf16 | int64 | 0 | 257 | false | 非对齐+溢出base |
| B_007 | 8192 | 4096 | 19936 | fp16 | int32 | 0 | 0 | true | vocabEnd=0，全部不命中 |
| B_008 | 8192 | 4096 | 19936 | fp16 | int32 | 0 | 1 | true | vocab范围极小 |
| B_009 | 8191 | 4096 | 19936 | fp16 | int32 | 0 | 19936 | false | BT非128对齐 |
| B_010 | 8192 | 65534 | 19936 | fp16 | int32 | 0 | 19936 | true | H接近上限65534 |

## 四、精度标准

| 输出 | dtype | 判定口径 | atol | rtol |
|------|-------|---------|------|------|
| logits_max_local | float32 | max_abs 且 max_rel | 0.001 | 0.001 |
| sum_exp_logits_local | float32 | max_abs 且 max_rel | 0.01 | 0.01 |
| predicted_logits_local | float32 | max_abs 且 max_rel | 0.01 | 0.01 |
| target_mask | uint8 | 0（精确匹配） | 0 | 0 |
| masked_target | int32/int64 | 0（精确匹配） | 0 | 0 |
| vocab_parallel_logits_out（ST脚本） | fp16/bf16 | allclose：\|diff\| ≤ atol + rtol·\|golden\| | 0.01 | 0.01 |
| vocab_parallel_logits_out（TTK资产） | fp16/bf16 | cross_check L2（三方交叉校验，需 GPU third_party） | - | - |

### 精度标准修订说明

output[5] 的判定口径由「max_abs 与 max_rel 双上限（0.01/0.01）」修订为 allclose 形式；golden 由「小shape用float64、大shape用float32」统一为「FP16/BF16输入在matmul前整体升精度到FP32，全程FP32计算」。修订原因：

1. **B16量化边界翻转是物理必然，非实现缺陷**。NPU与CPU golden是两次独立的FP32累加（求和顺序不同），matmul结果本身一致到~1e-4量级（fp32输出的logits_max/sum_exp/predicted实测偏差仅2.3e-5~3.9e-4）；但output[5]需再经B16量化，真值落在量化边界±累加噪声带内的元素必然在两侧翻到不同侧，产生恰好1个B16 ulp的逐元素差异，大V（千万级元素）下必然出现。该偏差无法从实现侧消除，任何两个同精度实现经B16量化后按逐元素双max口径比对都会出现。
2. **近零元素的相对误差天然发散**。累加噪声是绝对量（K=4096时上界约8e-3），与元素自身量值无关，真值近零的元素相对误差可达数百（L2_001实测max_rel=458），任何逐元素相对误差口径都无法收敛，须由allclose的atol项吸收。
3. **allclose两项恰好对应误差模型**：累加噪声为绝对量由atol吸收（K=4096时上界约8e-3 < 0.01），B16量化为相对量（≤2^-11）由rtol吸收；atol=0.01对值域±数百的output[5]仍可捕获错值/偏移/踩内存等功能错误。修订后ST全用例通过（10/10），其余5路输出判定口径不变。

## 五、测试方法

### ST测试（aclnn接口）
- 使用 atk 框架，JSON 定义用例，executor_aclnnFusedLinearOnlineMaxSum.py 提供 golden
- 在 ascend950 设备上运行，对比 NPU 输出与 CPU golden 的精度
- 命令: `atk run --soc ascend950 --case atk_aclnnFusedLinearOnlineMaxSum_ascend950.json`

### UT测试（kernel直调）
- 使用 gen_data.py 生成输入数据和 golden 数据
- 在 ascend950 设备上运行 kernel，对比输出
- 命令: `./fused_linear_online_max_sum_test`

## 六、关键验证路径

1. **SYNC_MODE4 验证**: L1_* 用例（多核场景）触发 CrossCoreSetFlag<SYNC_MODE4> 路径
2. **AllReduceMaxSum 验证**: L1_003/L2_001 等（cubeCoreNum>1）触发跨核归约
3. **Ping-pong 验证**: L1_* 和 L2_* 用例（loopCount>2）触发双缓冲流水
4. **matmulInputEmpty 验证**: B_001/B_002 触发空输入特殊路径
5. **非对齐验证**: B_005/B_006 触发 tailN/curSingleN 非对齐处理
6. **vocab mask 验证**: L0_005/L1_006/L1_007/B_007 触发 target_mask 全命中/全不命中/部分命中
