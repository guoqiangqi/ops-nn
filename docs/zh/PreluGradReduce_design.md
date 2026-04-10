【社区任务】PreluGradReduce 算子设计文档
## 一、需求背景


### 1.1 需求来源


通过社区任务完成开源算子贡献，基于**Ascend C**重写昇腾内置**PReluGradReduce**算子，实现与 TBE 版本功能、精度、性能对齐的算子开发。


### 1.2 背景介绍


#### 1.2.1 TBE 算子源码路径


- kernel 实现：`/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/impl/dynamic/`

- 算子原型：`/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_proto/inc/`

- 算子信息库：`/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/config/ascend910b`


#### 1.2.2 PreluGradReduce 算子现状分析


##### 1.2.2.1 TBE 算子支持的数据类型和数据格式


- 输入 / 输出数据类型：float16、float32、int32

- 索引 / 参数类型：匹配主算子约束

- 数据排布格式：ND

- 不支持：int64、double、广播操作


##### 1.2.2.2 TBE 算子实现描述


1. 功能概述：PreluGradReduce 用于**PRelu 反向传播梯度归约计算**，完成梯度聚合与结果输出。

2. 实现逻辑：基于 TBE 动态 shape 框架，采用 UB 切分、数据分块、核间调度完成归约计算。

3. 分支逻辑：按数据类型、输入 shape 动态选择计算分支。

4. 空间策略：按 UB 容量与数据字节数切分缓存，保障数据搬运与计算并行。


##### 1.2.2.3 TBE 算子实现流程图


主流程（Host 侧）：参数初始化→硬件参数获取→对齐计算→分支判断→GM 张量分配→调用 Kernel
Kernel 侧流程：UB 分配→数据搬入→梯度计算→归约累加→数据搬出→UB 释放


----


## 二、需求分析


### 2.1 外部组件依赖


无特殊外部组件依赖，基于 CANN 指定版本、Ascend C 开发环境。


### 2.2 内部适配模块


适配 Aclnn 接口、图模式调用；支持**动态形状（Dynamic Shape）**、**动态秩（Unknown Rank）**；兼容上层训练 / 推理框架。


### 2.3 需求模块设计


#### 2.3.1 Ascend C 算子原型


| 名称 | 类别 | format | dtype | shape | 介绍 |
| ------ | ------ | ------ | ------ | ------ | ------ |
| grad_output |输入| ND | float16/float32/int32 | all | 输出梯度 |
|x | 输入 | ND | float16/float32/int32 | all| 前向输入 x |
| slope | 输入 | ND | float16/float32/int32 |all |激活斜率 |
|grad_input  | 输出 | ND | float16/float32/int32 | 同输入 |归约后输入梯度 |
#### 2.3.2 Ascend C 算子相关约束


1. 支持类型：float16、float32、int32；**不支持 int64、double**

2. **暂不支持广播（Broadcast）**

3. 输入 dtype、shape 需匹配归约逻辑，输出与输入类型一致

4. 仅支持 Atlas A2 训练系列产品


----


## 三、需求详细设计


### 3.1 使能方式
上层框架支持状态TF 训练 / 推理✅PyTorch 训练 / 推理✅ATC 推理✅Aclnn 直调✅OPAT 调优✅SGAT 子图切分✅
### 3.2 需求总体设计


#### 3.2.1 Host 侧设计


Host 侧将数据视为一维向量，仅处理数据长度与分块，忽略维度排布影响。


1. 分核策略


- 满核优先，核间数据均匀划分；无法均分时，尾块分配给前序核心

- 动态调整 coreNum，保证各核数据块大小一致

- 批量搬运：按总长度计算单次搬运量，合并搬运减少开销


1. 数据分块和内存优化策略


- 采用**Double Buffer**掩盖数据搬运与计算延迟

- UB 切分：为 grad_output、x、slope 分配读缓存，按类型字节数比例共享

- 32 Bytes 对齐：保证 DMA 带宽利用率，按最小公倍数确定对齐粒度

- Tiling 计算：在 UB 上限内按对齐粒度取整，确保无内存碎片


1. TilingKey 规划策略
	无宏观分支差异，统一**tilingKey=0**覆盖所有场景，简化 Host/Device 交互。


#### 3.2.2 Kernel 侧设计


1. Kernel 侧实现描述


- CopyIn：DataCopy 将输入从 GM 搬入 UB，TQue 维护 Double Buffer

- Compute：严格对齐 TBE 数学逻辑，执行 PRelu 梯度计算与归约，无原子加依赖

- CopyOut：将归约结果 grad_output 写入 GM


1. Ascend C 实现流程
	初始化 Tiling→确定 loopCount→实例化 TQue→使能 Double Buffer→循环执行
	Stage1：CopyIn（数据搬入）→Stage2：Compute（梯度归约）→Stage3：CopyOut + 释放

2. 与 TBE 实现差异


- 差异：删除 TBE 软同步冗余分支，使用 Ascend C 原生 Double Buffer+TQue

- 原因：Atlas A2 原生支持 Ascend C 调度，提升指令并发与效率


### 3.3 支持硬件


- Atlas A2 训练系列产品


### 3.4 算子约束限制


1. 仅支持**Atlas A2 训练系列产品**

2. 数据类型：float16、float32、int32；不支持 int64、double

3. 暂不支持广播操作

4. 输入需满足合法 shape，支持动态秩 / 动态 shape


----


## 四、特性交叉分析


无特性交叉冲突，与 CANN 生态、上层框架完全兼容。


----


## 五、可维可测分析


### 5.1 精度标准 / 性能标准
精度标准:来源AscendOpTest， 默认阈值满足工具默认阈值，与 TBE 一致
性能标准:来源任务书，要求满核≥TBE 95%；整体与 TBE 持平；小 shape 不达标需提供仿真分析
### 5.2 兼容性分析


Ascend C 实现**完全复用 aclnn 接口**，参数与调用方式兼容 TBE，上层无感知、无兼容风险。