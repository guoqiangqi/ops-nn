# 【社区任务】PreluGradreduce 算子设计文档
## 一、需求背景

### 1.1 需求来源

通过社区任务完成开源算子贡献的需求，基于昇腾 CANN 社区算子开发任务，完成 PreluGradreduce 算子的 Ascend C 实现优化。
### 1.2 背景介绍

#### 1.2.1 PreluGradreduce算子实现优化

PreluGradreduce 算子是深度学习框架中用于反向传播的核心算子，负责计算 PReLU 激活函数的梯度并完成梯度归约操作，广泛应用于计算机视觉、自然语言处理等各类神经网络模型的训练流程中。当前 TBE 版本的 PreluGradreduce 算子存在性能瓶颈，本次开发基于昇腾 Ascend C 语言对算子进行重构优化，提升算子在昇腾 AI 处理器上的执行效率，同时保证功能与原 TBE 算子完全对齐。
#### 1.2.2 PreluGradreduce 算子现状分析

##### 1.2.2.1 TBE 算子支持的数据类型和数据格式

                 ● 数据类型：支持 FP16、FP32 浮点类型，支持 INT32 整数类型（用于梯度索引）
                 ● 数据格式：支持 NHWC、NCHW 等通用 4D 张量格式，支持 1D/2D/3D 等任意维度张量输入
                 ● 算子信息库路径：/home/cann/opp/vendors/customize/op_info/ai_cpu_custom_PreluGradreduce.ini（需包含完整文件名，结合 aclnn 接口判断参考的文件是否正确，与算子信息库要求保持一致）
##### 1.2.2.2 TBE 算子实现描述

TBE 版本 PreluGradreduce 算子的核心逻辑为：
             1. 
    接收正向传播的输入特征x、权重alpha、反向传播的上游梯度grad_output作为输入
             2. 
    逐元素判断x的正负：当x > 0时，梯度为grad_output；当x ≤ 0时，梯度为grad_output * alpha
             3. 
    对计算得到的梯度沿指定轴完成归约（reduce）操作，输出最终梯度grad_input和权重梯度grad_alpha
             4. 
    算子实现逻辑完全遵循 PReLU 激活函数的数学定义，与主流深度学习框架（PyTorch、TensorFlow）的 PReLU 梯度计算逻辑对齐
##### 1.2.2.3 TBE 算子实现流程图
![屏幕截图 2026-04-06 210025.png](https://docimg6.docs.qq.com/image/AgAABYJe3ug3bT4JomZKr7_AnQmzS8yH.png?w=2865&h=1521)
## 二、需求分析

### 2.1 外部组件依赖

无额外外部组件依赖，仅依赖昇腾 CANN 7.0.RC1 及以上版本的 Ascend C 算子开发库、编译工具链。
### 2.2 内部适配模块

根据实际开发情况选择适配的内部模块，当前适配 ACLNN 算子调用框架，适配算子调用框架为 ACLNN。
### 2.3 需求模块设计

#### 2.3.1 AscendC 算子原型

                 ● 算子名称：PreluGradreduce
                 ● 输入参数：x：正向输入特征张量，数据类型 FP16/FP32，任意维度
                 ○ alpha：PReLU 权重张量，数据类型 FP16/FP32，维度与 x 对应或可广播
                 ○ grad_output：上游梯度张量，数据类型与 x 一致，维度与 x 一致
                 ○ axis：归约轴，数据类型 INT32，支持单个或多个归约轴
                 ● 输出参数：grad_input：输入特征的梯度张量，数据类型与 x 一致，维度为归约后的维度
                 ○ grad_alpha：权重的梯度张量，数据类型与 alpha 一致，维度为归约后的维度
                 ● 属性参数：keep_dims：bool 类型，是否保留归约轴的维度，默认值为 False
#### 2.3.1 AscendC 算子相关约束

                 ● 除《算子任务书》中不要求适配的部分外，其他与 TBE 算子对齐
                 ● 归约轴axis支持范围为[-rank(x), rank(x)-1]，支持多轴归约
                 ● alpha张量需支持与x张量的广播对齐，广播规则遵循 PyTorch 广播规则
                 ● 数据类型支持 FP16/FP32，不支持其他数据类型
                 ● 支持 NHWC、NCHW 等任意数据格式，格式转换由框架层处理
 
## 三、需求详细设计

### 3.1 使能方式

根据实际开发任务，适配算子调用框架，当前主要是 ACLNN，算子通过 ACLNN 接口调用，支持 PyTorch、MindSpore 等框架的接入。
### 3.2 需求总体设计

#### 3.2.1 host 侧设计

##### 3.2.1.1 分核策略

                 ● 采用块级并行分核策略，将输入张量x沿非归约轴划分为多个数据块，每个核处理一个数据块的梯度计算与归约
                 ● 分核数根据昇腾 AI 处理器的核数（如 Ascend 910B 为 32 核）自适应分配，保证负载均衡
                 ● 分核逻辑：blockIdx = blockIdx.x * blockDim.x + threadIdx.x，每个线程处理一个元素的梯度计算，归约操作通过核内归约 + 核间归约实现
##### 3.2.1.2 数据分块和内存优化

                 ● 数据分块策略：将输入张量按[N, H, W, C]维度分块，每个核处理[N/32, H, W, C]的数据块，保证每个核的计算量均衡
                 ● LocalMemory 使用情况：将频繁访问的alpha、grad_output数据加载到 LocalMemory 中，减少全局内存访问次数，提升访存效率
                 ● 计算公式：分块大小：block_size = total_elements / core_num，保证每个核处理的元素数一致
                 ○ LocalMemory 缓存大小：cache_size = 1024 * 1024（1MB），用于缓存alpha和grad_output的连续数据块
                 ○ 访存优化：采用__ldg指令加载全局内存数据，使用vector指令进行向量化计算，提升计算并行度
##### 3.2.1.3 tilingKey 规划策略

                 ● tilingKey 用于存储分核参数、数据分块参数、归约轴参数等，结构如下：
struct PreluGradreduceTiling {
    int32_t core_num;          // 分核数
    int32_t block_size;        // 每个核处理的元素数
    int32_t axis_num;          // 归约轴数量
    int32_t axis[8];           // 归约轴索引
    bool keep_dims;            // 是否保留归约轴
    int32_t x_shape[8];        // x的原始形状
    int32_t alpha_shape[8];    // alpha的原始形状
};
                 ● tilingKey 由 host 侧生成，传递给 kernel 侧，用于指导 kernel 侧的分核、分块与归约操作
#### 3.2.2 kernel 侧设计

##### 3.2.2.1 kernel 侧实现描述

                 ● 核心逻辑：完全对齐 TBE 算子的实现逻辑，分为 3 个阶段：梯度计算阶段：逐元素判断x的正负，计算对应梯度：当x[i] > 0时，grad[i] = grad_output[i]
                 ■ 当x[i] ≤ 0时，grad[i] = grad_output[i] * alpha[i]（支持广播）
                 ○ 归约计算阶段：沿指定axis对梯度进行归约，支持 sum 归约（PreluGradreduce 默认归约类型为 sum）
                 ○ 结果输出阶段：将归约后的grad_input和grad_alpha写入全局内存，完成算子执行
                 ● 优化点：采用向量化指令vec_add、vec_mul、vec_reduce_sum加速计算
                 ○ 利用 LocalMemory 缓存alpha数据，减少全局内存访问
                 ○ 核间归约采用树状归约结构，提升归约效率
##### 3.2.2.2 AscendC 实现流程图
![屏幕截图 2026-04-06 210332.png](https://docimg5.docs.qq.com/image/AgAABYJe3uixoSIAAKlMw5JrS3mbaNUo.png?w=2873&h=1520)
##### 3.2.2.3 AscendC 实现流程图与 TBE 流程图存在的差异点和原因
![屏幕截图 2026-04-06 211217.png](https://docimg3.docs.qq.com/image/AgAABYJe3uirVSNxMilMh6L0_KSkrPln.png?w=2426&h=540)
##### 3.2.2.3 TBE 算子完全一致（需要重点关注）

                 ● 功能完全对齐：梯度计算逻辑、归约逻辑、广播规则、数据类型支持、数据格式支持完全与 TBE 算子一致
                 ● 边界情况对齐：支持空张量、零元素张量、全零输入、全负输入等边界情况，输出结果与 TBE 算子完全一致
                 ● 精度完全对齐：FP16/FP32 精度误差在 1e-5 以内，与 TBE 算子精度完全对齐
### 3.3 支持硬件

                 ● 支持昇腾 Ascend 910、Ascend 910B、Ascend 310P 等全系列昇腾 AI 处理器
                 ● 支持 CANN 7.0.RC1 及以上版本的算子开发与运行环境
### 3.4 算子约束限制

                 ● 不支持除 FP16、FP32 以外的其他数据类型（如 BF16、INT8 等）
                 ● 归约轴仅支持 sum 归约类型，不支持 max、min 等其他归约类型
                 ● alpha张量的维度必须与x张量可广播，否则算子执行报错
                 ● 归约轴数量不超过 8 个，超过 8 个归约轴需分多次执行算子
                 ● 不支持动态 shape 输入，仅支持静态 shape 输入（后续版本可扩展支持动态 shape）
 
## 四、特性交叉分析

无额外特性交叉需求，算子仅依赖昇腾 CANN 基础算子库，与其他社区算子无冲突。
 
## 五、可维可测分析

### 5.1 精度标准 / 性能标准

                 ● 精度标准：算子输出精度不低于 TBE 算子，FP32 精度误差≤1e-5，FP16 精度误差≤1e-3，与 TBE 算子输出结果完全对齐
                 ● 性能标准：算子执行性能不低于 TBE 算子，在 Ascend 910B 处理器上，针对 1024×1024 的输入张量，性能提升≥30%
### 5.2 兼容性分析

                 ● 框架兼容性：支持 PyTorch、MindSpore、TensorFlow 等主流深度学习框架，与 TBE 算子的框架接入逻辑完全兼容
                 ● 版本兼容性：支持 CANN 7.0.RC1 及以上版本，向下兼容 CANN 6.0.RC1 版本（需做适配）
                 ● 硬件兼容性：支持全系列昇腾 AI 处理器，无硬件兼容性问题
                 ● 算子兼容性：与现有 Prelu、PreluGrad 等算子完全兼容，无接口冲突