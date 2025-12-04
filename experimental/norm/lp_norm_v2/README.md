# LpNormV2FrameworkLaunch

## 1. 目前数据类型支持
- 支持的数据类型：
  - `fp32`（容忍误差：1e-4）


## 2. 功能支持LpNormV2
- 基础特性支持，处理对齐格式向量
- 支持处理尾块和非对齐数据
- 根据输入P值计算P值范数并归一化，支持axis计算全局、行、列p值范数并归一化

## 3. 实现细节
### 分核与切分策略（Host 侧）

- **数据分块（按核分配）**  
  - 按核数（blockDim）分配总数据长度，每个核处理一部分数据块：
    - 若总长度对齐后可被核数均分（(totalLengthAligned / alignNum) % blockDim == 0），每个核处理固定长度blockLength；
    - 若不可均分，分为前部分核（formerNum）和尾部分核（tailNum），分别处理formerLength和tailLength。
- **对齐与 Padding**  
  - uint32_t tileBlockNum = (ubSize / BLOCK_SIZE / BUFFER_NUM) / ubDataNumber;
  - uint32_t tileDataNum = (tileBlockNum * BLOCK_SIZE) / inputBytes;
  - inputLengthAlgin32 = (((inputLength + BLOCK_SIZE - 1) / BLOCK_SIZE) * BLOCK_SIZE);
  - coreNum = (coreNum <  inputLengthAlgin32 / BLOCK_SIZE) ? coreNum : inputLengthAlgin32 / BLOCK_SIZE;

    
- **tile 切分**  
  - everyCoreInputBlockNum = inputLengthAlgin32 / BLOCK_SIZE / coreNum;
  - uint32_t tailBlockNum = (inputLengthAlgin32 / BLOCK_SIZE) % coreNum;
  - smallCoreDataNum = everyCoreInputBlockNum * BLOCK_SIZE / inputBytes;
- **Tiling 结构体**  
  通过 `LpNormV2CustomTilingData` 结构体传递所有参数，便于 Kernel 侧解析。

### Kernel 侧

#### 初始化（Init）

- 解析 tiling 参数，获取分块与计算核心信息： pVal（范数阶数）、axis（计算维度：0 全局 / 1 列 / 2 行）、epsilon（数值稳定补偿）、矩阵行列数 rows/cols、数据类型 keyType（0 为 float32，1 为 float16）等核心参数。
- 计算全局内存偏移量：根据分块类型（均匀 / 非均匀）和当前 block 索引，确定当前 block 在全局内存（GM）中的起始偏移 globalOffset，划定数据处理范围。
- 映射全局内存缓冲区：绑定输入张量 x 到 inputGm、输出张量 z 到 outputGm，并根据 axis 分配工作区 workGm（全局范数用 1 个槽位，列范数用 cols 个槽位，行范数用 rows 个槽位，均按 64B 对齐）。
- 初始化片上资源：初始化输入队列 inQueueInput 和输出队列 outQueueOutput（根据 axis 选择单 / 双缓冲），以及片上计算缓冲区（如 poweredBuf 存储 abs(x)^p 结果、tmp_p 存储 p 值向量、tmp_norm 存储范数结果等），用于中间计算。

#### 计算流程（Process）
- 根据 axis 不同，分别调用 AllProcess（全局范数）、ColProcess（列范数）、RowProcess（行范数），核心流程如下：
- **CopyIn**  
  - 按 tile 粒度从全局内存 inputGm 读取数据到片上输入队列 inQueueInput：根据当前 tile 索引（progress）判断是否为最后一个 tile，选择 tileLength 或 lastTileLength 作为当前 tile 长度，确保数据准确搬入。
- **Compute**  
  - 数据类型转换：若输入为 half 类型，转换为 float 用于计算；float 类型直接复制。
  - 局部累加计算：对 tile 内数据计算 abs(x)^p，并根据 axis 累加至对应局部缓冲区（全局范数累加至 localSum，列范数累加至 col_base 对应列，行范数累加至 row_base 对应行）。
  - 全局规约：通过原子操作将局部累加结果写入 workGm，实现多核间数据同步；同步后由核 0 计算最终范数（(sum + epsilon)^(1/p)）。
  - 归一化：使用计算得到的范数（全局 / 列 / 行）对每个元素进行归一化（x / norm），结果存入输出缓冲区。
- **CopyOut**  
  - 将片上输出队列 outQueueOutput 中的归一化结果按 tile 粒度写回全局内存 outputGm，完成最终输出。



## 4.工程结构
```
├── LpNormV2FrameworkLaunch      // 使用框架调用的方式调用算子
│   ├── AclNNInvocation          // 传统Aclnn调用工程格式
│   ├── LpNormV2Custom           // LpNormV2 自定义算子工程
│   ├── LpNormV2Custom.json      // LpNormV2 自定义算子的原型定义 json 文件
│   └── install.sh               // 调用 msOpGen 生成简易自定义算子工程并编译
```

本样例支持如下产品型号：
  - Atlas A3 训练系列产品/Atlas A3 推理系列产品
  - Atlas A2 训练系列产品/Atlas 800I A2 推理产品/A200I A2 Box 异构组件
## 6. 开发者信息
- GitCode账号：shi-xiangyang225
- 邮箱：2678490361@qq.com

## 7. 更新日志
| 版本 | 日期       | 更新内容 | 开发者 |
|------|------------|----------|--------|
| v1.0 | 2025-12-5 | 初始版本 | 石向阳   |


