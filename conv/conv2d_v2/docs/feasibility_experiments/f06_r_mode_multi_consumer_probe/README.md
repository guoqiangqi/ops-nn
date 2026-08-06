# F-06 R 模式多消费者探针

## 实验问题

对以下冻结正例执行实际 `PatternFusionPass` 匹配和替换：

```text
Const bias --\
              > Reshape --+--> Add <-- Conv3D
Data shape --/            |      |
                          |      +--> 图输出 0
                          +--> Identity --> 图输出 1
```

需要确认：当 `Reshape` 同时被 `Add` 和另一个消费者使用时，新框架能否让当前 `Add` 融合，
同时保持另一条 `Reshape` 分支。

实验只验证多输出边界能力，不验证 R 模式的全部融合条件。

## 对照和实验路径

1. 单输出对照：Pattern 只暴露 `Add` 输出；预期因目标匹配片段非自包含而返回 `GRAPH_NOT_CHANGED`，原图不变。
2. 多输出路径：Pattern 按顺序暴露 `Add`、`Reshape` 两个输出；Replacement 按同一顺序返回
   融合后 `Conv3D`、等价 `Reshape` 两个输出。

Replacement 不调用 InferShape。本探针只隔离验证多输出映射，并从已完成推导的匹配节点复制完整
TensorDesc；SD v1.2 已要求正式 Replacement 调用 InferShape 并在必要时恢复权威描述，因此不能把本探针的简化路径
直接复制成正式实现。

## 验收项目

- 单输出 Pattern 未进入 MeetRequirements，返回 `GRAPH_NOT_CHANGED`，原图保持不变；
- 多输出 Pattern 的边界输出数量为2；
- `Add` 删除，原 `Conv3D` 和原 `Reshape` 被等价替换；
- 新 `Conv3D` 的 bias 直接来自 Reshape 前的 Const；
- 另一消费者仍连接等价 `Reshape` 输出，而不是连接到 Conv；
- Const 同时连接新 Conv 和等价 Reshape，shape Data 仍连接等价 Reshape；
- Conv 路径、Reshape 路径及共享消费者的完整 TensorDesc 保持；
- bias 数据和 dtype 保持；
- 两条图输出路径仍存在。

完整描述比较 shape、origin shape、dtype、format 和 origin format。

## 运行方法

前提：仓库已经成功执行过：

```bash
bash build.sh --opgraph -u --ops=conv2d_v2
```

然后在仓库根目录运行：

```bash
bash conv/conv2d_v2/docs/feasibility_experiments/f06_r_mode_multi_consumer_probe/build_and_run.sh
```

脚本只在 `/tmp` 创建编译产物，并连续运行两次。

## 实验结果

装置编译成功；一键脚本连续两次运行结果一致：

```text
singleOutputControl: run=notChanged(1343242304), match=rejectedAsNonSelfContained, graph=unchanged
boundaryInput[0]=Conv3D.input0
boundaryInput[1]=Conv3D.input1
boundaryInput[2]=Reshape.input0
boundaryInput[3]=Reshape.input1
convOutputConsumers=NetOutput_f06RModeMultiConsumerSource(NetOutput).input0
identityOutputConsumers=NetOutput_f06RModeMultiConsumerSource(NetOutput).input1
multiOutputPattern: run=success, boundaryOutputs=2, tail=removed, convPath=correct, reshapePath=preserved, values=preserved, sources=preserved
singleOutputControlPassed=true
multiOutputProbePassed=true
frameworkPathAvailable=true
```

退出码为 `0`。结论：

- 只暴露 Add 的单输出 Pattern 无法匹配该多消费者图，Pass 返回 `GRAPH_NOT_CHANGED` 且原图不变；正式 Pass 若只有该 Pattern，会漏融合冻结正例；
- 按顺序暴露 Add、Reshape 两个 Pattern 输出，并让 Replacement 按相同顺序返回 Conv3D、等价 Reshape，可以保持两条外部路径；
- Replacement 应按匹配边界实际进入的节点类型和端口建立输入语义映射，不能靠边界输入容器顺序猜测；
- 框架会给 replacement 节点名称追加序号，功能验收应检查类型、端口和连接，不应依赖固定节点名；
- F-06 已找到框架可行路径，但本实验不代替 R 模式完整行为矩阵。

运行时出现的 `DrvMngGetConsoleLogLevel failed. (ret=4)` 是当前环境日志级别查询提示，不影响断言或退出码。
