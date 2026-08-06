# F-05 高维 Const bias 描述恢复机制实验

## 实验问题

对以下历史机制样本执行实际 `PatternFusionPass` 替换：

```text
Conv2D -> Add <- Const [1, 1, 1, 1, C]
                   |
                   +-> Identity -> 第二个图输出
```

按 behavior contract v2.5 复核后，该图不能仅凭 `C == Cout` 证明 Add 的实际广播只沿 Conv 输出通道轴，
因此本 README **不再把它称为冻结融合正例**。实验只回答：假设候选已经通过 MeetRequirements 的全部语义检查，
Replacement 能否在不改变共享 Const 和其他消费者的前提下恢复新 Conv bias `[C]` 描述。

只比较两个规范化时点：

1. InferShape 前把新 Conv bias 输入描述设置为 `[C]`，之后不恢复；
2. 同样执行 InferShape，并在 InferShape 后把新 Conv bias 输入描述恢复为 `[C]`。

## 验收项目

- Pass 成功，Add 删除；
- 新 Conv bias 输入看到 `[C]`；
- 原 Const 输出仍是 `[1, 1, 1, 1, C]`；
- 共享 Identity 的输入和输出完整描述不变；
- bias 数据和 dtype 不变；
- Const 仍同时连接新 Conv 和共享消费者；
- 融合输出及共享分支图输出仍存在。

完整描述比较 shape、origin shape、dtype、format 和 origin format。

## 运行方法

前提：仓库已经成功执行过：

```bash
bash build.sh --opgraph -u --ops=conv2d_v2
```

然后在仓库根目录运行：

```bash
bash conv/conv2d_v2/docs/feasibility_experiments/f05_high_rank_bias_probe/build_and_run.sh
```

脚本只在 `/tmp` 创建编译产物，并连续运行两次。

## 首轮结果

装置编译成功。连续两次运行结果一致：

```text
preInferNormalizeOnly: run=success, tail=removed, convBias=not[C], constSource=preserved, sharedBranch=preserved, values=preserved, connections=preserved, outputs=preserved
postInferNormalizeRestore: run=success, tail=removed, convBias=[C], constSource=preserved, sharedBranch=preserved, values=preserved, connections=preserved, outputs=preserved
preInferNormalizeOnlyPassed=false
postInferNormalizeRestorePassed=true
frameworkPathAvailable=true
```

结论：InferShape 会覆盖此前设置的新 Conv bias `[C]` 描述；在 InferShape 后恢复 `[C]` 可以满足本实验全部机制验收项，
同时不会改变共享 Const 和另一消费者。F-05 已找到描述恢复的框架可行路径，但不证明该历史输入图应融合，也不能代替
v2.5 的 Add/BiasAdd 通道语义、高维 shape、逻辑元素数、payload 或完整行为矩阵 UT。

运行时出现的 `DrvMngGetConsoleLogLevel failed. (ret=4)` 是当前环境日志级别查询提示，不影响断言或退出码。
