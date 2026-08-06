# F-08 控制边迁移最小探针

## 实验问题

验证新 `PatternFusionPass` 对旧 Pass 明确处理的控制边场景是否具备等价迁移能力：

```text
StreamSwitch -control-> Add
Conv2D -------------------> Add <--- Const bias
```

Pattern 只包含 `Conv2D + Add`，`StreamSwitch` 位于匹配边界外。Replacement 只构造带 bias 的目标
`Conv2D`，不主动增加或删除控制边。实验检查框架替换后是否自动得到：

```text
StreamSwitch -control-> target Conv2D
```

## 隔离边界

- 探针位于 `docs/feasibility_experiments`，不进入生产插件和正式 UT；
- 探针使用独立的最小 `PatternFusionPass`，不调用或修改当前 BiasAdd-Conv Pass；
- 编译产物只写入 `/tmp`；
- 无控制边的基线图必须先完成同一 Pattern/Replacement，避免把装置错误误判为框架不支持；
- 程序退出码 `0` 表示控制边等价迁移成功，`2` 表示基线成功但控制边路径不可用，`3` 表示装置无效。

## 运行方法

前提：仓库已经成功执行过：

```bash
bash build.sh --opgraph -u --ops=conv2d_v2
```

然后在仓库根目录运行：

```bash
bash conv/conv2d_v2/docs/feasibility_experiments/f08_control_edge_migration_probe/build_and_run.sh
```

脚本会在 `/tmp` 独立编译并连续运行两次，确认结果稳定。

## 实验结果

2026-07-30 在当前 CANN 9.0.0 环境独立编译并连续运行两次，结果一致：

```text
baseline: apparatus=valid, runStatus=0, meet=1, replacement=1,
          tail=removed, target=found, dataPath=correct
control.targetInControl=noop_in_replacementConv1(NoOp)
control.streamSwitchOutControl=noop_in_replacementConv1(NoOp)
control.bridgeInControl=sourceStreamSwitch(StreamSwitch)
control.bridgeOutControl=replacementConv1(Conv2D)
control: apparatus=valid, runStatus=0, meet=1, replacement=1,
         tail=removed, target=found, dataPath=correct, controlEdge=preserved
baselinePassed=true
frameworkPathAvailable=true
firstStatus=0
secondStatus=0
```

框架没有把原控制边直接连接到目标 Conv，而是自动生成等价的 `NoOp` 控制桥：

```text
sourceStreamSwitch -> NoOp -> replacementConv
```

因此，对本探针覆盖的“匹配边界外 StreamSwitch 控制进入被删除 Tail”场景，新
`PatternFusionPass` 能保持控制依赖，框架能力结论为 **可用**。

该结论只证明此最小旧行为场景，不证明任意控制入边、控制出边，或 Conv/Reshape 上的其他控制拓扑均可直接放行。
生产代码若恢复旧行为，仍应以旧 Pass 的实际控制边范围为准，并用正式 UT 验证目标控制依赖。
