# F-11：Conv 必选输入探针

## 目的

只验证 DIFF-D-010 的两个边界，不调用生产 BiasAdd-Conv Pass：

1. 源图缺少 Conv `filter`（input1）时，要求 `x`/`filter` 的 Pattern 是否进入
   `MeetRequirements`；
2. Replacement 若尝试构造缺少 `filter` 的目标 Conv，节点对象是否能建立，以及该图是否能
   通过 `InferShape` 形成合法目标图。

## 运行

```bash
./build_and_run.sh
```

所有编译产物写入 `/tmp`，探针不进入 CMake 或正式 UT。

## 判定

- `sourceBuilt=true` 只表示测试框架可以保存一个不完整源图，不表示它是合法 Conv；
- `patternRejectedBeforeMeet=true` 表示 Pattern 要求的 filter 边缺失时不会进入
  `MeetRequirements`；
- `targetGraphBuilt=true` 且 `targetFilterConnected=false` 只表示可以分配节点对象；
- `targetInferStatus!=SUCCESS` 表示缺少 IR 必选 filter 的目标图不能形成可推导的合法 Conv 图。

## 实际结果

在 CANN 9.0.0 环境运行得到：

```text
missingInput0: sourceBuilt=true, patternRejectedBeforeMeet=true,
  meetCount=0, replacementCount=0, targetGraphBuilt=true,
  targetBothRequiredInputsConnected=false, targetInferStatus=1343225857
missingInput1: sourceBuilt=true, patternRejectedBeforeMeet=true,
  meetCount=0, replacementCount=0, targetGraphBuilt=true,
  targetBothRequiredInputsConnected=false, targetInferStatus=1343225857
```

这里的 `sourceBuilt=true` 和 `targetGraphBuilt=true` 只说明图容器/节点对象可以被
构图 API 创建；两个缺失输入的 Pattern 都在 `MeetRequirements` 前被拒绝，且目标图
均无法通过 `InferShape`。因此不能把“节点对象创建成功”误解为“合法 Conv 目标图可构造”。
