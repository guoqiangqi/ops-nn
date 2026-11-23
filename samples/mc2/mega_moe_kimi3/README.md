# Kimi3 MegaMoE

基于 CANNBot DSL 0.8.0 的融合算子样例。算子在一次内核调用中完成路由、
LatentDown、专家分发、路由专家 GMM、Combine 归约、Norm、LatentUp、
共享专家及最终相加。路由专家使用 Wave 流水，后续 Wave 在当前 Wave 消费期间
准备下一批输入。单 M 块专家的 GMM1 packed W1 搬运使用 L2 bypass。

## 接入

- 源码入口为 src/mega_moe.py 中的 mega_moe。输入激活和输出均为 BF16
  [本 rank token 数, hidden]。TopK 由算子内部根据 Router 权重、偏置和输入计算。
- 权重使用 FP8 LatentDown/LatentUp 和 FP4 路由专家布局。路由专家 W1/W2
  使用 TorchNPU 的 FRACTAL_NZ C0 变体载体，由 Format50 host adapter
  创建保留原始存储所有权的零拷贝视图。
- 调用方创建并保留 EP、TP 通信窗口及本 rank 的 epoch/error 状态，使用
  build_unified_context_carrier 生成 context。通信上下文及相关 buffer
  必须在执行和图重放期间保持有效。

## 编译

使用仓库的 `net/native_package` 构建入口。构建机需要 CANN、
配套 PyTorch/TorchNPU 和 CANNBot DSL 0.8.0 wheel。以下命令从仓库根目录执行。

```bash
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
export MAX_JOBS=32 CMAKE_BUILD_PARALLEL_LEVEL=32
export CANNBOTDSL_BARALL=0
MEGAMOE_AOT_CONFIGS="$PWD/samples/mc2/mega_moe_kimi3/packaging/ep8_validated_config.json" \
  bash net/native_package/run-build.sh --operator mega_moe_kimi3 --target dav-3510
```

AOT Provider 和 wheel 分别输出到 `net/native_package/output/operators/mega_moe_kimi3`
下的 `native/` 和 `wheels/`。Format50 host adapter 随 wheel 一起构建和安装。
`--group k3` 将 MegaMoE 与其他 K3 算子打进同一个 wheel。安装后使用
`from ops.mega_moe import mega_moe`。

默认导出 EP32/TP8、每 rank 8 和 32 个 token 的配置。上例通过
`MEGAMOE_AOT_CONFIGS` 选择实测 EP8 配置，也可通过该变量指定其他配置。
编译配置需要与运行入口构造的配置一致，运行时才能命中 AOT 内核。

## 实测范围

DSL 0.8.0，真实 EP8/TP8，28 个本地路由专家，TopK16，两个共享专家，
M128/N256。使用原生 17 Tensor 入口，每卡预热 3 次、测量 50 次取均值。

| 输入 | 最快卡 | 八卡均值中位数 |
| --- | ---: | ---: |
| BS8，网络形态非均衡 TopK | 121.71 μs | 122.09 μs |
| BS20，均衡 TopK | 270.60 μs | 271.03 μs |

同预约 A/B 的八卡均值中位数分别从 128.99 μs 降至 122.09 μs，
从 286.65 μs 降至 271.03 μs。两种输入的父版输出及已保存阶段字节对照、
Dispatch 载荷和重复稳定性均通过。BS8 的 CPU 数学参考仍有超差项。
EP32/TP8、每 rank 20 token、M256/N256 完成 CPU AOT 编译检验。

两个实测 EP8 配置随样例提供。公开入口自行构造配置，这些性能数据来自实测内核入口。
