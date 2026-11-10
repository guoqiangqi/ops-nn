# demo_addop — AscendC Add 对照 Demo（断层扫描）

最简 SIMD Vector 加法 kernel（`<<<>>>` 直调、TPipe 三段流水），**与 STL 压测 kernel 同属直调机制、同一运行时栈，但只用最基础的 Vector/搬运指令**（无 SIMT atom / mxfp4/8 cube / load3d / NDDMA 等 950 新特性）。

用途：在 STL 失败的目标机上做断层定位——demo 与 STL 的唯一变量是 kernel 复杂度。

**本机已验证**：Ascend950PR + CANN 9.3.0 编译运行 PASS（2M float / 52 核 / 逐位一致），且已验证用 STL bundle 的运行时库（`bundle/lib`）执行同样 PASS。

## 文件

| 文件 | 说明 |
|---|---|
| `op_kernel/add_demo_tiling.h` | Tiling 常量/结构体（host 与 kernel 共用） |
| `op_kernel/add_demo_kernel.asc` | kernel：TPipe + TQue 三段流水（CopyIn→Compute→CopyOut） |
| `op_host/add_demo.asc` | host main：内存生成数据 → `<<<>>>` 直调 → D2H 回读 → 内置逐位校验，退出码 0=PASS |
| `CMakeLists.txt` | 仅一个 target；arch 目录自动探测；`--npu-arch=dav-3510`（Ascend950） |
| `run_jump.sh` | 跳板机/兼容主机：构建 + 本机运行 |
| `run_device.sh` | device 环境：复用 STL bundle 运行时执行 |

## 跳板机操作（构建 + 基线运行）

```bash
cd AicStlPort/demo_addop
CANN=<跳板机CANN根目录> ./run_jump.sh 0
# 预期: add_demo PASS ... (此可执行同时就是交付产物)
```

## device 环境操作（对照运行）

```bash
# 从跳板机拷 build/add_demo 到 demo_addop/ 下（bundle/ 已在场），然后:
cd demo_addop
./run_device.sh ./build/add_demo ../bundle 0
```

## 结果判读

| 跳板机 | device（目标机） | 结论 | 下一步 |
|---|---|---|---|
| PASS | **PASS** | 基础 kernel 直调通路正常；STL 失败定位到其 kernel 用到的 **950 新特性指令与目标机固件代差** | 找目标机配套 CANN 重做 STL bundle（或升级设备侧栈） |
| PASS | **FAIL**（`SynchronizeStream failed` / 设备侧 MTE 报错） | **基础通路都不通**：runtime↔驱动协议级断裂，配套问题比预想更根本 | 同上，但配套问题优先级最高 |
| PASS | FAIL（结果数值错误但 sync 正常） | 罕见：疑似数据通路异常 | 保留 plog + device 日志，做进一步分析（可参考 AICore STL 的判定思路） |

device 上无论哪种失败，请一并采集：
```bash
grep -a "AICORE ERROR" ~/ascend/log/run/device-*/device-*.log | tail -3
npu-smi info -t current-fault-event -i 0
```

## 技术备注

- `DataCopyPad` 不会推进 `GlobalTensor` 游标，多 tile 循环必须按 `xGm[tileIdx * TILE_LENGTH]` 显式偏移（本 demo 已修，模板单 tile 用法测不出该问题）
- 编译须与 STL bundle 同代 CANN（如 9.3.0），且注意 `ASCEND_TOOLKIT_HOME`/`PATH` 不要被其它版本 CANN 抢占（报 TBufHandle/LocalTensor 转换错误即为工具链混用信号）
- 目标架构固定 `dav-3510`（Ascend950），与 STL 内嵌 kernel 同代
