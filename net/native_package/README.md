# Native 打包逻辑

本目录通过 `cannbotdsl.aot.build` 接口完成 Native 编译与 wheel 打包。算子源码直接取自仓库的 `../../samples/` 目录，**无需复制到别处**：在 `operator_groups.toml` 中登记算子名与源文件名即可。

算子名、源码文件和组定义集中维护在 `operator_groups.toml`：

```toml
[operators]
mqsmla = ["mixed_quant_sparse_flash_mla.py", "mixed_quant_sparse_flash_mla_metadata.py"]
qli = ["quant_lightning_indexer.py", "quant_lightning_indexer_metadata.py"]
qsli = ["quant_sparse_lightning_indexer.py", "quant_sparse_lightning_indexer_metadata.py"]

[groups]
ds41 = ["mqsmla", "qli", "qsli"]
```

算子名必须与源码中的 `@export(...)` 名称一致。新增算子时，在 `[operators]` 中登记其源文件名（按**文件名**在 `samples/` 下递归查找，因此文件放在 `samples/` 的任意子目录都可以）；需要加入组时，再把算子名加入对应的 `[groups]` 数组。

**算子用到的辅助模块必须一并列在它的文件数组里**（例如 `matmul_streamk = ["matmul_streamk.py", "_sample_raw_vf.py", "device_properties.py"]`）。漏列会导致打出的 wheel 内缺模块，装载后 import 失败。

登记项表示要执行的 Native 导出任务。辅助模块还可以提供直接模板导出，例如
`persistent_flash_kda`、`staged_flash_kda` 及其训练前向入口；SDK 按构建时的
`operators` 列表筛选任务。清单检查要求每个登记算子都能在其声明的源码集合中
找到同名 `@export(...)`，允许辅助模块另有未选中的导出。

扁平化后文件名即模块名。正式算子目录与开发副本同名时，优先选择文件名所属的正式目录（如 `flash_kda/flash_kda*.py`），避免误打包 `flash_kda_dev` 副本；其他无法唯一消歧的重名仍被拒绝。

## 构建命令

在 `net/native_package` 下执行：

```bash
# 查看可用算子和组
./run-build.sh --list

# 编译并打包全部已登记算子
./run-build.sh

# 编译并打包一个已登记组
./run-build.sh --group ds41

# K3 包含 Commit、原版 ReplaySSM 和 TP8/B8 MC2（连同 CCU-MS 与 tuner 资源）
./run-build.sh --group k3 --target dav-3510

# 编译并打包单个算子
./run-build.sh --operator mqsmla
# 只编译 MC2（包含它必需的 CCU、tuner 和清单），不编译整个 K3 组
./run-build.sh --operator mega_recurrent_kda_replayssm_mc2 --target dav-3510
# 只编译 Kimi3 MegaMoE（含 Format50 host adapter）
./run-build.sh --operator mega_moe_kimi3 --target dav-3510
# 也可以传源文件名
./run-build.sh --operator mixed_quant_sparse_flash_mla.py

# KDAG 全分支冷编译：自动选择资源允许的并发数
./run-build.sh --operator flash_kda_grad --jobs auto
# 显式限制并发；1 表示使用原有串行构建路径
./run-build.sh --operator flash_kda_grad --jobs 4
./run-build.sh --operator flash_kda_grad --jobs 1

```

默认目标是 `dav-3510`。包含 MC2 的 K3、tp8_mc2 与全量选择要求 Ascend 950，其他组可通过 `--target dav-2201` 切换。`run-build.sh` 会优先选择 `net/` 下修改时间最新的 `cannbotdsl-*.whl`。也可设置 `CANNBOTDSL_WHEEL=/path/to/cannbotdsl.whl` 指定版本；如果使用 run-branch 构建目录，可设置 `CANNBOTDSL_ROOT=/path/to/cannbot-dsl`。设置 `CANNBOTDSL_ROOT` 时从 `build/run/payload/` 查找。需要包含 `cannbotdsl.aot.export/build/register_directory` 的 0.8.0 wheel，无需独立 OpKit。

单独选择 `flash_kda_grad` 时，`--jobs` 默认值为 `auto`：结合 CPU affinity、
cgroup v1/v2 的当前及父级 CPU 配额、主机可用内存和容器剩余内存决定并发。
自动模式每 4 个可用逻辑 CPU 启动至多一个编译进程，最高 32 进程；按内存
保留 2 GiB 余量，并为每个并发进程预留 4 GiB。无法确定可用内存时使用单进程。
显式 `--jobs N` 也会限制在可用 CPU、内存预算和 32 进程以内。CPU 较少时会
降低并发，`--jobs 1` 可用于小规格服务器或需要明确保留串行行为的场合。
内存预算用于限制并发，单次编译仍需要足够内存。

KDAG 并行构建沿用已有的 72 个导出分片，同时覆盖普通和确定性计算模式：
每种模式各有 54 个保存缓存计算 provider、54 个重计算 provider，加上共用的
6 个参数梯度重放 provider，共 222 个。Stage 变体在各自分片内导出
`plan_parts=0/1/2/4`，分片数不变。优先分配预计耗时较长的分支。
各进程隔离临时目录，
共享 SDK 的内容寻址编译缓存；使用空 `--work-root` 即可测量不复用缓存的冷编译。
所有分片完成后核对文件哈希、目标架构、provider 索引和 222 个请求的完整性，
重新生成标准 Native manifest，再执行原有 wheel 打包和发布。worker 失败时
停止本轮其他 worker 及其编译子进程，保留日志，不替换上一版成功产物。
日志和调度分配位于 `--work-root` 下对应算子的 `native-workers/`。
KDAG 还会预编译形状无关的 AICPU metadata，将二进制及校验清单一并收录到
wheel 的 `ops/_aicpu/flash_kda_grad_metadata/`，供安装后严格 Native 模式加载。
其他算子、组构建及显式设置 `CANNBOTDSL_FLASH_KDA_GRAD_EXPORT_SHARD` 的部分
导出继续沿用原有路径。

SDK 的 Native 发布要求工作目录支持 Linux `renameat2(RENAME_NOREPLACE)`。
部分共享 FUSE 文件系统不支持该操作；此时请把 `--work-root` 指向支持该操作的
本机文件系统（如资源充足的 `/dev/shm/kdag-native-work`），最终 `--output-root`
仍可放在共享目录。

构建前请设置 `CANN_ENV=/path/to/set_env.sh`，脚本也会尝试发现常见的 `$HOME/Ascend` 安装路径。

## 目录隔离

构建按选择类型分别保存，彼此不会覆盖：

```text
native_package/
├── .build/
│   ├── frameworks/<dsl-wheel-sha256>/
│   ├── groups/ds41/
│   ├── operators/mqsmla/
│   └── all/
└── output/
    ├── groups/ds41/{native,aicpu,wheels}/
    ├── operators/mqsmla/{native,aicpu,wheels}/
    └── all/{native,aicpu,wheels}/
```

`.build/` 包含编译缓存、临时目录、Python 缓存以及被替换的上一版成功产物；`output/` 只包含当前成功发布的 Native、AICPU 目录和 wheel。构建失败时不会替换已有的成功产物。

构建脚本将 DSL wheel 安装到隔离目录，wheel 内容变化时使用新缓存。生成的算子 wheel 依赖 `cannbot-dsl>=0.8.0`，导入 `ops` 时通过 `cannbotdsl.aot.register_directory` 注册 Native 资源。

本工程打包 DS41 的 `mqsmla`、`qli`、`qsli` 和 `attn_epilogue`，其中前三个同时携带 metadata 模块。AICore 通过 `cannbotdsl.aot` 导出；AICPU metadata 在各自独立的编译目录生成，随 wheel 安装到 `ops/_aicpu/`，运行时优先加载这些预编译文件。源码直接运行时仍保留原有的 metadata 编译路径。

默认导出 MQSMLA 的 36 个配置、QLI 和 QSLI 各 18 个配置。QLI 使用 N=32、每块 6 行 query、TopK=512，可启用 2048 个候选块；QSLI 使用 2048 个候选块、TopK=512。两者覆盖 PA_BBND/TND、mask_mode=0/3、因果压缩比 1/2；PA 页大小为 64/128。QLI 覆盖候选开启/关闭，QSLI 覆盖输出偏移有/无。B、T1 和 K 序列长度为动态轴；默认 profile 的序列长度输入均存在。`attn_epilogue` 的 `T` 参与编译，默认导出 28/32 核 × `T=1,72,128,256,512,1024,2048,4096,8192` 共 18 个配置。

其他静态配置可通过 `CANNBOTDSL_DS41_PROFILES=/path/to/profiles.json` 指定，JSON 的 `qli`、`qsli` 键各对应配置字典列表，字段见相应 `export_qli`、`export_qsli`；`attn_epilogue` 键为 `{"block_num": int, "tokens": [int, ...]}` 列表，字段见 `export_attn_epilogue`。只列出的配置会被替换，未列出的算子保留默认配置。全量包指全部登记算子及其默认导出配置，不表示任意静态参数组合均有二进制。

整网默认保留 `CANNBOTDSL_NATIVE_BINARY_MODE=prefer`：命中预编译变体时使用 Native，未命中时保留普通编译路径；MC2 不要求整个进程使用 `require`。独立验证二进制覆盖时可显式设置 `CANNBOTDSL_NATIVE_BINARY_MODE=require`，它会使所有 DSL 算子的 Native 未命中立即报错。设置 `CANNBOTDSL_NATIVE_BINARY_REPORT=/path/to/native-report.json` 可保存命中记录。图捕获前应预热整网实际使用的特化配置。

`--list` / `--help` 无需 CANN 环境或 wheel。实际构建前指定 DSL wheel，例如（路径请替换为实际安装位置）：

```bash
export PYTHON=/path/to/python3.12
export CANN_ENV=/path/to/Ascend/cann/set_env.sh
export CANNBOTDSL_WHEEL=/path/to/cannbotdsl-0.8.0-cp312-cp312-manylinux_2_28_x86_64.whl
./run-build.sh --group ds41
```

K3 的 MC2 使用 DSL 0.8.0 和 Ascend 950，当前支持 TP8、每 rank B8（AG 后 B64）、S8/N12/D128/H7168。构建时通过 `MC2_CANN_ROOT` 指定配套 Toolkit；除 Native 外，构建器自动将 CCU 库、严格 CCU-MS tuner 及完整性元数据装入同一个 wheel。无需另跑 `--group tp8_mc2`；该小组仍可用于只构建 MC2 和原版 ReplaySSM 对照。K3 wheel 位于 `output/groups/k3/wheels/`。

K3 也包含 `mega_moe_kimi3`。选择该算子时需要配套的 PyTorch/TorchNPU，
构建器将 Format50 host adapter 和 Native Provider 一同打进 wheel。
默认导出 EP32/TP8、每 rank 8 和 32 个 token 的配置。通过
`MEGAMOE_AOT_CONFIGS` 可指定实测 EP8 配置或其他实际运行配置。
安装后通过 `from ops.mega_moe import mega_moe` 导入。配置示例见
[MegaMoE 样例](../../samples/mc2/mega_moe_kimi3/README.md)。

构建结束前会打开实际 wheel，逐字节核对 staging 中的所有源码、Native、CCU、tuner 和清单资源。缺少 `_mc2/communication_receipt.json`、源文件或二进制哈希不符时构建失败，不发布不完整 wheel。 MC2 通信资源生成后会先核验一次；最终 wheel 核验同时检查算子选择与 staging 中实际的 MC2 模块，防止含 MC2 的包漏过检查。CCU 头文件目录保留主干的 `*-linux/pkg_inc/hcomm/ccu` 查找，兼容 x86_64 与 aarch64 Toolkit；二进制仍须在匹配的架构与 Python/SDK 环境生成。

安装 K3 wheel 后先运行 `python3 test/mega_recurrent_kda_replayssm_mc2/probe_k3_tp8_mc2.py --check-package`；这一步只用标准库，会报告实际 Python、`ops` 路径和分发名称，并核验 Native 清单、CCU 和 tuner 资源。确认 `PYTHONPATH` 或 `repo/install` 没有遮蔽新装的包，再直接运行同一个 `.py`。详见该目录的 `PROBE.md`。测试保留 Commit/AG，MC2 返回已 RS 的分片；调用方不再追加 RS。

wheel 分发名保留 `cannbot-arena-net`，Python 导入名仍为 `ops`。不要与同样提供 `ops` 的旧分发 `cannbot-arena-net-ops` 混装。

只编 MC2 的 wheel 位于 `output/operators/mega_recurrent_kda_replayssm_mc2/wheels/`，包含 MC2 的 Native、CCU、tuner 与完整性清单，不包含原版 ReplaySSM 或 Commit。K3 对照探针依赖后两者，不能拿 MC2 单算子包运行该完整对照。

出包机器上，`pytest test/mega_recurrent_kda_replayssm_mc2` 默认在导入测试模块之前跳过 MC2，直接指定其中的测试文件也会跳过；只跑这个目录时退出码仍为 0。需要时用 `--run-mc2` 显式启用。普通测试及 `net/native_package` 中不依赖硬件的打包检查照常运行。该 pytest 开关不改变构建器的 Native/CCU 编译和 wheel 完整性检查。真实 NPU/通信执行仍须通过 `qrun-next`，不能因启用测试开关绕过预约。
