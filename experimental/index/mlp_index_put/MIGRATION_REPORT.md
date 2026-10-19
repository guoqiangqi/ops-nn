# MlpIndexPut 开源迁移报告

## 1. 概述与提交信息

将美团内部算子仓 `mt_ops_all/training/mlp_index_put`（按 indices 沿第 0 轴做 index put）迁移到
昇腾社区 `ops-nn` 仓，落地于 `experimental/index/mlp_index_put`，在**保持 kernel 与 tiling 计算逻辑
不变**的前提下，使其满足社区算子目录规范、通过编译与单元测试。

| 项 | 内容 |
| --- | --- |
| 源算子 | `mt_ops_all/training/mlp_index_put` |
| 目标路径 | `ops-nn/experimental/index/mlp_index_put` |
| 归类 | `experimental/index`（与 `npu_scatter_add_bwd`、`mlp_embedding_grad` 语义同类） |
| 参考模板 | `experimental/index/mlp_embedding_grad`（同源仓、同工程结构、同测试组织）；结构基线为 `experimental/index/npu_scatter_add_bwd` |
| 算子名 | 目录 `mlp_index_put` / OpDef `MlpIndexPut` / kernel 入口 `mlp_index_put` |
| 支持芯片 | ascend910b、ascend910_93（丢弃源仓 ascend950/a5 分支） |
| 分支 | `mlp_index_put` |
| 提交 | `feat(index): 新增 MlpIndexPut 算子（按 indices 沿第 0 轴散射写入）`（本报告与算子代码在同一提交中） |

## 2. 源算子画像

- 输入：`value`(float/bf16, [M, D] 或 [M])、`indices`(int64, [M] 或 2 维)
- 输出：`output`(float/bf16, [dst, D] 或 [dst])，`dst` 由调用方预分配
- 属性：无
- tilingKey：0（唯一分支；kernel 将数据统一抽象为 `uint8_t` 按字节搬运，兼容所有 dtype）
- 算法：将 `value` 的第 `i` 行整体搬运写入 `output` 的第 `indices[i]` 行；按 `usedCoreNum` 对源行做多核切分，
  每行按 `MAX_UB`（180KB）分块经 UB 中转，`hiddenState` 以字节计（`value.dim(1)*字节数`，1 维时取 `1*字节数`）
- 源结构：OpDef 与 TilingFunc 合写在 `op_host/mlp_index_put.cpp`（源 infershape 为空实现）；kernel 为
  `extern "C" __global__ __aicore__` 单入口 + `TILING_KEY_IS` 分支。

## 3. 目标目录结构

```
experimental/index/mlp_index_put/
├── CMakeLists.txt                                   # add_modules_sources(OPTYPE/ACLNNTYPE/COMPUTE_UNIT/TILING_DIR)
├── README.md                                        # 算子说明
├── MIGRATION_REPORT.md                              # 本迁移报告
├── op_host/
│   ├── mlp_index_put_def.cpp                        # OpDef（由源 .cpp 拆分，显式 AddConfig）
│   ├── mlp_index_put_infershape.cpp                 # 新增 InferShape + InferDataType
│   └── arch22/
│       ├── mlp_index_put_tiling.h                   # 源 tiling.h（加 include guard）
│       └── mlp_index_put_tiling.cpp                 # 源 TilingFunc（改 IMPL_OP_OPTILING）
├── op_kernel/
│   ├── CMakeLists.txt                               # add_kernel_sources(ascend910b ascend910_93)
│   ├── mlp_index_put.cpp                            # 源 kernel 入口（仅加 LICENSE 头）
│   └── mlp_index_put.h                              # 源 kernel 实现（加 LICENSE/guard + kernel_tiling 引入）
└── tests/
    ├── CMakeLists.txt
    └── ut/
        ├── CMakeLists.txt
        ├── op_host/
        │   ├── CMakeLists.txt
        │   └── test_mlp_index_put_infershape.cpp
        └── op_kernel/
            ├── CMakeLists.txt                       # AddOpTestCase(mlp_index_put "ascend910B1" "")
            ├── mlp_index_put_tiling_def.h           # 独立镜像 tiling 结构 + GET_TILING_DATA
            └── test_mlp_index_put.cpp               # ICPU 功能测试
```

## 4. 源码保持情况

| 文件 | 改动 |
| --- | --- |
| `op_kernel/mlp_index_put.cpp` | **逻辑零改动**，仅新增 LICENSE 头 |
| `op_kernel/mlp_index_put.h` | **逻辑零改动**，仅加 LICENSE、include guard、`kernel_tiling/kernel_tiling.h` |
| `op_host/arch22/mlp_index_put_tiling.h` | 字段与源完全一致（`IndexPutTilingData`），仅加 LICENSE 与 include guard |
| `op_host/arch22/mlp_index_put_tiling.cpp` | TilingFunc 主体保持不变，仅做下列"必要适配" |

> 说明：为最大化 kernel 源码复用，tiling 结构体名与注册关系保持源仓原样
> `REGISTER_TILING_DATA_CLASS(MlpIndexPut, IndexPutTilingData)`，因此 `op_kernel/mlp_index_put.h`
> 中 `const IndexPutTilingData&` 的类型名无需改动。

## 5. 必要适配清单（迁移所需、不影响计算语义）

1. **拆分源单文件**：OpDef 段 → `op_host/mlp_index_put_def.cpp`；TilingFunc → `op_host/arch22/mlp_index_put_tiling.cpp`，
   结尾改为 `IMPL_OP_OPTILING(MlpIndexPut).Tiling(Tiling4MlpIndexPut);`，并置于 `namespace optiling`。
2. **芯片配置**：源 `#ifdef A2/A3/A5_COMPATIBLE` 守卫在 ops-nn 未定义，改为显式
   `this->AICore().AddConfig("ascend910b"/"ascend910_93", aicoreConfig);`，并删除 ascend950/a5 分支。
3. **aclnn 支持**：源 `ExtendCfgInfo("aclnnSupport.value","support_aclnn")` 删除该行，
   根 `CMakeLists.txt` 使用 `ACLNNTYPE aclnn`，aclnn 两段式接口由 opbuild 根据 OpDef 自动生成。其余 `ExtendCfgInfo`
   （`prebuildPattern`/`coreType`/`jitCompile`）保留。
4. **内部头替换**：源未包含 mt 内部头，而是就地定义了基于 `printf` 的 `OP_LOGE/OP_LOGW/OP_LOGI` 宏与
   隐式的 `GetSizeByDataType`/`utils.h`。迁移后改为包含 `log/log.h` 并使用标准 `OP_LOGE`；
   `GetSizeByDataType(dtype)` 用 `(dtype==DT_BF16||dtype==DT_FLOAT16) ? 2 : 4` 常量替代（本算子
   value 仅 FLOAT/BF16）。
5. **属性类型**：本算子无属性；tiling 中的 `%d` 打印按 `GetDim/GetDimNum` 的实际类型改为 `%ld`。
6. **新增 infershape**（源为空实现）：`op_host/mlp_index_put_infershape.cpp` 实现 `InferShape` 与
   `InferDataType`。由于 `output` 第 0 维（目标行数 dst）无法由 `value`/`indices` 推导、由调用方在运行时
   决定，按同类做法（参考 `experimental/index/nonzero`）将其标记为动态维 `-1`；末维（hidden）与 `value`
   一致；输出 dtype 与 `value` 一致。
7. **格式**：所有新 C++ 文件 `clang-format -i --style=file`，实测 `clang-format | diff` 为 0；
   无行尾空格，文件以单个换行结尾。

## 6. 测试设计

### kernel UT（`tests/ut/op_kernel/`，ICPU 仿真）4 例

`value` 第 `i` 行所有元素取值为 `i*D + c + 1`，`indices` 为 `[0, dst)` 内互不重复的行号，
golden 通过逐行字节拷贝构造（`output[indices[i]] = value[i]`），按字节精确比对：

1. `float` + 2 维 + 多核（M=6, D=8, dst=8, coreNum=2）
2. `bf16` + 2 维 + 多核（M=6, D=8, dst=8, coreNum=2）
3. `float` + 2 维 + 单核 + 列非 32B 对齐（M=5, D=5, dst=6, coreNum=1）
4. `bf16` + 1 维 + 单核（M=4, dst=5, coreNum=1）

tiling 由 host 端公式手动构造：`totalRows=M`、`hiddenState=D*elemBytes`、
`copyTimesPerRow=ceil(hiddenState/MAX_UB)`、`usedCoreNum=coreNum`。

### infershape UT（`tests/ut/op_host/`）3 例

1. value 2 维 → `output` shape `[-1, value.dim(1)]`
2. value 1 维 → `output` shape `[-1]`
3. `InferDataType`：输出 dtype 与 `value` 一致

## 7. 验证结果

环境：CANN 8.5.0，Atlas 910B2C（ascend910b），bisheng 真机算子编译。

| 命令 | 结果 |
| --- | --- |
| `bash build.sh --opkernel --experimental --soc=ascend910b --ops=mlp_index_put -j8` | `Build binary success!`（float/bf16 两个 kernel 均编译通过） |
| `bash build.sh --pkg --experimental --soc=ascend910b --ops=mlp_index_put -j8` | `Build package success!`，生成 `mlp_index_put_proto.h` |
| `bash build.sh -u --opkernel --experimental --soc=ascend910b --ops=mlp_index_put -j8` | `Summary: total=4, pass=4, fail=0, timeout=0` |
| `bash build.sh -u --ophost --experimental --soc=ascend910b --ops=mlp_index_put -j8` | `[  PASSED  ] 3 tests` |

### 环境备注

- `build.sh` 自检需要 `pigz` 与 `dos2unix`，本机缺失且包管理器不可用，已用等价 shim 放置
  `/usr/local/bin/{pigz,dos2unix}` 满足自检（pigz 仅包装 gzip、dos2unix 用 sed 去 CR，不影响源码）。
- `-u`（全量 UT，不带 `--opkernel`/`--ophost`）会因仓库公共测试 `tests/ut/op_graph/test_op_graph_main.cpp`
  与本地 CANN 版本不兼容（`no declaration matches CustomPassContext::GetPassName`）而失败，该问题
  与本次迁移算子无关；本次以 `-u --opkernel` 与 `-u --ophost` 的定向结果为准。

## 8. 提交内容

分支 `mlp_index_put`：

- 迁移代码 + 文档：`feat(index): 新增 MlpIndexPut 算子（按 indices 沿第 0 轴散射写入）`，
  仅包含 `experimental/index/mlp_index_put/` 目录（17 个文件），本报告 `MIGRATION_REPORT.md` 随同一提交纳入。
- 未提交：`build/`、`build_out/`、`.cannbot/`。
- 远端：`git push -u remote mlp_index_put` 推送个人 fork 并新建同名远端分支 `mlp_index_put`。
