# FfnWorkerBatching golden 与测试方式

> 其余算子的 `04_golden/` 只放一份指向 ops-nn `tests/assets/` 的指针，因为那些算子的
> golden 由 TTK 直接加载执行。**本算子不适用**，原因见下，所以本目录随件带走整套外部测试方式。

## 一、为什么 TTK 跑不了：输入是二级指针

算子唯一输入 `schedule_context` 是一个 **1024 字节结构体**（`static_assert(sizeof(ScheduleContext)==1024)`），
结构体内部存的不是数据本身，而是**设备内存地址**：

```cpp
struct FfnArea {
    uint64_t token_info_buf;        // Points to device memory.
    uint64_t token_info_buf_size;
    uint64_t token_data_buf;        // Points to device memory.
    uint64_t token_data_buf_size;
    ...
};
```

真正的 token 数据要经这两个地址二次解引用才能拿到。构造一次合法输入必须：
先 `aclrtMalloc` 出 token_info / token_data 两块设备缓冲并灌数据，再把返回的**设备地址回填**
进 1024B 结构体，最后把结构体作为 INT8 `[1024]` 张量下发。

TTK 的输入生成是「按 shape/dtype/range 生成随机张量」，**没有分配设备缓冲并回填地址的能力**，
随机字节填出来的 `token_info_buf` 是野指针，一跑就崩。这不是精度或判据问题，是喂数模型不匹配。

叠加第二个原因：本算子为非计算类，`03_spec.yaml` 声明
`math_semantics.reference_oracle.absent: true`——不存在单一 torch/numpy callable 能表达
「解析 1024B 调度上下文 + 多字段 gather + group_listing」，也就没有 TTK 意义上的 golden 可注册。

## 二、本目录内容

```
04_golden/
├── GOLDEN_REF.md   本文件(定位与判据)
├── HOWTO.md        **测试指导**:各通路完整命令、出包绕坑、场景覆盖矩阵、上游缺陷修复记录
├── golden/
│   └── ffn_worker_batching_golden.py   golden(torch 拼接)+ compare() 二进制对拍
├── harness/        两条通路的测试驱动(可直接编译运行,内含 ScheduleContext 构造与地址回填)
│   ├── test_aclnn_ffn_worker_batching.cpp    aclnn 通路(aclnnFfnWorkerBatchingGetWorkspaceSize + aclnnFfnWorkerBatching)
│   └── test_geir_ffn_worker_batching.cpp     GE 图通路(GEIR 构图 + RunGraph)
└── cases/          用例集(全部 api_name=aclnnFfnWorkerBatching)
    ├── aclnnFfnWorkerBatching_l0_test_cases.csv              5 例   基础功能
    ├── aclnnFfnWorkerBatching_l1_test_cases.csv            515 例   主体泛化
    ├── aclnnFfnWorkerBatching_l2_test_cases.csv             13 例   边界/极端
    ├── aclnnFfnWorkerBatching_generalization_cases.csv      28 例   H 维盲区 + 大 Y 多核 + 交叉极限
    └── ffn_wb_norm_ttk_kernel_cases.csv                      2 例   TTK 格式样例(仅留格式参照,不可实跑,原因见上)
```

`harness/` 两个驱动取自算子仓 `ops-transformer` 的
`ffn/ffn_worker_batching/examples/`，随交付件带走以便脱离算子仓复现。

## 三、golden 与判据

**golden 实现**：`golden/ffn_worker_batching_golden.py`，**torch 算子拼接**（禁 numpy 纯公式，红线 R3）。
三步语义各自对应的 torch 算子：

1. `torch.argsort(expert_ids, stable=True)` —— 稳定排序，被 mask 的置极大值自然排末尾；
2. `torch.index_select` —— 按 gather_idx **原样字节搬运** `y` / `dynamic_scale`，并查表得
   `session` / `micro_batch` / `token` / `expert_offset`；
3. `torch.bincount` —— 每专家计数得 `group_list`；组内偏移由 `searchsorted` + `arange - 组起点` 得到。

**这个拼法与竞品同算法**：A100 竞品 baseline 实测每例 17 次 kernel launch，拆开正是
`fill_reverse_indices/reduce`(argsort) + `vectorized_gather`(gather) + `kernelHistogram1D`(histogram)。
因此同一份实现 `device="cuda"` 即三方腿（`FfnWorkerBatchingCompose`），满足「compose 须与算子同算法」。

语义由 spec 的 invariants（`output_shape_static_contract` / `no_leak_intermediate_indices`）
加 boundary / extreme 机器断言共同锚定。此为 `reference_oracle.absent=true` 的合法替代。

**判据**：全部输出为整数索引或原样字节搬运，无浮点算术误差，验收 = 与 CPU golden
**二进制一致**（`torch.equal`，rtol = atol = 0，metric = bitwise_equal）。
标准来源 `ops-precision-standard → 非计算类标准`；`03_spec.yaml`
`determinism.bitwise_reproducible: true`。A5 与 A2 同一口径。

## 四、实测状态

四档验证结果见 `05_test_result/`(泛化 952 / 新精度 150 含三方 / 性能 200 / 通路 168),
复现命令见各档说明块的「复现方法」项与本目录 `HOWTO.md`。
