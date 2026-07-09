# ApplyTopKTopPWithSorted 310P 迁移 — 会话交接

## 仓库
- gitcode: https://gitcode.com/gcw_QnqOAGbO/ops-nn_5471_3392.git
- 分支: apply_top_k_top_p_310P
- 本地: C:\Users\neoloeg\Desktop\ops-nn

## 当前状态: 三条 KEY 全 PASS,迁移完成

| KEY | 语义 | 310P 实现 | 状态 |
|---|---|---|---|
| 0 | top-k+top-p | arch20/ Process(outTensor+DataCopy / 奇偶SetValue, 任意vocab) | PASS |
| 1 | top-k only | arch20/ ProcessTopK(mode_=1, kthValue过滤, 无softmax/cumsum) | PASS |
| 2 | top-p only | arch20/ 重定向→Process(mode_=2, kthValue=-1e30f) | PASS |

## 目录结构
```
op_kernel/
├── arch20/                              ← 310P 专用(__CCE_AICORE__==200 时 include)
│   ├── apply_top_k_top_p_with_sorted.h  (310P 迁移版)
│   └── apply_top_p_with_sorted.h
├── apply_top_k_top_p_with_sorted.h      ← 原始版(其他 NPU, DataCopyPad)
├── apply_top_p_with_sorted.h            ← 原始版
└── apply_top_k_top_p_with_sorted.cpp    ← #if 选 include arch20/ 或根
op_host/
├── config/ascend310p/                   ← fp32+fp16(无bf16)
├── *_def.cpp                            ← 已加 ascend310p AICore config
└── *_tiling.cpp                         ← workspace +batchSize*64(残块)
docs/
├── 310p_migration_guide.md             ← 迁移经验(约束/模式/踩坑/同步)
└── cann_dev_commands.md                ← 实用命令(编译/测试/调试)
```

## 310P 关键约束(踩过的坑)
1. SetValue 写 GM 不落盘 → 用 DataCopy(MTE3)或 outTensor+DataCopy
2. DataCopyPad 编译过但运行写 0 → 用 DataCopy+SetValue 替代
3. __CCE_AICORE__ == 200(不是220, 220是910b)
4. 跨核 workspace 读不可靠 → 每核读自己 save 的
5. 多核同 cache line(64B)互踩 → 奇偶分组(vocab>=16 时隔行不共享)
6. 无原生 bf16 → #define bfloat16_t int16_t(仅 arch20/)
7. Ascend printf varargs: %u 放 %f 之前(否则对齐错乱)
8. k>vocab 要 clamp(kEff=min(k,vocab))

## 编译+测试命令
```bash
source /usr/local/Ascend/cann-9.0.0/set_env.sh
export ASCEND_SLOG_PRINT_TO_STDOUT=1
export ASCEND_GLOBAL_LOG_LEVEL=3
rm -rf build/tbe/ascendc build/tbe/temp/* build/binary/ascend310p
bash build.sh --pkg --ops=apply_top_k_top_p_with_sorted --soc=ascend310p --vendor_name=customize -j16 -O3 2>&1 | tee build_310p.log
build_out/cann-ops-nn-customize_linux-aarch64.run
export LD_LIBRARY_PATH=/usr/local/Ascend/cann-9.0.0/opp/vendors/customize_nn/op_api/lib/:${LD_LIBRARY_PATH}
bash build.sh --run_example apply_top_k_top_p_with_sorted eager cust --vendor_name=customize | tee build_310p_test.log
```

## test 参数
```c
const int mode = 0;  // 0=both(p,k), 1=top-k only(p=nullptr), 2=top-p only(k=nullptr)
```

## 推送
```bash
git add -A && git commit -m "<message>" && git push origin apply_top_k_top_p_310P
```

## 可能的后续任务
- bf16 路径验证(目前只测了 fp32)
- fp16 路径验证
- 清理 arch20/ .h 里的 #if guard(arch20 是 310P 专用, #if==200 恒 true, 可简化)
- 旧 KEY=1 helper 函数(ProcessKLtKMaxTopK 等)在 arch20/ 里是死代码,可删
- 性能优化(SetValue scatter 比 DataCopy 慢, 大 vocab 时)
