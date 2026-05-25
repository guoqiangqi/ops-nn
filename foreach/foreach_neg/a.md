flowchart TD
    Start([开始]) --> HostInit[Host侧: 算子原型初始化<br/>foreach_neg_def.cpp]
    HostInit --> Tiling[Host侧: 数据类型识别 & UB切分<br/>foreach_tiling_func.cpp]

    Tiling --> Dtype{数据类型判断}

    Dtype -->|INT16| UB_INT16[按 float32<br/>预留UB内存]
    Dtype -->|INT8 / UINT8| UB_8BIT[按 half<br/>预留UB内存]
    Dtype -->|FLOAT16 /<br/>FLOAT32 /<br/>INT32 /<br/>BFLOAT16| UB_EXISTING[按原有策略<br/>预留UB内存]

    UB_INT16 --> TilingKey[下发Tiling参数<br/>包含TilingKey]
    UB_8BIT --> TilingKey
    UB_EXISTING --> TilingKey

    TilingKey --> KernelInit[Kernel侧: Init<br/>解析TilingData<br/>分配TPipe与TQue]

    KernelInit --> KeyMatch{TilingKey匹配}

    KeyMatch -->|KEY 5<br/>INT16| Inst_INT16[实例化<br/>ForeachImplictOutputLevelZeroApi<br/>&lt;int16_t, float,<br/>Sub&gt;]
    KeyMatch -->|KEY 7<br/>INT8| Inst_INT8[实例化<br/>ForeachImplictOutputLevelZeroApi<br/>&lt;int8_t, half,<br/>Sub&gt;]
    KeyMatch -->|KEY 8<br/>UINT8| Inst_UINT8[实例化<br/>ForeachImplictOutputLevelZeroApi<br/>&lt;uint8_t, half,<br/>Sub&gt;]
    KeyMatch -->|KEY 1/2/3/4<br/>已有类型| Inst_EXISTING[执行已有<br/>FLOAT/BF16/INT32<br/>计算分支]

    Inst_INT16 --> Alloc_INT16[分配 float32<br/>临时LocalTensor]
    Inst_INT8 --> Alloc_INT8[分配 half<br/>临时LocalTensor]
    Inst_UINT8 --> Alloc_UINT8[分配 half<br/>临时LocalTensor]

    Alloc_INT16 --> CopyIn_INT16[CopyIn MTE2<br/>搬运 x_int16 到UB]
    Alloc_INT8 --> CopyIn_INT8[CopyIn MTE2<br/>搬运 x_int8 到UB]
    Alloc_UINT8 --> CopyIn_UINT8[CopyIn MTE2<br/>搬运 x_uint8 到UB]

    CopyIn_INT16 --> Inner_INT16[InnerComputer V单元特化<br/>&lt;int16_t, float, op&gt;]
    CopyIn_INT8 --> Inner_INT8[InnerComputer V单元特化<br/>&lt;int8_t, half, op&gt;]
    CopyIn_UINT8 --> Inner_UINT8[InnerComputer V单元特化<br/>&lt;uint8_t, half, op&gt;]

    subgraph INT16_Compute [INT16计算流水线]
        direction TB
        Cast1_INT16[Cast: int16_t → float32] --> Compute_INT16[Sub<br/>y_float = 0 - x_float]
        Compute_INT16 --> Cast2_INT16[Cast: float32 → int16_t<br/>CAST_RINT 饱和截断]
    end

    subgraph INT8_Compute [INT8计算流水线]
        direction TB
        Cast1_INT8[Cast: int8_t → half] --> Compute_INT8[Sub<br/>y_half = 0 - x_half]
        Compute_INT8 --> Cast2_INT8[Cast: half → int8_t<br/>CAST_RINT 饱和截断]
    end

    subgraph UINT8_Compute [UINT8计算流水线]
        direction TB
        Cast1_UINT8[Cast: uint8_t → half] --> Compute_UINT8[Sub<br/>y_half = 0 - x_half]
        Compute_UINT8 --> Cast2_UINT8[Cast: half → uint8_t<br/>CAST_RINT 饱和截断]
    end

    Inner_INT16 --> INT16_Compute
    Inner_INT8 --> INT8_Compute
    Inner_UINT8 --> UINT8_Compute

    Cast2_INT16 --> CopyOut[CopyOut MTE3<br/>写回GM]
    Cast2_INT8 --> CopyOut
    Cast2_UINT8 --> CopyOut
    Inst_EXISTING --> CopyOut

    CopyOut --> TileDone{当前核<br/>Tile遍历完成?}
    TileDone -->|否| KeyMatch
    TileDone -->|是| End([结束])
