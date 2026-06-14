# 参数推导可追溯性报告：apply_adam_d (ascend910b)

## Group: nesterov_off / nesterov_on（共享 tiling 逻辑，仅 USE_NESTEROV 不同）

### 触发条件（tiling 源码）

| 条件 | tiling 源码位置 | 说明 |
|------|----------------|------|
| `dtypeKey = C_DT_FLOAT(0)/FLOAT16(1)/BF16(27)` | apply_adam_d_tiling.cpp:161-168 `SelectTilingKey` | 由 var.dtype 映射 |
| `useNesterov = *GetAttrPointer<bool>(ATTR_USE_NESTEROV)?1:0` | apply_adam_d_tiling.cpp:172-173 | 读 attr 顺序 use_locking=0/use_nesterov=1 |
| `ASCENDC_TPL_SEL_PARAM(context, dtypeKey, useNesterov)` | apply_adam_d_tiling.cpp:175 | 低位 D_T + 高位(8bit) USE_NESTEROV |

### 内部变量 → params 等价推导

| 内部变量条件 | 计算链 | 等价 params 条件 | 写入位置 |
|-------------|--------|-----------------|---------|
| `dtypeKey == 0` | L162-163: `dataType==DT_FLOAT → C_DT_FLOAT(0)` | `dtype == float32` | per_dtype.float32.key（0 / 256） |
| `dtypeKey == 1` | L166-167: `else → C_DT_FLOAT16(1)` | `dtype == float16` | per_dtype.float16.key（1 / 257） |
| `dtypeKey == 27` | L164-165: `dataType==DT_BF16 → C_DT_BF16(27)` | `dtype == bfloat16` | per_dtype.bfloat16.key（27 / 283） |
| `useNesterov == 1` | L173 + tiling_key.h: `USE_NESTEROV` 8bit → `1<<8=256` | `use_nesterov == true` | group nesterov_on（key += 256） |
| `totalNum`（切分用） | L119-134: blockFactor=CeilAlign(CeilDiv(totalNum,coreNum),alignElem)；L149-150 ubFactor | `total_elems`（group 级取值列表） | group.total_elems（仅影响切分子分支，不影响 key） |

- TilingKey = dtypeKey + (useNesterov<<8)，与 totalNum/shape 无关。
- constraint_note 校验：S2P2 各 group constraint_note 中数值（0/1/27/256/257/283、1<<8）与本表「写入位置」逐一对应，无中间变量残留。
