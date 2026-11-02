## Shape 大小占比与容量边界

证据目录：.。

声明统计，不代表语义覆盖或执行通过。每用例取最大输入元素数；未知、非法、缺省及禁用用例保留在分母。GEIR 单列，L0+L1 累加数量后计算。

空=0，单元素=1，小=2–1024，中=1025–1048576，大=1048577–16777216，超大>16777216。

| 接口/路由/Level | 用例数 | empty | one | small | medium | large | huge | unknown | invalid | absent |
|---|---:|---|---|---|---|---|---|---|---|---|
| aclnn/aclnn/L0+L1 | 606 | 6 (0.99%) | 24 (3.96%) | 216 (35.64%) | 202 (33.33%) | 59 (9.74%) | 99 (16.34%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| aclnn/aclnn/L1 | 606 | 6 (0.99%) | 24 (3.96%) | 216 (35.64%) | 202 (33.33%) | 59 (9.74%) | 99 (16.34%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| kernel/kernel/L0+L1 | 100 | 0 (0.00%) | 2 (2.00%) | 94 (94.00%) | 4 (4.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| kernel/kernel/L1 | 100 | 0 (0.00%) | 2 (2.00%) | 94 (94.00%) | 4 (4.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |

### 输入/输出完整性与逐参数分布

complete 只表示可解析；TensorList/符号尺寸未解出时保留 unknown。参数别名未确认时不合计总容量。

- aclnn/aclnn/L0+L1：输入 {'complete': 606}；输出 {'complete': 606}；禁用 0；启用未知 0
  - tensor[0]：empty=6 (0.99%)；one=26 (4.29%)；small=214 (35.31%)；medium=202 (33.33%)；large=59 (9.74%)；huge=99 (16.34%)
  - tensor[1]：empty=6 (0.99%)；one=105 (17.33%)；small=197 (32.51%)；medium=167 (27.56%)；large=48 (7.92%)；huge=83 (13.70%)
  - tensor[2]：empty=6 (0.99%)；one=24 (3.96%)；small=216 (35.64%)；medium=202 (33.33%)；large=59 (9.74%)；huge=99 (16.34%)
- aclnn/aclnn/L1：输入 {'complete': 606}；输出 {'complete': 606}；禁用 0；启用未知 0
  - tensor[0]：empty=6 (0.99%)；one=26 (4.29%)；small=214 (35.31%)；medium=202 (33.33%)；large=59 (9.74%)；huge=99 (16.34%)
  - tensor[1]：empty=6 (0.99%)；one=105 (17.33%)；small=197 (32.51%)；medium=167 (27.56%)；large=48 (7.92%)；huge=83 (13.70%)
  - tensor[2]：empty=6 (0.99%)；one=24 (3.96%)；small=216 (35.64%)；medium=202 (33.33%)；large=59 (9.74%)；huge=99 (16.34%)
- kernel/kernel/L0+L1：输入 {'complete': 100}；输出 {'complete': 100}；禁用 0；启用未知 0
  - input[0]：one=2 (2.00%)；small=94 (94.00%)；medium=4 (4.00%)
  - input[1]：one=2 (2.00%)；small=94 (94.00%)；medium=4 (4.00%)
  - output[0]：one=2 (2.00%)；small=94 (94.00%)；medium=4 (4.00%)
- kernel/kernel/L1：输入 {'complete': 100}；输出 {'complete': 100}；禁用 0；启用未知 0
  - input[0]：one=2 (2.00%)；small=94 (94.00%)；medium=4 (4.00%)
  - input[1]：one=2 (2.00%)；small=94 (94.00%)；medium=4 (4.00%)
  - output[0]：one=2 (2.00%)；small=94 (94.00%)；medium=4 (4.00%)

### int32 / 4G 元素 / 4GiB 字节见证

int32_max=2147483647；four_g=4294967296。dimension/numel 单位为元素，bytes 为字节；输入 dtype=int32 不等于索引宽度。
分别检查 T−1/T/T+1 及更大值；字节边界需结合 dtype 位宽、布局和对齐选择最近合法点。uint1 逻辑位宽为 1，TTK 物理载体为 8 位。物理容量仅在明确 ND storage shape 时计算，不代表峰值内存。
最近观测不是最近合法边界；缺见证不能自动判不支持。公开能力未知为 GAP，设备执行未由统计验证。

| 接口/路由/Level | 参数/dtype | 指标/阈值 | 下/等/上/未知/缺省 | T−1/T/T+1 观测数 | dtype 字节候选 | 最近下侧 | 等值 | 最近上侧 |
|---|---|---|---|---|---|---|---|---|
| aclnn/aclnn/L0+L1 | tensor[0]/float16 | declared_storage_bytes/4294967296 | 0/0/0/304/0 | 0/0/0 | — | 无见证 | 无见证 | 无见证 |
| aclnn/aclnn/L0+L1 | tensor[0]/float16 | declared_storage_bytes/2147483647 | 0/0/0/304/0 | 0/0/0 | — | 无见证 | 无见证 | 无见证 |
| aclnn/aclnn/L0+L1 | tensor[0]/float16 | dimension/4294967296 | 836/0/0/0/0 | 0/0/0 | — | 2102304319；aclnnFusedBiasLeakyReluGrad_L1_088 shape=(2102304319,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 89 轴 0) | 无见证 | 无见证 |
| aclnn/aclnn/L0+L1 | tensor[0]/float16 | dimension/2147483647 | 836/0/0/0/0 | 0/0/0 | — | 2102304319；aclnnFusedBiasLeakyReluGrad_L1_088 shape=(2102304319,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 89 轴 0) | 无见证 | 无见证 |
| aclnn/aclnn/L0+L1 | tensor[0]/float16 | logical_bytes/4294967296 | 304/0/0/0/0 | 0/0/0 | {'below': 4294967294, 'equal': 4294967296, 'above': 4294967298} | 4204608638；aclnnFusedBiasLeakyReluGrad_L1_088 shape=(2102304319,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 89 轴 None) | 无见证 | 无见证 |
| aclnn/aclnn/L0+L1 | tensor[0]/float16 | logical_bytes/2147483647 | 298/0/6/0/0 | 0/0/0 | {'below': 2147483646, 'equal': None, 'above': 2147483648} | 1700090328；aclnnFusedBiasLeakyReluGrad_L1_186 shape=(3, 332, 853459) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 187 轴 None) | 无见证 | 2944323388；aclnnFusedBiasLeakyReluGrad_L1_454 shape=(1472161694,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 455 轴 None) |
| aclnn/aclnn/L0+L1 | tensor[0]/float16 | numel/4294967296 | 304/0/0/0/0 | 0/0/0 | — | 2102304319；aclnnFusedBiasLeakyReluGrad_L1_088 shape=(2102304319,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 89 轴 None) | 无见证 | 无见证 |
| aclnn/aclnn/L0+L1 | tensor[0]/float16 | numel/2147483647 | 304/0/0/0/0 | 0/0/0 | — | 2102304319；aclnnFusedBiasLeakyReluGrad_L1_088 shape=(2102304319,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 89 轴 None) | 无见证 | 无见证 |
| aclnn/aclnn/L0+L1 | tensor[0]/float32 | declared_storage_bytes/4294967296 | 0/0/0/302/0 | 0/0/0 | — | 无见证 | 无见证 | 无见证 |
| aclnn/aclnn/L0+L1 | tensor[0]/float32 | declared_storage_bytes/2147483647 | 0/0/0/302/0 | 0/0/0 | — | 无见证 | 无见证 | 无见证 |
| aclnn/aclnn/L0+L1 | tensor[0]/float32 | dimension/4294967296 | 828/0/0/0/0 | 0/0/0 | — | 1621557732；aclnnFusedBiasLeakyReluGrad_L1_471 shape=(1621557732,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 472 轴 0) | 无见证 | 无见证 |
| aclnn/aclnn/L0+L1 | tensor[0]/float32 | dimension/2147483647 | 828/0/0/0/0 | 0/0/0 | — | 1621557732；aclnnFusedBiasLeakyReluGrad_L1_471 shape=(1621557732,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 472 轴 0) | 无见证 | 无见证 |
| aclnn/aclnn/L0+L1 | tensor[0]/float32 | logical_bytes/4294967296 | 293/0/9/0/0 | 0/0/0 | {'below': 4294967292, 'equal': 4294967296, 'above': 4294967300} | 2906636040；aclnnFusedBiasLeakyReluGrad_L1_275 shape=(46, 32571, 485) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 276 轴 None) | 无见证 | 4591048140；aclnnFusedBiasLeakyReluGrad_L1_370 shape=(17705, 21, 441, 7) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 371 轴 None) |
| aclnn/aclnn/L0+L1 | tensor[0]/float32 | logical_bytes/2147483647 | 288/0/14/0/0 | 0/0/0 | {'below': 2147483644, 'equal': None, 'above': 2147483648} | 1782570304；aclnnFusedBiasLeakyReluGrad_L1_379 shape=(445642576,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 380 轴 None) | 无见证 | 2264639580；aclnnFusedBiasLeakyReluGrad_L1_061 shape=(57449, 15, 3, 219) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 62 轴 None) |
| aclnn/aclnn/L0+L1 | tensor[0]/float32 | numel/4294967296 | 302/0/0/0/0 | 0/0/0 | — | 1760960388；aclnnFusedBiasLeakyReluGrad_L1_403 shape=(149196, 11803) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 404 轴 None) | 无见证 | 无见证 |
| aclnn/aclnn/L0+L1 | tensor[0]/float32 | numel/2147483647 | 302/0/0/0/0 | 0/0/0 | — | 1760960388；aclnnFusedBiasLeakyReluGrad_L1_403 shape=(149196, 11803) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 404 轴 None) | 无见证 | 无见证 |
| aclnn/aclnn/L0+L1 | tensor[1]/float16 | declared_storage_bytes/4294967296 | 0/0/0/304/0 | 0/0/0 | — | 无见证 | 无见证 | 无见证 |
| aclnn/aclnn/L0+L1 | tensor[1]/float16 | declared_storage_bytes/2147483647 | 0/0/0/304/0 | 0/0/0 | — | 无见证 | 无见证 | 无见证 |
| aclnn/aclnn/L0+L1 | tensor[1]/float16 | dimension/4294967296 | 775/0/0/0/0 | 0/0/0 | — | 2102304319；aclnnFusedBiasLeakyReluGrad_L1_088 shape=(2102304319,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 89 轴 0) | 无见证 | 无见证 |
| aclnn/aclnn/L0+L1 | tensor[1]/float16 | dimension/2147483647 | 775/0/0/0/0 | 0/0/0 | — | 2102304319；aclnnFusedBiasLeakyReluGrad_L1_088 shape=(2102304319,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 89 轴 0) | 无见证 | 无见证 |
| aclnn/aclnn/L0+L1 | tensor[1]/float16 | logical_bytes/4294967296 | 304/0/0/0/0 | 0/0/0 | {'below': 4294967294, 'equal': 4294967296, 'above': 4294967298} | 4204608638；aclnnFusedBiasLeakyReluGrad_L1_088 shape=(2102304319,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 89 轴 None) | 无见证 | 无见证 |
| aclnn/aclnn/L0+L1 | tensor[1]/float16 | logical_bytes/2147483647 | 299/0/5/0/0 | 0/0/0 | {'below': 2147483646, 'equal': None, 'above': 2147483648} | 1700090328；aclnnFusedBiasLeakyReluGrad_L1_186 shape=(3, 332, 853459) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 187 轴 None) | 无见证 | 2944323388；aclnnFusedBiasLeakyReluGrad_L1_454 shape=(1472161694,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 455 轴 None) |
| aclnn/aclnn/L0+L1 | tensor[1]/float16 | numel/4294967296 | 304/0/0/0/0 | 0/0/0 | — | 2102304319；aclnnFusedBiasLeakyReluGrad_L1_088 shape=(2102304319,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 89 轴 None) | 无见证 | 无见证 |
| aclnn/aclnn/L0+L1 | tensor[1]/float16 | numel/2147483647 | 304/0/0/0/0 | 0/0/0 | — | 2102304319；aclnnFusedBiasLeakyReluGrad_L1_088 shape=(2102304319,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 89 轴 None) | 无见证 | 无见证 |
| aclnn/aclnn/L0+L1 | tensor[1]/float32 | declared_storage_bytes/4294967296 | 0/0/0/302/0 | 0/0/0 | — | 无见证 | 无见证 | 无见证 |
| aclnn/aclnn/L0+L1 | tensor[1]/float32 | declared_storage_bytes/2147483647 | 0/0/0/302/0 | 0/0/0 | — | 无见证 | 无见证 | 无见证 |
| aclnn/aclnn/L0+L1 | tensor[1]/float32 | dimension/4294967296 | 780/0/0/0/0 | 0/0/0 | — | 1404255795；aclnnFusedBiasLeakyReluGrad_L1_309 shape=(1404255795,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 310 轴 0) | 无见证 | 无见证 |
| aclnn/aclnn/L0+L1 | tensor[1]/float32 | dimension/2147483647 | 780/0/0/0/0 | 0/0/0 | — | 1404255795；aclnnFusedBiasLeakyReluGrad_L1_309 shape=(1404255795,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 310 轴 0) | 无见证 | 无见证 |
| aclnn/aclnn/L0+L1 | tensor[1]/float32 | logical_bytes/4294967296 | 296/0/6/0/0 | 0/0/0 | {'below': 4294967292, 'equal': 4294967296, 'above': 4294967300} | 2906636040；aclnnFusedBiasLeakyReluGrad_L1_275 shape=(46, 32571, 485) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 276 轴 None) | 无见证 | 4591048140；aclnnFusedBiasLeakyReluGrad_L1_370 shape=(17705, 21, 441, 7) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 371 轴 None) |
| aclnn/aclnn/L0+L1 | tensor[1]/float32 | logical_bytes/2147483647 | 291/0/11/0/0 | 0/0/0 | {'below': 2147483644, 'equal': None, 'above': 2147483648} | 1782570304；aclnnFusedBiasLeakyReluGrad_L1_379 shape=(445642576,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 380 轴 None) | 无见证 | 2264639580；aclnnFusedBiasLeakyReluGrad_L1_061 shape=(57449, 15, 3, 219) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 62 轴 None) |
| aclnn/aclnn/L0+L1 | tensor[1]/float32 | numel/4294967296 | 302/0/0/0/0 | 0/0/0 | — | 1760960388；aclnnFusedBiasLeakyReluGrad_L1_403 shape=(149196, 11803) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 404 轴 None) | 无见证 | 无见证 |
| aclnn/aclnn/L0+L1 | tensor[1]/float32 | numel/2147483647 | 302/0/0/0/0 | 0/0/0 | — | 1760960388；aclnnFusedBiasLeakyReluGrad_L1_403 shape=(149196, 11803) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 404 轴 None) | 无见证 | 无见证 |
| aclnn/aclnn/L0+L1 | tensor[2]/float16 | declared_storage_bytes/4294967296 | 0/0/0/304/0 | 0/0/0 | — | 无见证 | 无见证 | 无见证 |
| aclnn/aclnn/L0+L1 | tensor[2]/float16 | declared_storage_bytes/2147483647 | 0/0/0/304/0 | 0/0/0 | — | 无见证 | 无见证 | 无见证 |
| aclnn/aclnn/L0+L1 | tensor[2]/float16 | dimension/4294967296 | 840/0/0/0/0 | 0/0/0 | — | 2102304319；aclnnFusedBiasLeakyReluGrad_L1_088 shape=(2102304319,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 89 轴 0) | 无见证 | 无见证 |
| aclnn/aclnn/L0+L1 | tensor[2]/float16 | dimension/2147483647 | 840/0/0/0/0 | 0/0/0 | — | 2102304319；aclnnFusedBiasLeakyReluGrad_L1_088 shape=(2102304319,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 89 轴 0) | 无见证 | 无见证 |
| aclnn/aclnn/L0+L1 | tensor[2]/float16 | logical_bytes/4294967296 | 304/0/0/0/0 | 0/0/0 | {'below': 4294967294, 'equal': 4294967296, 'above': 4294967298} | 4204608638；aclnnFusedBiasLeakyReluGrad_L1_088 shape=(2102304319,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 89 轴 None) | 无见证 | 无见证 |
| aclnn/aclnn/L0+L1 | tensor[2]/float16 | logical_bytes/2147483647 | 298/0/6/0/0 | 0/0/0 | {'below': 2147483646, 'equal': None, 'above': 2147483648} | 1700090328；aclnnFusedBiasLeakyReluGrad_L1_186 shape=(3, 332, 853459) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 187 轴 None) | 无见证 | 2944323388；aclnnFusedBiasLeakyReluGrad_L1_454 shape=(1472161694,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 455 轴 None) |
| aclnn/aclnn/L0+L1 | tensor[2]/float16 | numel/4294967296 | 304/0/0/0/0 | 0/0/0 | — | 2102304319；aclnnFusedBiasLeakyReluGrad_L1_088 shape=(2102304319,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 89 轴 None) | 无见证 | 无见证 |
| aclnn/aclnn/L0+L1 | tensor[2]/float16 | numel/2147483647 | 304/0/0/0/0 | 0/0/0 | — | 2102304319；aclnnFusedBiasLeakyReluGrad_L1_088 shape=(2102304319,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 89 轴 None) | 无见证 | 无见证 |
| aclnn/aclnn/L0+L1 | tensor[2]/float32 | declared_storage_bytes/4294967296 | 0/0/0/302/0 | 0/0/0 | — | 无见证 | 无见证 | 无见证 |
| aclnn/aclnn/L0+L1 | tensor[2]/float32 | declared_storage_bytes/2147483647 | 0/0/0/302/0 | 0/0/0 | — | 无见证 | 无见证 | 无见证 |
| aclnn/aclnn/L0+L1 | tensor[2]/float32 | dimension/4294967296 | 834/0/0/0/0 | 0/0/0 | — | 1621557732；aclnnFusedBiasLeakyReluGrad_L1_471 shape=(1621557732,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 472 轴 0) | 无见证 | 无见证 |
| aclnn/aclnn/L0+L1 | tensor[2]/float32 | dimension/2147483647 | 834/0/0/0/0 | 0/0/0 | — | 1621557732；aclnnFusedBiasLeakyReluGrad_L1_471 shape=(1621557732,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 472 轴 0) | 无见证 | 无见证 |
| aclnn/aclnn/L0+L1 | tensor[2]/float32 | logical_bytes/4294967296 | 293/0/9/0/0 | 0/0/0 | {'below': 4294967292, 'equal': 4294967296, 'above': 4294967300} | 2906636040；aclnnFusedBiasLeakyReluGrad_L1_275 shape=(46, 32571, 485) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 276 轴 None) | 无见证 | 4591048140；aclnnFusedBiasLeakyReluGrad_L1_370 shape=(17705, 21, 441, 7) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 371 轴 None) |
| aclnn/aclnn/L0+L1 | tensor[2]/float32 | logical_bytes/2147483647 | 288/0/14/0/0 | 0/0/0 | {'below': 2147483644, 'equal': None, 'above': 2147483648} | 1782570304；aclnnFusedBiasLeakyReluGrad_L1_379 shape=(445642576,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 380 轴 None) | 无见证 | 2264639580；aclnnFusedBiasLeakyReluGrad_L1_061 shape=(57449, 15, 3, 219) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 62 轴 None) |
| aclnn/aclnn/L0+L1 | tensor[2]/float32 | numel/4294967296 | 302/0/0/0/0 | 0/0/0 | — | 1760960388；aclnnFusedBiasLeakyReluGrad_L1_403 shape=(149196, 11803) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 404 轴 None) | 无见证 | 无见证 |
| aclnn/aclnn/L0+L1 | tensor[2]/float32 | numel/2147483647 | 302/0/0/0/0 | 0/0/0 | — | 1760960388；aclnnFusedBiasLeakyReluGrad_L1_403 shape=(149196, 11803) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 404 轴 None) | 无见证 | 无见证 |
| aclnn/aclnn/L1 | tensor[0]/float16 | declared_storage_bytes/4294967296 | 0/0/0/304/0 | 0/0/0 | — | 无见证 | 无见证 | 无见证 |
| aclnn/aclnn/L1 | tensor[0]/float16 | declared_storage_bytes/2147483647 | 0/0/0/304/0 | 0/0/0 | — | 无见证 | 无见证 | 无见证 |
| aclnn/aclnn/L1 | tensor[0]/float16 | dimension/4294967296 | 836/0/0/0/0 | 0/0/0 | — | 2102304319；aclnnFusedBiasLeakyReluGrad_L1_088 shape=(2102304319,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 89 轴 0) | 无见证 | 无见证 |
| aclnn/aclnn/L1 | tensor[0]/float16 | dimension/2147483647 | 836/0/0/0/0 | 0/0/0 | — | 2102304319；aclnnFusedBiasLeakyReluGrad_L1_088 shape=(2102304319,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 89 轴 0) | 无见证 | 无见证 |
| aclnn/aclnn/L1 | tensor[0]/float16 | logical_bytes/4294967296 | 304/0/0/0/0 | 0/0/0 | {'below': 4294967294, 'equal': 4294967296, 'above': 4294967298} | 4204608638；aclnnFusedBiasLeakyReluGrad_L1_088 shape=(2102304319,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 89 轴 None) | 无见证 | 无见证 |
| aclnn/aclnn/L1 | tensor[0]/float16 | logical_bytes/2147483647 | 298/0/6/0/0 | 0/0/0 | {'below': 2147483646, 'equal': None, 'above': 2147483648} | 1700090328；aclnnFusedBiasLeakyReluGrad_L1_186 shape=(3, 332, 853459) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 187 轴 None) | 无见证 | 2944323388；aclnnFusedBiasLeakyReluGrad_L1_454 shape=(1472161694,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 455 轴 None) |
| aclnn/aclnn/L1 | tensor[0]/float16 | numel/4294967296 | 304/0/0/0/0 | 0/0/0 | — | 2102304319；aclnnFusedBiasLeakyReluGrad_L1_088 shape=(2102304319,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 89 轴 None) | 无见证 | 无见证 |
| aclnn/aclnn/L1 | tensor[0]/float16 | numel/2147483647 | 304/0/0/0/0 | 0/0/0 | — | 2102304319；aclnnFusedBiasLeakyReluGrad_L1_088 shape=(2102304319,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 89 轴 None) | 无见证 | 无见证 |
| aclnn/aclnn/L1 | tensor[0]/float32 | declared_storage_bytes/4294967296 | 0/0/0/302/0 | 0/0/0 | — | 无见证 | 无见证 | 无见证 |
| aclnn/aclnn/L1 | tensor[0]/float32 | declared_storage_bytes/2147483647 | 0/0/0/302/0 | 0/0/0 | — | 无见证 | 无见证 | 无见证 |
| aclnn/aclnn/L1 | tensor[0]/float32 | dimension/4294967296 | 828/0/0/0/0 | 0/0/0 | — | 1621557732；aclnnFusedBiasLeakyReluGrad_L1_471 shape=(1621557732,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 472 轴 0) | 无见证 | 无见证 |
| aclnn/aclnn/L1 | tensor[0]/float32 | dimension/2147483647 | 828/0/0/0/0 | 0/0/0 | — | 1621557732；aclnnFusedBiasLeakyReluGrad_L1_471 shape=(1621557732,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 472 轴 0) | 无见证 | 无见证 |
| aclnn/aclnn/L1 | tensor[0]/float32 | logical_bytes/4294967296 | 293/0/9/0/0 | 0/0/0 | {'below': 4294967292, 'equal': 4294967296, 'above': 4294967300} | 2906636040；aclnnFusedBiasLeakyReluGrad_L1_275 shape=(46, 32571, 485) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 276 轴 None) | 无见证 | 4591048140；aclnnFusedBiasLeakyReluGrad_L1_370 shape=(17705, 21, 441, 7) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 371 轴 None) |
| aclnn/aclnn/L1 | tensor[0]/float32 | logical_bytes/2147483647 | 288/0/14/0/0 | 0/0/0 | {'below': 2147483644, 'equal': None, 'above': 2147483648} | 1782570304；aclnnFusedBiasLeakyReluGrad_L1_379 shape=(445642576,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 380 轴 None) | 无见证 | 2264639580；aclnnFusedBiasLeakyReluGrad_L1_061 shape=(57449, 15, 3, 219) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 62 轴 None) |
| aclnn/aclnn/L1 | tensor[0]/float32 | numel/4294967296 | 302/0/0/0/0 | 0/0/0 | — | 1760960388；aclnnFusedBiasLeakyReluGrad_L1_403 shape=(149196, 11803) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 404 轴 None) | 无见证 | 无见证 |
| aclnn/aclnn/L1 | tensor[0]/float32 | numel/2147483647 | 302/0/0/0/0 | 0/0/0 | — | 1760960388；aclnnFusedBiasLeakyReluGrad_L1_403 shape=(149196, 11803) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 404 轴 None) | 无见证 | 无见证 |
| aclnn/aclnn/L1 | tensor[1]/float16 | declared_storage_bytes/4294967296 | 0/0/0/304/0 | 0/0/0 | — | 无见证 | 无见证 | 无见证 |
| aclnn/aclnn/L1 | tensor[1]/float16 | declared_storage_bytes/2147483647 | 0/0/0/304/0 | 0/0/0 | — | 无见证 | 无见证 | 无见证 |
| aclnn/aclnn/L1 | tensor[1]/float16 | dimension/4294967296 | 775/0/0/0/0 | 0/0/0 | — | 2102304319；aclnnFusedBiasLeakyReluGrad_L1_088 shape=(2102304319,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 89 轴 0) | 无见证 | 无见证 |
| aclnn/aclnn/L1 | tensor[1]/float16 | dimension/2147483647 | 775/0/0/0/0 | 0/0/0 | — | 2102304319；aclnnFusedBiasLeakyReluGrad_L1_088 shape=(2102304319,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 89 轴 0) | 无见证 | 无见证 |
| aclnn/aclnn/L1 | tensor[1]/float16 | logical_bytes/4294967296 | 304/0/0/0/0 | 0/0/0 | {'below': 4294967294, 'equal': 4294967296, 'above': 4294967298} | 4204608638；aclnnFusedBiasLeakyReluGrad_L1_088 shape=(2102304319,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 89 轴 None) | 无见证 | 无见证 |
| aclnn/aclnn/L1 | tensor[1]/float16 | logical_bytes/2147483647 | 299/0/5/0/0 | 0/0/0 | {'below': 2147483646, 'equal': None, 'above': 2147483648} | 1700090328；aclnnFusedBiasLeakyReluGrad_L1_186 shape=(3, 332, 853459) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 187 轴 None) | 无见证 | 2944323388；aclnnFusedBiasLeakyReluGrad_L1_454 shape=(1472161694,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 455 轴 None) |
| aclnn/aclnn/L1 | tensor[1]/float16 | numel/4294967296 | 304/0/0/0/0 | 0/0/0 | — | 2102304319；aclnnFusedBiasLeakyReluGrad_L1_088 shape=(2102304319,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 89 轴 None) | 无见证 | 无见证 |
| aclnn/aclnn/L1 | tensor[1]/float16 | numel/2147483647 | 304/0/0/0/0 | 0/0/0 | — | 2102304319；aclnnFusedBiasLeakyReluGrad_L1_088 shape=(2102304319,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 89 轴 None) | 无见证 | 无见证 |
| aclnn/aclnn/L1 | tensor[1]/float32 | declared_storage_bytes/4294967296 | 0/0/0/302/0 | 0/0/0 | — | 无见证 | 无见证 | 无见证 |
| aclnn/aclnn/L1 | tensor[1]/float32 | declared_storage_bytes/2147483647 | 0/0/0/302/0 | 0/0/0 | — | 无见证 | 无见证 | 无见证 |
| aclnn/aclnn/L1 | tensor[1]/float32 | dimension/4294967296 | 780/0/0/0/0 | 0/0/0 | — | 1404255795；aclnnFusedBiasLeakyReluGrad_L1_309 shape=(1404255795,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 310 轴 0) | 无见证 | 无见证 |
| aclnn/aclnn/L1 | tensor[1]/float32 | dimension/2147483647 | 780/0/0/0/0 | 0/0/0 | — | 1404255795；aclnnFusedBiasLeakyReluGrad_L1_309 shape=(1404255795,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 310 轴 0) | 无见证 | 无见证 |
| aclnn/aclnn/L1 | tensor[1]/float32 | logical_bytes/4294967296 | 296/0/6/0/0 | 0/0/0 | {'below': 4294967292, 'equal': 4294967296, 'above': 4294967300} | 2906636040；aclnnFusedBiasLeakyReluGrad_L1_275 shape=(46, 32571, 485) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 276 轴 None) | 无见证 | 4591048140；aclnnFusedBiasLeakyReluGrad_L1_370 shape=(17705, 21, 441, 7) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 371 轴 None) |
| aclnn/aclnn/L1 | tensor[1]/float32 | logical_bytes/2147483647 | 291/0/11/0/0 | 0/0/0 | {'below': 2147483644, 'equal': None, 'above': 2147483648} | 1782570304；aclnnFusedBiasLeakyReluGrad_L1_379 shape=(445642576,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 380 轴 None) | 无见证 | 2264639580；aclnnFusedBiasLeakyReluGrad_L1_061 shape=(57449, 15, 3, 219) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 62 轴 None) |
| aclnn/aclnn/L1 | tensor[1]/float32 | numel/4294967296 | 302/0/0/0/0 | 0/0/0 | — | 1760960388；aclnnFusedBiasLeakyReluGrad_L1_403 shape=(149196, 11803) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 404 轴 None) | 无见证 | 无见证 |
| aclnn/aclnn/L1 | tensor[1]/float32 | numel/2147483647 | 302/0/0/0/0 | 0/0/0 | — | 1760960388；aclnnFusedBiasLeakyReluGrad_L1_403 shape=(149196, 11803) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 404 轴 None) | 无见证 | 无见证 |
| aclnn/aclnn/L1 | tensor[2]/float16 | declared_storage_bytes/4294967296 | 0/0/0/304/0 | 0/0/0 | — | 无见证 | 无见证 | 无见证 |
| aclnn/aclnn/L1 | tensor[2]/float16 | declared_storage_bytes/2147483647 | 0/0/0/304/0 | 0/0/0 | — | 无见证 | 无见证 | 无见证 |
| aclnn/aclnn/L1 | tensor[2]/float16 | dimension/4294967296 | 840/0/0/0/0 | 0/0/0 | — | 2102304319；aclnnFusedBiasLeakyReluGrad_L1_088 shape=(2102304319,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 89 轴 0) | 无见证 | 无见证 |
| aclnn/aclnn/L1 | tensor[2]/float16 | dimension/2147483647 | 840/0/0/0/0 | 0/0/0 | — | 2102304319；aclnnFusedBiasLeakyReluGrad_L1_088 shape=(2102304319,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 89 轴 0) | 无见证 | 无见证 |
| aclnn/aclnn/L1 | tensor[2]/float16 | logical_bytes/4294967296 | 304/0/0/0/0 | 0/0/0 | {'below': 4294967294, 'equal': 4294967296, 'above': 4294967298} | 4204608638；aclnnFusedBiasLeakyReluGrad_L1_088 shape=(2102304319,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 89 轴 None) | 无见证 | 无见证 |
| aclnn/aclnn/L1 | tensor[2]/float16 | logical_bytes/2147483647 | 298/0/6/0/0 | 0/0/0 | {'below': 2147483646, 'equal': None, 'above': 2147483648} | 1700090328；aclnnFusedBiasLeakyReluGrad_L1_186 shape=(3, 332, 853459) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 187 轴 None) | 无见证 | 2944323388；aclnnFusedBiasLeakyReluGrad_L1_454 shape=(1472161694,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 455 轴 None) |
| aclnn/aclnn/L1 | tensor[2]/float16 | numel/4294967296 | 304/0/0/0/0 | 0/0/0 | — | 2102304319；aclnnFusedBiasLeakyReluGrad_L1_088 shape=(2102304319,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 89 轴 None) | 无见证 | 无见证 |
| aclnn/aclnn/L1 | tensor[2]/float16 | numel/2147483647 | 304/0/0/0/0 | 0/0/0 | — | 2102304319；aclnnFusedBiasLeakyReluGrad_L1_088 shape=(2102304319,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 89 轴 None) | 无见证 | 无见证 |
| aclnn/aclnn/L1 | tensor[2]/float32 | declared_storage_bytes/4294967296 | 0/0/0/302/0 | 0/0/0 | — | 无见证 | 无见证 | 无见证 |
| aclnn/aclnn/L1 | tensor[2]/float32 | declared_storage_bytes/2147483647 | 0/0/0/302/0 | 0/0/0 | — | 无见证 | 无见证 | 无见证 |
| aclnn/aclnn/L1 | tensor[2]/float32 | dimension/4294967296 | 834/0/0/0/0 | 0/0/0 | — | 1621557732；aclnnFusedBiasLeakyReluGrad_L1_471 shape=(1621557732,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 472 轴 0) | 无见证 | 无见证 |
| aclnn/aclnn/L1 | tensor[2]/float32 | dimension/2147483647 | 834/0/0/0/0 | 0/0/0 | — | 1621557732；aclnnFusedBiasLeakyReluGrad_L1_471 shape=(1621557732,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 472 轴 0) | 无见证 | 无见证 |
| aclnn/aclnn/L1 | tensor[2]/float32 | logical_bytes/4294967296 | 293/0/9/0/0 | 0/0/0 | {'below': 4294967292, 'equal': 4294967296, 'above': 4294967300} | 2906636040；aclnnFusedBiasLeakyReluGrad_L1_275 shape=(46, 32571, 485) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 276 轴 None) | 无见证 | 4591048140；aclnnFusedBiasLeakyReluGrad_L1_370 shape=(17705, 21, 441, 7) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 371 轴 None) |
| aclnn/aclnn/L1 | tensor[2]/float32 | logical_bytes/2147483647 | 288/0/14/0/0 | 0/0/0 | {'below': 2147483644, 'equal': None, 'above': 2147483648} | 1782570304；aclnnFusedBiasLeakyReluGrad_L1_379 shape=(445642576,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 380 轴 None) | 无见证 | 2264639580；aclnnFusedBiasLeakyReluGrad_L1_061 shape=(57449, 15, 3, 219) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 62 轴 None) |
| aclnn/aclnn/L1 | tensor[2]/float32 | numel/4294967296 | 302/0/0/0/0 | 0/0/0 | — | 1760960388；aclnnFusedBiasLeakyReluGrad_L1_403 shape=(149196, 11803) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 404 轴 None) | 无见证 | 无见证 |
| aclnn/aclnn/L1 | tensor[2]/float32 | numel/2147483647 | 302/0/0/0/0 | 0/0/0 | — | 1760960388；aclnnFusedBiasLeakyReluGrad_L1_403 shape=(149196, 11803) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 404 轴 None) | 无见证 | 无见证 |
| kernel/kernel/L0+L1 | input[0]/float16 | declared_storage_bytes/4294967296 | 0/0/0/24/0 | 0/0/0 | — | 无见证 | 无见证 | 无见证 |
| kernel/kernel/L0+L1 | input[0]/float16 | declared_storage_bytes/2147483647 | 0/0/0/24/0 | 0/0/0 | — | 无见证 | 无见证 | 无见证 |
| kernel/kernel/L0+L1 | input[0]/float16 | dimension/4294967296 | 47/0/0/0/0 | 0/0/0 | — | 512；fblrg_float16_s1d_014 shape=(512,) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 15 轴 0) | 无见证 | 无见证 |
| kernel/kernel/L0+L1 | input[0]/float16 | dimension/2147483647 | 47/0/0/0/0 | 0/0/0 | — | 512；fblrg_float16_s1d_014 shape=(512,) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 15 轴 0) | 无见证 | 无见证 |
| kernel/kernel/L0+L1 | input[0]/float16 | logical_bytes/4294967296 | 24/0/0/0/0 | 0/0/0 | {'below': 4294967294, 'equal': 4294967296, 'above': 4294967298} | 32768；fblrg_float16_s2d_006 shape=(128, 128) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 7 轴 None) | 无见证 | 无见证 |
| kernel/kernel/L0+L1 | input[0]/float16 | logical_bytes/2147483647 | 24/0/0/0/0 | 0/0/0 | {'below': 2147483646, 'equal': None, 'above': 2147483648} | 32768；fblrg_float16_s2d_006 shape=(128, 128) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 7 轴 None) | 无见证 | 无见证 |
| kernel/kernel/L0+L1 | input[0]/float16 | numel/4294967296 | 24/0/0/0/0 | 0/0/0 | — | 16384；fblrg_float16_s2d_006 shape=(128, 128) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 7 轴 None) | 无见证 | 无见证 |
| kernel/kernel/L0+L1 | input[0]/float16 | numel/2147483647 | 24/0/0/0/0 | 0/0/0 | — | 16384；fblrg_float16_s2d_006 shape=(128, 128) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 7 轴 None) | 无见证 | 无见证 |
| kernel/kernel/L0+L1 | input[0]/float32 | declared_storage_bytes/4294967296 | 0/0/0/76/0 | 0/0/0 | — | 无见证 | 无见证 | 无见证 |
| kernel/kernel/L0+L1 | input[0]/float32 | declared_storage_bytes/2147483647 | 0/0/0/76/0 | 0/0/0 | — | 无见证 | 无见证 | 无见证 |
| kernel/kernel/L0+L1 | input[0]/float32 | dimension/4294967296 | 151/0/0/0/0 | 0/0/0 | — | 512；fblrg_float32_s1d_038 shape=(512,) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 39 轴 0) | 无见证 | 无见证 |
| kernel/kernel/L0+L1 | input[0]/float32 | dimension/2147483647 | 151/0/0/0/0 | 0/0/0 | — | 512；fblrg_float32_s1d_038 shape=(512,) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 39 轴 0) | 无见证 | 无见证 |
| kernel/kernel/L0+L1 | input[0]/float32 | logical_bytes/4294967296 | 76/0/0/0/0 | 0/0/0 | {'below': 4294967292, 'equal': 4294967296, 'above': 4294967300} | 65536；fblrg_float32_s2d_030 shape=(128, 128) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 31 轴 None) | 无见证 | 无见证 |
| kernel/kernel/L0+L1 | input[0]/float32 | logical_bytes/2147483647 | 76/0/0/0/0 | 0/0/0 | {'below': 2147483644, 'equal': None, 'above': 2147483648} | 65536；fblrg_float32_s2d_030 shape=(128, 128) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 31 轴 None) | 无见证 | 无见证 |
| kernel/kernel/L0+L1 | input[0]/float32 | numel/4294967296 | 76/0/0/0/0 | 0/0/0 | — | 16384；fblrg_float32_s2d_030 shape=(128, 128) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 31 轴 None) | 无见证 | 无见证 |
| kernel/kernel/L0+L1 | input[0]/float32 | numel/2147483647 | 76/0/0/0/0 | 0/0/0 | — | 16384；fblrg_float32_s2d_030 shape=(128, 128) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 31 轴 None) | 无见证 | 无见证 |
| kernel/kernel/L0+L1 | input[1]/float16 | declared_storage_bytes/4294967296 | 0/0/0/24/0 | 0/0/0 | — | 无见证 | 无见证 | 无见证 |
| kernel/kernel/L0+L1 | input[1]/float16 | declared_storage_bytes/2147483647 | 0/0/0/24/0 | 0/0/0 | — | 无见证 | 无见证 | 无见证 |
| kernel/kernel/L0+L1 | input[1]/float16 | dimension/4294967296 | 47/0/0/0/0 | 0/0/0 | — | 512；fblrg_float16_s1d_014 shape=(512,) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 15 轴 0) | 无见证 | 无见证 |
| kernel/kernel/L0+L1 | input[1]/float16 | dimension/2147483647 | 47/0/0/0/0 | 0/0/0 | — | 512；fblrg_float16_s1d_014 shape=(512,) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 15 轴 0) | 无见证 | 无见证 |
| kernel/kernel/L0+L1 | input[1]/float16 | logical_bytes/4294967296 | 24/0/0/0/0 | 0/0/0 | {'below': 4294967294, 'equal': 4294967296, 'above': 4294967298} | 32768；fblrg_float16_s2d_006 shape=(128, 128) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 7 轴 None) | 无见证 | 无见证 |
| kernel/kernel/L0+L1 | input[1]/float16 | logical_bytes/2147483647 | 24/0/0/0/0 | 0/0/0 | {'below': 2147483646, 'equal': None, 'above': 2147483648} | 32768；fblrg_float16_s2d_006 shape=(128, 128) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 7 轴 None) | 无见证 | 无见证 |
| kernel/kernel/L0+L1 | input[1]/float16 | numel/4294967296 | 24/0/0/0/0 | 0/0/0 | — | 16384；fblrg_float16_s2d_006 shape=(128, 128) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 7 轴 None) | 无见证 | 无见证 |
| kernel/kernel/L0+L1 | input[1]/float16 | numel/2147483647 | 24/0/0/0/0 | 0/0/0 | — | 16384；fblrg_float16_s2d_006 shape=(128, 128) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 7 轴 None) | 无见证 | 无见证 |
| kernel/kernel/L0+L1 | input[1]/float32 | declared_storage_bytes/4294967296 | 0/0/0/76/0 | 0/0/0 | — | 无见证 | 无见证 | 无见证 |
| kernel/kernel/L0+L1 | input[1]/float32 | declared_storage_bytes/2147483647 | 0/0/0/76/0 | 0/0/0 | — | 无见证 | 无见证 | 无见证 |
| kernel/kernel/L0+L1 | input[1]/float32 | dimension/4294967296 | 151/0/0/0/0 | 0/0/0 | — | 512；fblrg_float32_s1d_038 shape=(512,) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 39 轴 0) | 无见证 | 无见证 |
| kernel/kernel/L0+L1 | input[1]/float32 | dimension/2147483647 | 151/0/0/0/0 | 0/0/0 | — | 512；fblrg_float32_s1d_038 shape=(512,) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 39 轴 0) | 无见证 | 无见证 |
| kernel/kernel/L0+L1 | input[1]/float32 | logical_bytes/4294967296 | 76/0/0/0/0 | 0/0/0 | {'below': 4294967292, 'equal': 4294967296, 'above': 4294967300} | 65536；fblrg_float32_s2d_030 shape=(128, 128) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 31 轴 None) | 无见证 | 无见证 |
| kernel/kernel/L0+L1 | input[1]/float32 | logical_bytes/2147483647 | 76/0/0/0/0 | 0/0/0 | {'below': 2147483644, 'equal': None, 'above': 2147483648} | 65536；fblrg_float32_s2d_030 shape=(128, 128) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 31 轴 None) | 无见证 | 无见证 |
| kernel/kernel/L0+L1 | input[1]/float32 | numel/4294967296 | 76/0/0/0/0 | 0/0/0 | — | 16384；fblrg_float32_s2d_030 shape=(128, 128) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 31 轴 None) | 无见证 | 无见证 |
| kernel/kernel/L0+L1 | input[1]/float32 | numel/2147483647 | 76/0/0/0/0 | 0/0/0 | — | 16384；fblrg_float32_s2d_030 shape=(128, 128) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 31 轴 None) | 无见证 | 无见证 |
| kernel/kernel/L0+L1 | output[0]/float16 | declared_storage_bytes/4294967296 | 0/0/0/24/0 | 0/0/0 | — | 无见证 | 无见证 | 无见证 |
| kernel/kernel/L0+L1 | output[0]/float16 | declared_storage_bytes/2147483647 | 0/0/0/24/0 | 0/0/0 | — | 无见证 | 无见证 | 无见证 |
| kernel/kernel/L0+L1 | output[0]/float16 | dimension/4294967296 | 47/0/0/0/0 | 0/0/0 | — | 512；fblrg_float16_s1d_014 shape=(512,) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 15 轴 0) | 无见证 | 无见证 |
| kernel/kernel/L0+L1 | output[0]/float16 | dimension/2147483647 | 47/0/0/0/0 | 0/0/0 | — | 512；fblrg_float16_s1d_014 shape=(512,) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 15 轴 0) | 无见证 | 无见证 |
| kernel/kernel/L0+L1 | output[0]/float16 | logical_bytes/4294967296 | 24/0/0/0/0 | 0/0/0 | {'below': 4294967294, 'equal': 4294967296, 'above': 4294967298} | 32768；fblrg_float16_s2d_006 shape=(128, 128) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 7 轴 None) | 无见证 | 无见证 |
| kernel/kernel/L0+L1 | output[0]/float16 | logical_bytes/2147483647 | 24/0/0/0/0 | 0/0/0 | {'below': 2147483646, 'equal': None, 'above': 2147483648} | 32768；fblrg_float16_s2d_006 shape=(128, 128) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 7 轴 None) | 无见证 | 无见证 |
| kernel/kernel/L0+L1 | output[0]/float16 | numel/4294967296 | 24/0/0/0/0 | 0/0/0 | — | 16384；fblrg_float16_s2d_006 shape=(128, 128) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 7 轴 None) | 无见证 | 无见证 |
| kernel/kernel/L0+L1 | output[0]/float16 | numel/2147483647 | 24/0/0/0/0 | 0/0/0 | — | 16384；fblrg_float16_s2d_006 shape=(128, 128) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 7 轴 None) | 无见证 | 无见证 |
| kernel/kernel/L0+L1 | output[0]/float32 | declared_storage_bytes/4294967296 | 0/0/0/76/0 | 0/0/0 | — | 无见证 | 无见证 | 无见证 |
| kernel/kernel/L0+L1 | output[0]/float32 | declared_storage_bytes/2147483647 | 0/0/0/76/0 | 0/0/0 | — | 无见证 | 无见证 | 无见证 |
| kernel/kernel/L0+L1 | output[0]/float32 | dimension/4294967296 | 151/0/0/0/0 | 0/0/0 | — | 512；fblrg_float32_s1d_038 shape=(512,) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 39 轴 0) | 无见证 | 无见证 |
| kernel/kernel/L0+L1 | output[0]/float32 | dimension/2147483647 | 151/0/0/0/0 | 0/0/0 | — | 512；fblrg_float32_s1d_038 shape=(512,) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 39 轴 0) | 无见证 | 无见证 |
| kernel/kernel/L0+L1 | output[0]/float32 | logical_bytes/4294967296 | 76/0/0/0/0 | 0/0/0 | {'below': 4294967292, 'equal': 4294967296, 'above': 4294967300} | 65536；fblrg_float32_s2d_030 shape=(128, 128) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 31 轴 None) | 无见证 | 无见证 |
| kernel/kernel/L0+L1 | output[0]/float32 | logical_bytes/2147483647 | 76/0/0/0/0 | 0/0/0 | {'below': 2147483644, 'equal': None, 'above': 2147483648} | 65536；fblrg_float32_s2d_030 shape=(128, 128) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 31 轴 None) | 无见证 | 无见证 |
| kernel/kernel/L0+L1 | output[0]/float32 | numel/4294967296 | 76/0/0/0/0 | 0/0/0 | — | 16384；fblrg_float32_s2d_030 shape=(128, 128) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 31 轴 None) | 无见证 | 无见证 |
| kernel/kernel/L0+L1 | output[0]/float32 | numel/2147483647 | 76/0/0/0/0 | 0/0/0 | — | 16384；fblrg_float32_s2d_030 shape=(128, 128) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 31 轴 None) | 无见证 | 无见证 |
| kernel/kernel/L1 | input[0]/float16 | declared_storage_bytes/4294967296 | 0/0/0/24/0 | 0/0/0 | — | 无见证 | 无见证 | 无见证 |
| kernel/kernel/L1 | input[0]/float16 | declared_storage_bytes/2147483647 | 0/0/0/24/0 | 0/0/0 | — | 无见证 | 无见证 | 无见证 |
| kernel/kernel/L1 | input[0]/float16 | dimension/4294967296 | 47/0/0/0/0 | 0/0/0 | — | 512；fblrg_float16_s1d_014 shape=(512,) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 15 轴 0) | 无见证 | 无见证 |
| kernel/kernel/L1 | input[0]/float16 | dimension/2147483647 | 47/0/0/0/0 | 0/0/0 | — | 512；fblrg_float16_s1d_014 shape=(512,) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 15 轴 0) | 无见证 | 无见证 |
| kernel/kernel/L1 | input[0]/float16 | logical_bytes/4294967296 | 24/0/0/0/0 | 0/0/0 | {'below': 4294967294, 'equal': 4294967296, 'above': 4294967298} | 32768；fblrg_float16_s2d_006 shape=(128, 128) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 7 轴 None) | 无见证 | 无见证 |
| kernel/kernel/L1 | input[0]/float16 | logical_bytes/2147483647 | 24/0/0/0/0 | 0/0/0 | {'below': 2147483646, 'equal': None, 'above': 2147483648} | 32768；fblrg_float16_s2d_006 shape=(128, 128) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 7 轴 None) | 无见证 | 无见证 |
| kernel/kernel/L1 | input[0]/float16 | numel/4294967296 | 24/0/0/0/0 | 0/0/0 | — | 16384；fblrg_float16_s2d_006 shape=(128, 128) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 7 轴 None) | 无见证 | 无见证 |
| kernel/kernel/L1 | input[0]/float16 | numel/2147483647 | 24/0/0/0/0 | 0/0/0 | — | 16384；fblrg_float16_s2d_006 shape=(128, 128) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 7 轴 None) | 无见证 | 无见证 |
| kernel/kernel/L1 | input[0]/float32 | declared_storage_bytes/4294967296 | 0/0/0/76/0 | 0/0/0 | — | 无见证 | 无见证 | 无见证 |
| kernel/kernel/L1 | input[0]/float32 | declared_storage_bytes/2147483647 | 0/0/0/76/0 | 0/0/0 | — | 无见证 | 无见证 | 无见证 |
| kernel/kernel/L1 | input[0]/float32 | dimension/4294967296 | 151/0/0/0/0 | 0/0/0 | — | 512；fblrg_float32_s1d_038 shape=(512,) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 39 轴 0) | 无见证 | 无见证 |
| kernel/kernel/L1 | input[0]/float32 | dimension/2147483647 | 151/0/0/0/0 | 0/0/0 | — | 512；fblrg_float32_s1d_038 shape=(512,) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 39 轴 0) | 无见证 | 无见证 |
| kernel/kernel/L1 | input[0]/float32 | logical_bytes/4294967296 | 76/0/0/0/0 | 0/0/0 | {'below': 4294967292, 'equal': 4294967296, 'above': 4294967300} | 65536；fblrg_float32_s2d_030 shape=(128, 128) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 31 轴 None) | 无见证 | 无见证 |
| kernel/kernel/L1 | input[0]/float32 | logical_bytes/2147483647 | 76/0/0/0/0 | 0/0/0 | {'below': 2147483644, 'equal': None, 'above': 2147483648} | 65536；fblrg_float32_s2d_030 shape=(128, 128) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 31 轴 None) | 无见证 | 无见证 |
| kernel/kernel/L1 | input[0]/float32 | numel/4294967296 | 76/0/0/0/0 | 0/0/0 | — | 16384；fblrg_float32_s2d_030 shape=(128, 128) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 31 轴 None) | 无见证 | 无见证 |
| kernel/kernel/L1 | input[0]/float32 | numel/2147483647 | 76/0/0/0/0 | 0/0/0 | — | 16384；fblrg_float32_s2d_030 shape=(128, 128) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 31 轴 None) | 无见证 | 无见证 |
| kernel/kernel/L1 | input[1]/float16 | declared_storage_bytes/4294967296 | 0/0/0/24/0 | 0/0/0 | — | 无见证 | 无见证 | 无见证 |
| kernel/kernel/L1 | input[1]/float16 | declared_storage_bytes/2147483647 | 0/0/0/24/0 | 0/0/0 | — | 无见证 | 无见证 | 无见证 |
| kernel/kernel/L1 | input[1]/float16 | dimension/4294967296 | 47/0/0/0/0 | 0/0/0 | — | 512；fblrg_float16_s1d_014 shape=(512,) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 15 轴 0) | 无见证 | 无见证 |
| kernel/kernel/L1 | input[1]/float16 | dimension/2147483647 | 47/0/0/0/0 | 0/0/0 | — | 512；fblrg_float16_s1d_014 shape=(512,) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 15 轴 0) | 无见证 | 无见证 |
| kernel/kernel/L1 | input[1]/float16 | logical_bytes/4294967296 | 24/0/0/0/0 | 0/0/0 | {'below': 4294967294, 'equal': 4294967296, 'above': 4294967298} | 32768；fblrg_float16_s2d_006 shape=(128, 128) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 7 轴 None) | 无见证 | 无见证 |
| kernel/kernel/L1 | input[1]/float16 | logical_bytes/2147483647 | 24/0/0/0/0 | 0/0/0 | {'below': 2147483646, 'equal': None, 'above': 2147483648} | 32768；fblrg_float16_s2d_006 shape=(128, 128) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 7 轴 None) | 无见证 | 无见证 |
| kernel/kernel/L1 | input[1]/float16 | numel/4294967296 | 24/0/0/0/0 | 0/0/0 | — | 16384；fblrg_float16_s2d_006 shape=(128, 128) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 7 轴 None) | 无见证 | 无见证 |
| kernel/kernel/L1 | input[1]/float16 | numel/2147483647 | 24/0/0/0/0 | 0/0/0 | — | 16384；fblrg_float16_s2d_006 shape=(128, 128) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 7 轴 None) | 无见证 | 无见证 |
| kernel/kernel/L1 | input[1]/float32 | declared_storage_bytes/4294967296 | 0/0/0/76/0 | 0/0/0 | — | 无见证 | 无见证 | 无见证 |
| kernel/kernel/L1 | input[1]/float32 | declared_storage_bytes/2147483647 | 0/0/0/76/0 | 0/0/0 | — | 无见证 | 无见证 | 无见证 |
| kernel/kernel/L1 | input[1]/float32 | dimension/4294967296 | 151/0/0/0/0 | 0/0/0 | — | 512；fblrg_float32_s1d_038 shape=(512,) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 39 轴 0) | 无见证 | 无见证 |
| kernel/kernel/L1 | input[1]/float32 | dimension/2147483647 | 151/0/0/0/0 | 0/0/0 | — | 512；fblrg_float32_s1d_038 shape=(512,) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 39 轴 0) | 无见证 | 无见证 |
| kernel/kernel/L1 | input[1]/float32 | logical_bytes/4294967296 | 76/0/0/0/0 | 0/0/0 | {'below': 4294967292, 'equal': 4294967296, 'above': 4294967300} | 65536；fblrg_float32_s2d_030 shape=(128, 128) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 31 轴 None) | 无见证 | 无见证 |
| kernel/kernel/L1 | input[1]/float32 | logical_bytes/2147483647 | 76/0/0/0/0 | 0/0/0 | {'below': 2147483644, 'equal': None, 'above': 2147483648} | 65536；fblrg_float32_s2d_030 shape=(128, 128) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 31 轴 None) | 无见证 | 无见证 |
| kernel/kernel/L1 | input[1]/float32 | numel/4294967296 | 76/0/0/0/0 | 0/0/0 | — | 16384；fblrg_float32_s2d_030 shape=(128, 128) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 31 轴 None) | 无见证 | 无见证 |
| kernel/kernel/L1 | input[1]/float32 | numel/2147483647 | 76/0/0/0/0 | 0/0/0 | — | 16384；fblrg_float32_s2d_030 shape=(128, 128) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 31 轴 None) | 无见证 | 无见证 |
| kernel/kernel/L1 | output[0]/float16 | declared_storage_bytes/4294967296 | 0/0/0/24/0 | 0/0/0 | — | 无见证 | 无见证 | 无见证 |
| kernel/kernel/L1 | output[0]/float16 | declared_storage_bytes/2147483647 | 0/0/0/24/0 | 0/0/0 | — | 无见证 | 无见证 | 无见证 |
| kernel/kernel/L1 | output[0]/float16 | dimension/4294967296 | 47/0/0/0/0 | 0/0/0 | — | 512；fblrg_float16_s1d_014 shape=(512,) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 15 轴 0) | 无见证 | 无见证 |
| kernel/kernel/L1 | output[0]/float16 | dimension/2147483647 | 47/0/0/0/0 | 0/0/0 | — | 512；fblrg_float16_s1d_014 shape=(512,) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 15 轴 0) | 无见证 | 无见证 |
| kernel/kernel/L1 | output[0]/float16 | logical_bytes/4294967296 | 24/0/0/0/0 | 0/0/0 | {'below': 4294967294, 'equal': 4294967296, 'above': 4294967298} | 32768；fblrg_float16_s2d_006 shape=(128, 128) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 7 轴 None) | 无见证 | 无见证 |
| kernel/kernel/L1 | output[0]/float16 | logical_bytes/2147483647 | 24/0/0/0/0 | 0/0/0 | {'below': 2147483646, 'equal': None, 'above': 2147483648} | 32768；fblrg_float16_s2d_006 shape=(128, 128) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 7 轴 None) | 无见证 | 无见证 |
| kernel/kernel/L1 | output[0]/float16 | numel/4294967296 | 24/0/0/0/0 | 0/0/0 | — | 16384；fblrg_float16_s2d_006 shape=(128, 128) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 7 轴 None) | 无见证 | 无见证 |
| kernel/kernel/L1 | output[0]/float16 | numel/2147483647 | 24/0/0/0/0 | 0/0/0 | — | 16384；fblrg_float16_s2d_006 shape=(128, 128) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 7 轴 None) | 无见证 | 无见证 |
| kernel/kernel/L1 | output[0]/float32 | declared_storage_bytes/4294967296 | 0/0/0/76/0 | 0/0/0 | — | 无见证 | 无见证 | 无见证 |
| kernel/kernel/L1 | output[0]/float32 | declared_storage_bytes/2147483647 | 0/0/0/76/0 | 0/0/0 | — | 无见证 | 无见证 | 无见证 |
| kernel/kernel/L1 | output[0]/float32 | dimension/4294967296 | 151/0/0/0/0 | 0/0/0 | — | 512；fblrg_float32_s1d_038 shape=(512,) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 39 轴 0) | 无见证 | 无见证 |
| kernel/kernel/L1 | output[0]/float32 | dimension/2147483647 | 151/0/0/0/0 | 0/0/0 | — | 512；fblrg_float32_s1d_038 shape=(512,) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 39 轴 0) | 无见证 | 无见证 |
| kernel/kernel/L1 | output[0]/float32 | logical_bytes/4294967296 | 76/0/0/0/0 | 0/0/0 | {'below': 4294967292, 'equal': 4294967296, 'above': 4294967300} | 65536；fblrg_float32_s2d_030 shape=(128, 128) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 31 轴 None) | 无见证 | 无见证 |
| kernel/kernel/L1 | output[0]/float32 | logical_bytes/2147483647 | 76/0/0/0/0 | 0/0/0 | {'below': 2147483644, 'equal': None, 'above': 2147483648} | 65536；fblrg_float32_s2d_030 shape=(128, 128) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 31 轴 None) | 无见证 | 无见证 |
| kernel/kernel/L1 | output[0]/float32 | numel/4294967296 | 76/0/0/0/0 | 0/0/0 | — | 16384；fblrg_float32_s2d_030 shape=(128, 128) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 31 轴 None) | 无见证 | 无见证 |
| kernel/kernel/L1 | output[0]/float32 | numel/2147483647 | 76/0/0/0/0 | 0/0/0 | — | 16384；fblrg_float32_s2d_030 shape=(128, 128) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 31 轴 None) | 无见证 | 无见证 |
