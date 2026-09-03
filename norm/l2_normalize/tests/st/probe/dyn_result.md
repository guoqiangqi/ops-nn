# L2Normalize 动态维真机验证（desc 含 -1 + shape range）

| 用例 | desc/real shape | shape 传播 | 精度 | 判定 |
|---|---|---|---|---|
| dyn_4d_ax01 | desc=[-1,2,4,16,] real=[32,2,4,16,] | 传播正确 | ratio=1 maxAbs=5.24461e-05 | PASS |
| dyn_2d_ax01_fp16 | desc=[-1,2,] real=[1,2,] | 传播正确 | ratio=1 maxAbs=0.000183329 | PASS |
| dyn_2d_ax0 | desc=[-1,300,] real=[100,300,] | 传播正确 | ratio=1 maxAbs=8.0237e-09 | PASS |
| dyn_3d_ax01 | desc=[1,16,-1,] real=[1,16,32,] | 传播正确 | ratio=1 maxAbs=3.18335e-08 | PASS |
| dyn_4d_ax0123 | desc=[1,24,1,-1,] real=[1,24,1,256,] | 传播正确 | ratio=1 maxAbs=6.75087e-10 | PASS |
