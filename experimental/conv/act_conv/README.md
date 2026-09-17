# ActConv

ActConv packages stable host-side `ActConv2DV2` and `ActExtendConv2D` operator and
tiling registrations for AutoFuse. The tiling implementation is self-contained
under `op_host/op_tiling` and does not include an AI Core kernel implementation.

Build the package with:

```bash
source /usr/local/Ascend/cann/set_env.sh
cd /path/to/ops-nn
bash build.sh --pkg --experimental --soc=MC62CM12AA --ops=act_conv -j4
```
