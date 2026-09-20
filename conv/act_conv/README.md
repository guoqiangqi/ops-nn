# ActConv

ActConv packages stable host-side `ActConv2DV2` and `ActExtendConv2D` operator and
tiling registrations for AutoFuse. The tiling implementation is self-contained
under `op_host/op_tiling` and does not include an AI Core kernel implementation.

`op_kernel` carries only the tiling-key headers that the host tiling includes, so
the module has no kernel entry source and is skipped by the binary kernel build.
All host tiling dependencies are copied into this module; it does not include
anything from `conv/common`, `conv/conv2d_v2`, or `conv/extend_conv2d`.

Build the built-in package with:

```bash
source /usr/local/Ascend/cann/set_env.sh
cd /path/to/ops-nn
bash build.sh --pkg --jit -j4 --noaicpu --soc=mc62 --noaclnn
```
