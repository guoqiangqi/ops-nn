# ScatterElementsV2（experimental）

本目录仅承载 `aclnnMaxUnpool2d` 的实验性增强实现：在既有 ScatterElements/ScatterElementsV2 L0 能力基础上，使
`aclnnMaxUnpool2d` 的 `self/out` 支持 `BFLOAT16`，`indices` 支持 `INT32/INT64`。

详细接口说明见 [aclnnMaxUnpool2d](./docs/aclnnMaxUnpool2d.md)。
