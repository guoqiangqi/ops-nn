# 副本一致性校验清单

每个副本与其源文件的关系与源文件指纹（校验脚本：任务工作区 `verify_delivery_copies`）：

| 副本路径 | 一致性 | 源文件 SHA-256 | 校验 |
| --- | --- | --- | --- |
| reports/ForeachSigmoid-static-report-20261020.md | 正文逐字节一致（副本仅前置来源注释头） | sha256:fdcd25627ce46f4520549cd33a27158eb25f124a9d531b32b186d16f186539fb | OK |
| reports/ForeachSigmoid-st-review-report-20261020.md | 正文逐字节一致（副本仅前置来源注释头） | sha256:7a0b76db234cb2be12959115cdc8bd4f8c32177f3ee03e11c6d601eb4e4cf58f | OK |
| reports/ForeachSigmoid-st-revision-proposal.md | 逐字节一致 | sha256:251a34c431250b28603272f7b10b60d46f598aa550df5445b4d205eb2839c86c | OK |
| reports/ForeachSigmoid-st-revision-proposal.csv | 逐字节一致 | sha256:74e515fbc0ee4aa65987c7bfa01341c41d59ef90bdc272f42cbcbf65b7ca5ca7 | OK |
| cases/as-reviewed/aclnn/L0.csv | 逐字节一致 | sha256:48275a71594c297ec5f631cb602a88396158568421fce7888bbeac6d84e083e0 | OK |
| cases/as-reviewed/aclnn/L0.csv.sources.json | 逐字节一致 | sha256:ddc3acd68d373916fd61c04441797388ef396a92853b4ac68067b1f01259fd1a | OK |
| cases/as-reviewed/kernel/L0.csv | 逐字节一致 | sha256:7a0fb2fbf3b218a4ab935ce990d5ff7e0601226bccfd3b53e0d4543f372b7381 | OK |
| cases/as-reviewed/kernel/L0.csv.sources.json | 逐字节一致 | sha256:d20abf968fb12e4242c30841be84f455b2bd1b7303c8a8ba40ba8f0bdb55eff6 | OK |
| cases/as-reviewed/kernel/L1.csv | 逐字节一致 | sha256:a3dcc70bab6bb4f87b8337e34f1eeaeef748f52ec857f4d728eac11c5265b34a | OK |
| cases/as-reviewed/kernel/L1.csv.sources.json | 逐字节一致 | sha256:7680e4b64906b497090b18f37ca737e38d30ad617d6d2b2d055b4422f8144885 | OK |
| cases/as-reviewed/kernel/L2.csv | 逐字节一致 | sha256:ffea454373d53ce4049a16a56015cd69b3d9ff6386675cbf059dbb4187237ba2 | OK |
| cases/as-reviewed/kernel/L2.csv.sources.json | 逐字节一致 | sha256:8d5a8037f7a50d3f8636e85ee6fcd85603f69fb47be81a2f6bb0a519c890bf6a | OK |
| cases/as-reviewed/kernel/geir/L0.csv | 逐字节一致 | sha256:94f28c538aae26ec677551ecd2c0b3287313d206ae62bd136917505d5b9ef7d7 | OK |
| cases/as-reviewed/kernel/geir/L0.csv.sources.json | 逐字节一致 | sha256:4428abb921ae4524c3876e4ec6373fec76c3da49562fa8d00f39a83b9dade172 | OK |
| cases/as-reviewed/kernel/geir/L1.csv | 逐字节一致 | sha256:928de19f961fc964f3b2edb25a37a7ebb9bd3b163a6aca35aeabdc6aed0f8131 | OK |
| cases/as-reviewed/kernel/geir/L1.csv.sources.json | 逐字节一致 | sha256:69054b90a00977ef3fa714e281ca5f5e57fd3ed69414ac03813288c56f801306 | OK |
| cases/as-reviewed/kernel/geir/L2.csv | 逐字节一致 | sha256:88a006705d9aedb92fad11cf535772282d21199ae316f75d4e3bfdd9f536d2a5 | OK |
| cases/as-reviewed/kernel/geir/L2.csv.sources.json | 逐字节一致 | sha256:9890e1c8fe66771644c8d5b343fd23edff7418a80adb13ea3d1c546e67cbc99e | OK |
| cases/originals/03_foreach_sigmoid_blackbox_tse.csv | 逐字节一致 | sha256:7a0fb2fbf3b218a4ab935ce990d5ff7e0601226bccfd3b53e0d4543f372b7381 | OK |
| cases/originals/03_foreach_sigmoid_blackbox_l1_tse.csv | 逐字节一致 | sha256:a3dcc70bab6bb4f87b8337e34f1eeaeef748f52ec857f4d728eac11c5265b34a | OK |
| cases/originals/03_foreach_sigmoid_blackbox_l2_tse_fix.csv | 逐字节一致 | sha256:ffea454373d53ce4049a16a56015cd69b3d9ff6386675cbf059dbb4187237ba2 | OK |
| cases/originals/aclnn_foreach_sigmoid_fix.csv | 逐字节一致 | sha256:48275a71594c297ec5f631cb602a88396158568421fce7888bbeac6d84e083e0 | OK |
| cases/originals/03_foreach_sigmoid_blackbox_tse_geir.csv | 逐字节一致 | sha256:94f28c538aae26ec677551ecd2c0b3287313d206ae62bd136917505d5b9ef7d7 | OK |
| cases/originals/03_foreach_sigmoid_blackbox_l1_tse_geir.csv | 逐字节一致 | sha256:928de19f961fc964f3b2edb25a37a7ebb9bd3b163a6aca35aeabdc6aed0f8131 | OK |
| cases/originals/03_foreach_sigmoid_blackbox_l2_tse_geir.csv | 逐字节一致 | sha256:88a006705d9aedb92fad11cf535772282d21199ae316f75d4e3bfdd9f536d2a5 | OK |

合计 25 个副本，校验失败 0 个；未跟踪残留：无。
