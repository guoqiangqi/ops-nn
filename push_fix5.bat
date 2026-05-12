cd /d "%~dp0"
git add experimental/index/masked_scatter/op_host/masked_scatter_def.cpp
git commit -m "Fix: move OP_ADD inside namespace ops like gather_elements_def"
git push https://gcw_3bzf0JPe:K-D1pHKzPhAErr7g7NVzmXp7@gitcode.com/gcw_3bzf0JPe/ops-nn.git HEAD:main
