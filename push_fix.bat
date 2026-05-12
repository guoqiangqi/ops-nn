cd /d "%~dp0"
git add experimental/index/gather_elements_v3/CMakeLists.txt
git commit -m "Fix: skip op_host/op_kernel/tests in gather_elements_v3 CMakeLists to avoid double add_subdirectory"
git push https://gcw_3bzf0JPe:K-D1pHKzPhAErr7g7NVzmXp7@gitcode.com/gcw_3bzf0JPe/ops-nn.git HEAD:main
