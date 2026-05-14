# C++ 标准支持与限制

## Host 端

完整的 C/C++ 标准支持（与 clang15 相同）。

## Device 端

- 默认：C++11
- 支持：C++14、C++17、C++20（可通过编译选项指定）
- 由于硬件限制，部分 C++ 运行时能力不可用

## Device 端不支持的特性

- 虚函数（virtual functions）
- 虚继承（virtual inheritance）
- 运行时递归（runtime recursion）
- 动态内存分配（`malloc`、`new`、`free`、`delete`）
- STL（Standard Template Library）
- 运行时 `typeid`
- 文件系统 I/O
- 标准库 tuple 和 algorithm 操作（需要 `__aicore__` 标记）
- 函数指针的间接调用（必须在编译期确定）
- 数组作为 SIMT VF 函数参数
- 结构体作为 SIMT VF 函数参数
- SIMT 中多级指针解引用到栈地址
